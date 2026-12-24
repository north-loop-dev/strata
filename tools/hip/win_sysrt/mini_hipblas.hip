// mini_hipblas.hip - EXPERIMENTAL (Windows, gfx900 research): a `hipblas.dll` with only what the engine imports
// (hipblasCreate / Destroy / SetStream / GemmEx, plus the knobs that are no-ops), on the GPU.
//
// Why: TheRock's hipBLAS/rocBLAS load TheRock's runtime (amdhip64_7.dll -> Pal::CreatePlatform fails on this Vega
// 56), and the driver's HIP 5.7 runtime ships no BLAS.  The engine uses hipBLAS for its prompt (prefill) GEMMs only:
// C = alpha * op(A) * op(B) + beta * C, column-major, FP16/BF16/FP32 inputs and outputs, FP32 accumulation.  This is
// a plain shared-memory tiled kernel: correct for every op/type combination below, not tuned (rocBLAS is several
// times faster).  Nothing runs on the CPU: an unsupported call returns HIPBLAS_STATUS_NOT_SUPPORTED.
// STRATA_SYSRT_LOG=1 prints each new GEMM shape once, on stderr.
#define hipblas_EXPORTS 1
#ifndef HIPBLAS_V2
#define HIPBLAS_V2
#endif
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hipblas/hipblas.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <tuple>

namespace {

struct Handle { hipStream_t stream = nullptr; };

bool log_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_SYSRT_LOG"); return v && *v && *v != '0'; }();
    return on;
}

__device__ __forceinline__ float ld(const __half* p, size_t i) { return __half2float(p[i]); }
__device__ __forceinline__ float ld(const float* p, size_t i) { return p[i]; }
__device__ __forceinline__ float ld(const uint16_t* p, size_t i) { return __uint_as_float((unsigned) p[i] << 16); }  // BF16

__device__ __forceinline__ void st(__half* p, size_t i, float v) { p[i] = __float2half(v); }
__device__ __forceinline__ void st(float* p, size_t i, float v) { p[i] = v; }
__device__ __forceinline__ void st(uint16_t* p, size_t i, float v) {   // BF16, round to nearest even, NaN kept quiet
    unsigned u = __float_as_uint(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) { p[i] = (uint16_t) ((u >> 16) | 0x40u); return; }
    u += 0x7fffu + ((u >> 16) & 1u);
    p[i] = (uint16_t) (u >> 16);
}

constexpr int BM = 64, BN = 64, BK = 16, THREADS = 256;

// One 64x64 tile of C per block, 16x16 threads, 4x4 outputs each.  op(A)(i, p) and op(B)(p, j) are read through
// the transposition flags; each load pattern keeps consecutive threads on consecutive addresses for its case.
template <typename TA, typename TB, typename TC>
__global__ __launch_bounds__(THREADS) void gemm_tiled(bool ta, bool tb, int m, int n, int k, float alpha,
                                                      const TA* __restrict__ A, int lda, const TB* __restrict__ B,
                                                      int ldb, float beta, TC* __restrict__ C, int ldc) {
    __shared__ float As[BK][BM + 1];
    __shared__ float Bs[BK][BN + 1];
    const int t = threadIdx.x, tx = t % 16, ty = t / 16;
    const int i0 = blockIdx.x * BM, j0 = blockIdx.y * BN;
    float acc[4][4] = {};
    for (int k0 = 0; k0 < k; k0 += BK) {
#pragma unroll
        for (int q = 0; q < (BM * BK) / THREADS; ++q) {
            const int idx = t + q * THREADS;
            int ii, pp;
            if (ta) { ii = idx / BK; pp = idx % BK; }   // A^T stored: element (i, p) at A[p + i * lda]
            else    { ii = idx % BM; pp = idx / BM; }   // element (i, p) at A[i + p * lda]
            const int i = i0 + ii, p = k0 + pp;
            float v = 0.f;
            if (i < m && p < k) v = ta ? ld(A, (size_t) p + (size_t) i * lda) : ld(A, (size_t) i + (size_t) p * lda);
            As[pp][ii] = v;
        }
#pragma unroll
        for (int q = 0; q < (BN * BK) / THREADS; ++q) {
            const int idx = t + q * THREADS;
            int jj, pp;
            if (tb) { jj = idx % BN; pp = idx / BN; }   // B^T stored: element (p, j) at B[j + p * ldb]
            else    { jj = idx / BK; pp = idx % BK; }   // element (p, j) at B[p + j * ldb]
            const int j = j0 + jj, p = k0 + pp;
            float v = 0.f;
            if (j < n && p < k) v = tb ? ld(B, (size_t) j + (size_t) p * ldb) : ld(B, (size_t) p + (size_t) j * ldb);
            Bs[pp][jj] = v;
        }
        __syncthreads();
#pragma unroll
        for (int pp = 0; pp < BK; ++pp) {
            float a[4], b[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) a[r] = As[pp][tx + 16 * r];
#pragma unroll
            for (int c = 0; c < 4; ++c) b[c] = Bs[pp][ty + 16 * c];
#pragma unroll
            for (int r = 0; r < 4; ++r)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[r][c] = fmaf(a[r], b[c], acc[r][c]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int i = i0 + tx + 16 * r, j = j0 + ty + 16 * c;
            if (i >= m || j >= n) continue;
            const size_t o = (size_t) i + (size_t) j * ldc;
            const float v = beta == 0.f ? alpha * acc[r][c] : alpha * acc[r][c] + beta * ld(C, o);  // beta 0: C unread
            st(C, o, v);
        }
}

// ---- the fast path: every prompt GEMM the engine issues is C(f32) = alpha * W^T(16-bit) * X(16-bit) + beta * C,
// both operands contiguous along k (344 shapes, all TN, f16 or bf16 in, f32 out).  128x128
// tile per block, 256 threads with 8x8 outputs each (two 4x4 quads per axis), k in steps of 16 read as one 16-byte
// vector of eight 16-bit values per thread and operand, the next step's vectors fetched into registers while the
// current one is multiplied.  FP32 accumulation, the same arithmetic as the tiled kernel (a different summation
// order only).
constexpr int FBM = 128, FBN = 128, FBK = 16, FPAD = 132;   // FPAD: rows padded, multiple of 4 for float4 reads

// Two 16-bit values packed in one 32-bit word -> two floats.  Unpacking the WORDS (not a uint16_t view of the vector)
// keeps the 16-byte global load whole: through a uint16_t pointer the compiler split it into eight 2-byte loads
// (global_load_ushort in the ISA), which made this kernel slower than the tiled one.
// FP16 -> FP32 by integer arithmetic.  v_cvt_f32_f16 takes a slow path on FP16 denormals on this card: a GEMM whose
// weights include them ran at 4.2 instead of 6.2 TFLOP/s (weights in +-0.05 vs +-0.5).
// Exact for every input: normals rebias the exponent, denormals (|x| < 2^-14) are their mantissa times 2^-24 (an
// integer below 1024 times a power of two: exact in FP32), Inf/NaN keep the payload.
__device__ __forceinline__ float half_bits_to_float(unsigned h) {
    const unsigned sign = (h & 0x8000u) << 16, em = h & 0x7fffu;
    const unsigned normal = sign | ((em + 0x1c000u) << 13);                         // exponent 15 -> 127
    const unsigned denorm = sign | __float_as_uint((float) em * 5.9604644775390625e-8f);   // em * 2^-24
    const unsigned special = sign | 0x7f800000u | ((em & 0x3ffu) << 13);
    return __uint_as_float(em < 0x400u ? denorm : em >= 0x7c00u ? special : normal);
}

template <bool BF16, bool HWCVT = false> __device__ __forceinline__ void unpack2(unsigned w, float& lo, float& hi) {
    if constexpr (BF16) { lo = __uint_as_float(w << 16); hi = __uint_as_float(w & 0xffff0000u); }
    else if constexpr (HWCVT) {   // v_cvt_f32_f16 (the default; STRATA_MINIBLAS_F16CVT=0: the integer conversion)
        lo = __half2float(__ushort_as_half((unsigned short) (w & 0xffffu)));
        hi = __half2float(__ushort_as_half((unsigned short) (w >> 16)));
    } else { lo = half_bits_to_float(w & 0xffffu); hi = half_bits_to_float(w >> 16); }
}
template <bool BF16, bool HWCVT> __device__ __forceinline__ void unpack8(const uint4& v, float* o) {
    unpack2<BF16, HWCVT>(v.x, o[0], o[1]); unpack2<BF16, HWCVT>(v.y, o[2], o[3]);
    unpack2<BF16, HWCVT>(v.z, o[4], o[5]); unpack2<BF16, HWCVT>(v.w, o[6], o[7]);
}

template <bool BF16, bool HWCVT>
__global__ __launch_bounds__(THREADS, 2) void gemm_tn16(   // 2: at most 128 VGPRs, two waves per SIMD (129 gave one)
int m, int n, int k, float alpha, const uint16_t* __restrict__ A,
                                                     int lda, const uint16_t* __restrict__ B, int ldb, float beta,
                                                     float* __restrict__ C, int ldc) {
    __shared__ __attribute__((aligned(16))) float As[FBK][FPAD];
    __shared__ __attribute__((aligned(16))) float Bs[FBK][FPAD];
    const int t = threadIdx.x, tx = t % 16, ty = t / 16;
    const int i0 = blockIdx.x * FBM, j0 = blockIdx.y * FBN;
    const int lr = t >> 1, lk = (t & 1) * 8;               // this thread's load: row lr, k offset lk..lk+7
    const int ai = i0 + lr, bj = j0 + lr;
    const uint4* pa = ai < m ? reinterpret_cast<const uint4*>(A + (size_t) ai * lda + lk) : nullptr;
    const uint4* pb = bj < n ? reinterpret_cast<const uint4*>(B + (size_t) bj * ldb + lk) : nullptr;
    uint4 va = make_uint4(0, 0, 0, 0), vb = make_uint4(0, 0, 0, 0);
    if (pa && lk < k) va = pa[0];
    if (pb && lk < k) vb = pb[0];
    float acc[8][8] = {};
    for (int k0 = 0; k0 < k; k0 += FBK) {
        {   // registers -> LDS, converted to f32 and transposed (k-major)
            float fa[8], fb[8];
            unpack8<BF16, HWCVT>(va, fa);
            unpack8<BF16, HWCVT>(vb, fb);
#pragma unroll
            for (int q = 0; q < 8; ++q) { As[lk + q][lr] = fa[q]; Bs[lk + q][lr] = fb[q]; }
        }
        __syncthreads();
        const int kn = k0 + FBK + lk;                       // prefetch the next step while this one is multiplied
        va = make_uint4(0, 0, 0, 0);
        vb = make_uint4(0, 0, 0, 0);
        if (pa && kn < k) va = pa[(k0 + FBK) / 8];
        if (pb && kn < k) vb = pb[(k0 + FBK) / 8];
#pragma unroll
        for (int kk = 0; kk < FBK; ++kk) {
            const float4 a0 = *reinterpret_cast<const float4*>(&As[kk][tx * 4]);
            const float4 a1 = *reinterpret_cast<const float4*>(&As[kk][64 + tx * 4]);
            const float4 b0 = *reinterpret_cast<const float4*>(&Bs[kk][ty * 4]);
            const float4 b1 = *reinterpret_cast<const float4*>(&Bs[kk][64 + ty * 4]);
            const float a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            const float b[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
            for (int r = 0; r < 8; ++r)
#pragma unroll
                for (int c = 0; c < 8; ++c) acc[r][c] = fmaf(a[r], b[c], acc[r][c]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        const int j = j0 + (c < 4 ? ty * 4 + c : 64 + ty * 4 + c - 4);
        if (j >= n) continue;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int i = i0 + (r < 4 ? tx * 4 + r : 64 + tx * 4 + r - 4);
            if (i >= m) continue;
            float* o = C + (size_t) i + (size_t) j * ldc;
            *o = beta == 0.f ? alpha * acc[r][c] : alpha * acc[r][c] + beta * *o;   // beta 0: C unread
        }
    }
}

// v_cvt_f32_f16 is the default: on the real model it measured 128.6 prompt tok/s against 126.4 with the integer
// conversion (1,536 tokens, two runs each); STRATA_MINIBLAS_F16CVT=0 selects the integer one.
bool f16_hwcvt() {
    static const bool on = [] { const char* v = std::getenv("STRATA_MINIBLAS_F16CVT"); return !(v && *v == '0'); }();
    return on;
}

bool fast_off() {
    static const bool off = [] { const char* v = std::getenv("STRATA_MINIBLAS_GENERIC"); return v && *v && *v != '0'; }();
    return off;
}

// The fast path's conditions: TN, the same 16-bit type in, f32 out, k and both leading dimensions multiples of 8 and
// 16-byte aligned operands (the 8-wide vector loads).  Anything else takes the tiled kernel.
bool launch_fast(hipStream_t s, bool ta, bool tb, hipDataType at, hipDataType bt, hipDataType ct, int m, int n, int k,
                 float alpha, const void* A, int lda, const void* B, int ldb, float beta, void* C, int ldc,
                 hipError_t& e) {
    if (fast_off() || !ta || tb || at != bt || (at != HIP_R_16F && at != HIP_R_16BF) || ct != HIP_R_32F) return false;
    if (k % 8 || lda % 8 || ldb % 8 || (reinterpret_cast<uintptr_t>(A) & 15) || (reinterpret_cast<uintptr_t>(B) & 15))
        return false;
    const dim3 grid((m + FBM - 1) / FBM, (n + FBN - 1) / FBN);
    if (at == HIP_R_16BF)
        hipLaunchKernelGGL((gemm_tn16<true, false>), grid, dim3(THREADS), 0, s, m, n, k, alpha, (const uint16_t*) A, lda,
                           (const uint16_t*) B, ldb, beta, (float*) C, ldc);
    else if (f16_hwcvt())
        hipLaunchKernelGGL((gemm_tn16<false, true>), grid, dim3(THREADS), 0, s, m, n, k, alpha, (const uint16_t*) A, lda,
                           (const uint16_t*) B, ldb, beta, (float*) C, ldc);
    else
        hipLaunchKernelGGL((gemm_tn16<false, false>), grid, dim3(THREADS), 0, s, m, n, k, alpha, (const uint16_t*) A, lda,
                           (const uint16_t*) B, ldb, beta, (float*) C, ldc);
    e = hipGetLastError();
    return true;
}

template <typename TA, typename TB, typename TC>
hipError_t launch(hipStream_t s, bool ta, bool tb, int m, int n, int k, float alpha, const void* A, int lda,
                  const void* B, int ldb, float beta, void* C, int ldc) {
    const dim3 grid((m + BM - 1) / BM, (n + BN - 1) / BN);
    hipLaunchKernelGGL((gemm_tiled<TA, TB, TC>), grid, dim3(THREADS), 0, s, ta, tb, m, n, k, alpha, (const TA*) A, lda,
                       (const TB*) B, ldb, beta, (TC*) C, ldc);
    return hipGetLastError();
}

template <typename TA, typename TB>
hipError_t by_c(hipDataType c, hipStream_t s, bool ta, bool tb, int m, int n, int k, float alpha, const void* A,
                int lda, const void* B, int ldb, float beta, void* C, int ldc, bool& ok) {
    ok = true;
    switch (c) {
    case HIP_R_32F: return launch<TA, TB, float>(s, ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
    case HIP_R_16F: return launch<TA, TB, __half>(s, ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
    case HIP_R_16BF: return launch<TA, TB, uint16_t>(s, ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
    default: ok = false; return hipSuccess;
    }
}

const char* type_name(hipDataType t) {
    return t == HIP_R_32F ? "f32" : t == HIP_R_16F ? "f16" : t == HIP_R_16BF ? "bf16" : "other";
}

// STRATA_MINIBLAS_TIME=1: each GemmEx outside a stream capture is synchronized and timed (this serializes it with the
// engine's other work: an upper bound of the GEMM time, for measurement only); totals are printed at exit.
struct Timing {
    std::mutex mu;
    long long calls = 0, captured = 0;
    double ms = 0, flop = 0;
    ~Timing() {
        if (calls || captured)
            std::fprintf(stderr, "[mini-hipblas] timed %lld GemmEx (%lld more inside captures, untimed): %.1f ms, "
                                 "%.1f GFLOP, %.3f TFLOP/s\n", calls, captured, ms, flop / 1e9,
                         ms > 0 ? flop / (ms * 1e9) : 0.0);
    }
};
Timing& timing() { static Timing t; return t; }
bool time_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_MINIBLAS_TIME"); return v && *v && *v != '0'; }();
    return on;
}

}  // namespace

extern "C" {

hipblasStatus_t hipblasCreate(hipblasHandle_t* handle) {
    if (handle == nullptr) return HIPBLAS_STATUS_INVALID_VALUE;
    *handle = new (std::nothrow) Handle;
    if (log_on()) std::fprintf(stderr, "[mini-hipblas] handle created (GPU tiled GEMM, no rocBLAS)\n");
    return *handle ? HIPBLAS_STATUS_SUCCESS : HIPBLAS_STATUS_ALLOC_FAILED;
}

hipblasStatus_t hipblasDestroy(hipblasHandle_t handle) {
    delete static_cast<Handle*>(handle);
    return HIPBLAS_STATUS_SUCCESS;
}

hipblasStatus_t hipblasSetStream(hipblasHandle_t handle, hipStream_t stream) {
    if (handle == nullptr) return HIPBLAS_STATUS_HANDLE_IS_NULLPTR;
    static_cast<Handle*>(handle)->stream = stream;
    return HIPBLAS_STATUS_SUCCESS;
}

hipblasStatus_t hipblasGetStream(hipblasHandle_t handle, hipStream_t* stream) {
    if (handle == nullptr) return HIPBLAS_STATUS_HANDLE_IS_NULLPTR;
    if (stream == nullptr) return HIPBLAS_STATUS_INVALID_VALUE;
    *stream = static_cast<Handle*>(handle)->stream;
    return HIPBLAS_STATUS_SUCCESS;
}

// rocBLAS picks its own math mode and workspace; this kernel needs neither.
hipblasStatus_t hipblasSetMathMode(hipblasHandle_t handle, hipblasMath_t) {
    return handle ? HIPBLAS_STATUS_SUCCESS : HIPBLAS_STATUS_HANDLE_IS_NULLPTR;
}
hipblasStatus_t hipblasSetWorkspace(hipblasHandle_t handle, void*, size_t) {
    return handle ? HIPBLAS_STATUS_SUCCESS : HIPBLAS_STATUS_HANDLE_IS_NULLPTR;
}

hipblasStatus_t hipblasGemmEx(hipblasHandle_t handle, hipblasOperation_t transA, hipblasOperation_t transB, int m, int n,
                              int k, const void* alpha, const void* A, hipDataType aType, int lda, const void* B,
                              hipDataType bType, int ldb, const void* beta, void* C, hipDataType cType, int ldc,
                              hipblasComputeType_t computeType, hipblasGemmAlgo_t) {
    if (handle == nullptr) return HIPBLAS_STATUS_HANDLE_IS_NULLPTR;
    if (alpha == nullptr || beta == nullptr || m < 0 || n < 0 || k < 0) return HIPBLAS_STATUS_INVALID_VALUE;
    if ((transA != HIPBLAS_OP_N && transA != HIPBLAS_OP_T) || (transB != HIPBLAS_OP_N && transB != HIPBLAS_OP_T))
        return HIPBLAS_STATUS_NOT_SUPPORTED;
    if (computeType != HIPBLAS_COMPUTE_32F && computeType != HIPBLAS_COMPUTE_32F_PEDANTIC &&
        computeType != HIPBLAS_COMPUTE_32F_FAST_16F && computeType != HIPBLAS_COMPUTE_32F_FAST_16BF &&
        computeType != HIPBLAS_COMPUTE_32F_FAST_TF32)
        return HIPBLAS_STATUS_NOT_SUPPORTED;
    const bool ta = transA == HIPBLAS_OP_T, tb = transB == HIPBLAS_OP_T;
    if (lda < (ta ? (k > 1 ? k : 1) : (m > 1 ? m : 1)) || ldb < (tb ? (n > 1 ? n : 1) : (k > 1 ? k : 1)) ||
        ldc < (m > 1 ? m : 1))
        return HIPBLAS_STATUS_INVALID_VALUE;
    if (m == 0 || n == 0) return HIPBLAS_STATUS_SUCCESS;
    const float a = *static_cast<const float*>(alpha), b = *static_cast<const float*>(beta);   // host pointer mode
    if (log_on()) {
        static std::mutex mu;
        static std::set<std::tuple<int, int, int, int, int, int, int, int>> seen;
        std::lock_guard<std::mutex> g(mu);
        if (seen.insert({m, n, k, (int) ta, (int) tb, (int) aType, (int) bType, (int) cType}).second)
            std::fprintf(stderr, "[mini-hipblas] GemmEx %c%c m=%d n=%d k=%d A=%s B=%s C=%s (GPU)\n", ta ? 'T' : 'N',
                         tb ? 'T' : 'N', m, n, k, type_name(aType), type_name(bType), type_name(cType));
    }
    const hipStream_t s = static_cast<Handle*>(handle)->stream;
    if (k == 0 && b == 1.f) return HIPBLAS_STATUS_SUCCESS;
    hipError_t e = hipSuccess;
    bool ok = aType == bType;
    hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
    const bool timed = time_on() && hipStreamIsCapturing(s, &cap) == hipSuccess && cap == hipStreamCaptureStatusNone;
    if (time_on() && !timed) { std::lock_guard<std::mutex> g(timing().mu); ++timing().captured; }
    if (timed) (void) hipStreamSynchronize(s);
    const auto t0 = std::chrono::steady_clock::now();
    if (ok && launch_fast(s, ta, tb, aType, bType, cType, m, n, k, a, A, lda, B, ldb, b, C, ldc, e)) {
        // done: the fast TN 16-bit kernel
    } else if (ok) {
        switch (aType) {
        case HIP_R_16F: e = by_c<__half, __half>(cType, s, ta, tb, m, n, k, a, A, lda, B, ldb, b, C, ldc, ok); break;
        case HIP_R_16BF: e = by_c<uint16_t, uint16_t>(cType, s, ta, tb, m, n, k, a, A, lda, B, ldb, b, C, ldc, ok); break;
        case HIP_R_32F: e = by_c<float, float>(cType, s, ta, tb, m, n, k, a, A, lda, B, ldb, b, C, ldc, ok); break;
        default: ok = false;
        }
    }
    if (!ok) return HIPBLAS_STATUS_NOT_SUPPORTED;
    if (timed && e == hipSuccess) {
        (void) hipStreamSynchronize(s);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::lock_guard<std::mutex> g(timing().mu);
        ++timing().calls;
        timing().ms += ms;
        timing().flop += 2.0 * m * n * (double) k;
    }
    return e == hipSuccess ? HIPBLAS_STATUS_SUCCESS : HIPBLAS_STATUS_EXECUTION_FAILED;
}

}  // extern "C"
