// hip57_forward.cpp - EXPERIMENTAL (Windows, gfx900 research): an `amdhip64_7.dll` that runs a TheRock-built engine on
// the HIP 5.7 runtime the Radeon driver installs (C:\Windows\System32\amdhip64.dll).
//
// Why: on a Vega 56 with the legacy Radeon driver, TheRock's own runtime fails `Pal::CreatePlatform` and sees no GPU,
// while the driver's HIP 5.7 runtime runs gfx900 kernels.  A header/ABI diff
// found every constant, enum, error code and hipKernelNodeParams identical between the
// two; only hipDeviceProp_t differs (HIP 6 grew it: hipGetDevicePropertiesR0600).  So this DLL forwards every
// export of the driver's runtime by name (the .def written by make_forward_def.ps1) and implements only
// hipGetDevicePropertiesR0600, from the driver's hipGetDeviceProperties (TheRock's hipDeviceProp_tR0000 has the
// HIP 5.7 layout, checked offset by offset) plus hipDeviceGetAttribute and DXGI for the fields HIP 5.7 lacks.
//
// It is placed only next to a copy of the engine in its own run folder; TheRock's runtime and System32 are untouched.
// STRATA_SYSRT_LOG=1 prints which runtime was loaded and every conversion, on stderr.
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dxgi1_4.h>
#include <hip/hip_runtime_api.h>
#include <hip/hip_deprecated.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace {

using GetPropsFn = hipError_t (*)(hipDeviceProp_tR0000*, int);
using GetAttrFn = hipError_t (*)(int*, hipDeviceAttribute_t, int);

bool log_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_SYSRT_LOG"); return v && *v && *v != '0'; }();
    return on;
}

HMODULE runtime() {
    static HMODULE m = [] {
        HMODULE h = LoadLibraryW(L"amdhip64.dll");
        if (log_on()) {
            wchar_t path[MAX_PATH] = L"(not loaded)";
            if (h) GetModuleFileNameW(h, path, MAX_PATH);
            std::fprintf(stderr, "[hip57-forward] driver runtime: %ls\n", path);
        }
        return h;
    }();
    return m;
}

template <typename F> F proc(const char* name) {
    HMODULE m = runtime();
    return m ? reinterpret_cast<F>(reinterpret_cast<void*>(GetProcAddress(m, name))) : nullptr;
}

// HIP 5.7 has no adapter LUID in its properties; Strata uses it to ask DXGI for the WDDM VRAM budget.  Take the one
// AMD adapter with dedicated VRAM (a second AMD card makes the match ambiguous: then the LUID stays zero and the
// engine falls back to hipMemGetInfo, as for any adapter DXGI cannot match).
bool amd_adapter_luid(size_t total_mem, LUID& out) {
    HMODULE dxgi = LoadLibraryW(L"dxgi.dll");
    if (!dxgi) return false;
    using CreateFactory = HRESULT(WINAPI*)(REFIID, void**);
    auto create = reinterpret_cast<CreateFactory>(reinterpret_cast<void*>(GetProcAddress(dxgi, "CreateDXGIFactory1")));
    IDXGIFactory1* factory = nullptr;
    if (!create || FAILED(create(__uuidof(IDXGIFactory1), (void**) &factory))) return false;
    int found = 0;
    for (UINT i = 0;; ++i) {
        IDXGIAdapter1* a = nullptr;
        if (factory->EnumAdapters1(i, &a) == DXGI_ERROR_NOT_FOUND || a == nullptr) break;
        DXGI_ADAPTER_DESC1 d{};
        if (SUCCEEDED(a->GetDesc1(&d)) && d.VendorId == 0x1002 && d.DedicatedVideoMemory > 0 &&
            !(d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) {
            ++found;
            out = d.AdapterLuid;
            if (log_on())
                std::fprintf(stderr, "[hip57-forward] DXGI AMD adapter %ls: device 0x%04x, luid 0x%08lx_0x%08lx, "
                             "%llu MiB dedicated (HIP: %llu MiB)\n", d.Description, d.DeviceId,
                             (unsigned long) d.AdapterLuid.HighPart, (unsigned long) d.AdapterLuid.LowPart,
                             (unsigned long long) (d.DedicatedVideoMemory >> 20), (unsigned long long) (total_mem >> 20));
        }
        a->Release();
    }
    factory->Release();
    return found == 1;
}

}  // namespace

// Exported as hipGetDevicePropertiesR0600 by the .def (a different C name keeps the header's declaration intact).
extern "C" hipError_t strata_hipGetDevicePropertiesR0600(hipDeviceProp_t* out, int device) {
    static const GetPropsFn get = proc<GetPropsFn>("hipGetDeviceProperties");
    static const GetAttrFn attr = proc<GetAttrFn>("hipDeviceGetAttribute");
    if (out == nullptr) return hipErrorInvalidValue;
    if (get == nullptr) return hipErrorNotInitialized;
    hipDeviceProp_tR0000 o{};
    const hipError_t e = get(&o, device);
    if (e != hipSuccess) return e;
    std::memset(out, 0, sizeof *out);
    std::memcpy(out->name, o.name, sizeof o.name);
    std::memcpy(out->gcnArchName, o.gcnArchName, sizeof o.gcnArchName);
    std::memcpy(out->maxThreadsDim, o.maxThreadsDim, sizeof o.maxThreadsDim);
    std::memcpy(out->maxGridSize, o.maxGridSize, sizeof o.maxGridSize);
    std::memcpy(out->maxTexture2D, o.maxTexture2D, sizeof o.maxTexture2D);
    std::memcpy(out->maxTexture3D, o.maxTexture3D, sizeof o.maxTexture3D);
#define C(f) out->f = o.f
    C(totalGlobalMem); C(sharedMemPerBlock); C(regsPerBlock); C(warpSize); C(maxThreadsPerBlock); C(clockRate);
    C(memoryClockRate); C(memoryBusWidth); C(totalConstMem); C(major); C(minor); C(multiProcessorCount);
    C(l2CacheSize); C(maxThreadsPerMultiProcessor); C(computeMode); C(clockInstructionRate); C(arch);
    C(concurrentKernels); C(pciDomainID); C(pciBusID); C(pciDeviceID); C(maxSharedMemoryPerMultiProcessor);
    C(isMultiGpuBoard); C(canMapHostMemory); C(integrated); C(cooperativeLaunch); C(cooperativeMultiDeviceLaunch);
    C(maxTexture1DLinear); C(maxTexture1D); C(hdpMemFlushCntl); C(hdpRegFlushCntl); C(memPitch);
    C(textureAlignment); C(texturePitchAlignment); C(kernelExecTimeoutEnabled); C(ECCEnabled); C(tccDriver);
    C(cooperativeMultiDeviceUnmatchedFunc); C(cooperativeMultiDeviceUnmatchedGridDim);
    C(cooperativeMultiDeviceUnmatchedBlockDim); C(cooperativeMultiDeviceUnmatchedSharedMem); C(isLargeBar);
    C(asicRevision); C(managedMemory); C(directManagedMemAccessFromHost); C(concurrentManagedAccess);
    C(pageableMemoryAccess); C(pageableMemoryAccessUsesHostPageTables);
#undef C
    out->sharedMemPerMultiprocessor = o.maxSharedMemoryPerMultiProcessor;
    out->sharedMemPerBlockOptin = o.sharedMemPerBlock;
    int v = 0;
    if (attr && attr(&v, hipDeviceAttributeSharedMemPerBlockOptin, device) == hipSuccess && v > 0)
        out->sharedMemPerBlockOptin = (size_t) v;
    if (attr && attr(&v, hipDeviceAttributeMaxBlocksPerMultiProcessor, device) == hipSuccess)
        out->maxBlocksPerMultiProcessor = v;
    out->deviceOverlap = o.concurrentKernels;
    out->unifiedAddressing = 1;
    LUID luid{};
    if (amd_adapter_luid(o.totalGlobalMem, luid)) {
        static_assert(sizeof luid == sizeof out->luid, "LUID is 8 bytes");
        std::memcpy(out->luid, &luid, sizeof luid);
        out->luidDeviceNodeMask = 1;
    }
    if (log_on())
        std::fprintf(stderr, "[hip57-forward] device %d: %s %s, %d CUs, wave %d, %llu MiB, luid %s\n", device, out->name,
                     out->gcnArchName, out->multiProcessorCount, out->warpSize,
                     (unsigned long long) (out->totalGlobalMem >> 20), out->luidDeviceNodeMask ? "set" : "unset");
    return hipSuccess;
}

// ---- kernel preload before the first stream capture --------------------------------------------------------------
// The engine crashed inside the driver's runtime (amdhip64.dll, access violation) while capturing its first verify
// graph, right after the runtime started loading a code object that had not been used yet.  A
// minimal program that first loads a code object inside a capture does NOT crash, so this
// both diagnoses and works around it: every kernel the executable registers is recorded, and before the first
// capture each one is loaded OUTSIDE the capture through hipFuncGetAttributes, its name printed first, so a crash
// in the load itself names its kernel.  STRATA_SYSRT_PRELOAD=0 turns it off.
namespace {
struct Registered { const void* host; std::string name; };
std::vector<Registered>& registered() { static std::vector<Registered> v; return v; }
std::mutex& reg_mu() { static std::mutex m; return m; }
bool preload_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_SYSRT_PRELOAD"); return !(v && *v == '0'); }();
    return on;
}
using RegisterFn = void (*)(void**, const void*, char*, const char*, unsigned int, void*, void*, void*, void*, int*);
using BeginCaptureFn = hipError_t (*)(hipStream_t, hipStreamCaptureMode);
using FuncAttrFn = hipError_t (*)(hipFuncAttributes*, const void*);
}  // namespace

extern "C" void strata___hipRegisterFunction(void** modules, const void* host, char* device_fn, const char* device_name,
                                             unsigned int thread_limit, void* tid, void* bid, void* block, void* grid,
                                             int* wsize) {
    static const RegisterFn real = proc<RegisterFn>("__hipRegisterFunction");
    {
        std::lock_guard<std::mutex> g(reg_mu());
        registered().push_back({host, device_name ? device_name : (device_fn ? device_fn : "?")});
    }
    if (real) real(modules, host, device_fn, device_name, thread_limit, tid, bid, block, grid, wsize);
}

extern "C" hipError_t strata_hipStreamBeginCapture(hipStream_t stream, hipStreamCaptureMode mode) {
    static const BeginCaptureFn real = proc<BeginCaptureFn>("hipStreamBeginCapture");
    static std::once_flag once;
    if (preload_on()) {
        std::call_once(once, [] {
            static const FuncAttrFn attr = proc<FuncAttrFn>("hipFuncGetAttributes");
            std::vector<Registered> all;
            {
                std::lock_guard<std::mutex> g(reg_mu());
                all = registered();
            }
            std::fprintf(stderr, "[hip57-forward] preloading %zu kernels before the first capture (exe base %p)\n",
                         all.size(), (void*) GetModuleHandleW(nullptr));
            std::fflush(stderr);
            int failed = 0;
            for (size_t i = 0; i < all.size(); ++i) {
                if (log_on()) {
                    std::fprintf(stderr, "[hip57-forward] load %zu %p %s\n", i, all[i].host, all[i].name.c_str());
                    std::fflush(stderr);
                }
                hipFuncAttributes fa{};
                if (attr == nullptr || attr(&fa, all[i].host) != hipSuccess) ++failed;
            }
            std::fprintf(stderr, "[hip57-forward] preload done: %zu kernels, %d not loadable\n", all.size(), failed);
            std::fflush(stderr);
        });
    }
    return real ? real(stream, mode) : hipErrorNotInitialized;
}

BOOL WINAPI DllMain(HINSTANCE, DWORD reason, LPVOID) {
    if (reason == DLL_PROCESS_ATTACH && log_on()) std::fprintf(stderr, "[hip57-forward] amdhip64_7.dll forwarder loaded\n");
    return TRUE;
}
