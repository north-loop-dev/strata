<h1 align="center">Strata for Windows + AMD Vega (gfx900)</h1>

<p align="center"><b>An unofficial, experimental fork of <a href="https://github.com/Niko1221/Strata">Strata</a> that runs its engine on a Radeon RX Vega 56 / 64 under Windows</b></p>

> **This is not the official Strata project.** Strata is made by Niko1221 and the Strata contributors. This fork is
> not affiliated with or endorsed by them. For supported graphics cards, the installer, models and help, use the
> [upstream repository](https://github.com/Niko1221/Strata). The upstream README is kept here as
> [README.upstream.md](README.upstream.md) (translations: [简体中文](README.zh-CN.md) · [日本語](README.ja.md) ·
> [Deutsch](README.de.md) · [Français](README.fr.md) · [Español](README.es.md) · [Português](README.pt-BR.md)).

## What this fork adds

Upstream Strata runs [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) on an ordinary PC.
Upstream does not support AMD Vega 10 (`gfx900`). An experimental **Linux** port for it was proposed to upstream in
[pull request #2009](https://github.com/Niko1221/Strata/pull/2009), which was closed without being merged
([docs/AMD_GFX900.md](docs/AMD_GFX900.md) comes from that pull request). This fork starts from that pull request and
adds what is needed to run the same engine on **Windows**, through the HIP 5.7 runtime that AMD's Radeon driver
already installs (`C:\Windows\System32\amdhip64.dll`).

It never installs drivers and never changes System32. The extra DLLs live only in the engine's own run folder.

## Status

- **Experimental.** Tested on one PC with one Radeon RX Vega 56 (8 GB) in October 2026, with a driver whose HIP
  runtime is 5.7. No further testing or maintenance is planned.
- In December 2026 the build script was run again on a PC without an AMD GPU: the build completes and the GPU code is
  code object v4, but nothing was started or run on a GPU then.
- **Based on upstream as of pull request #2009 (October 2026).** Later upstream changes are not included.
- **No installer support.** The installer scripts (`START-HERE.bat` / `setup.py`) refuse gfx900 on Windows.
  Everything below is done by hand.
- The Vega 56 has 8 GB of VRAM, less than upstream's 12 GB minimum. It worked with the IQ2_XS model and an 8192-token
  context. Images and multiple cards were not tested.

## Why Windows needs workarounds

| Problem on Windows with the Radeon driver | What this fork does |
| --- | --- |
| AMD TheRock's own HIP runtime cannot start the GPU (`Pal::CreatePlatform` fails) | The engine runs on the driver's HIP 5.7 runtime instead |
| HIP 5.7 lacks `hipGetDevicePropertiesR0600`, which a TheRock-built engine calls | `amdhip64_7.dll` forwards the driver runtime's functions by name and implements this one itself |
| TheRock's hipBLAS needs TheRock's runtime | `hipblas.dll` (mini_hipblas): the four GEMM calls the engine uses, on the GPU, without rocBLAS |
| The driver's runtime cannot read code object v6, and faults on v5 kernels with dynamic shared memory | Build everything with `-mcode-object-version=4 --no-offload-compress` |
| A crash when a kernel is first loaded inside a stream capture | The forwarder loads every kernel once before the first capture |

## Files in this fork

| File | Purpose |
| --- | --- |
| [tools/hip/probe_windows_gfx900.py](tools/hip/probe_windows_gfx900.py) | Read-only check of the driver's HIP runtime: lists devices, never allocates memory or launches kernels |
| [tools/hip/build_windows_gfx900_sysrt.bat](tools/hip/build_windows_gfx900_sysrt.bat) | Builds everything for the driver's runtime: the engine with code object v4, both DLLs, and a run folder |
| [tools/hip/build_windows_gfx900.bat](tools/hip/build_windows_gfx900.bat) | Configures and builds the gfx900 engine with TheRock's compiler (TheRock defaults, for TheRock's runtime) |
| [tools/hip/win_sysrt/hip57_forward.cpp](tools/hip/win_sysrt/hip57_forward.cpp) | Source of the `amdhip64_7.dll` forwarder |
| [tools/hip/win_sysrt/make_forward_def.ps1](tools/hip/win_sysrt/make_forward_def.ps1) | Writes the forwarder's `.def` from the installed driver's export list |
| [tools/hip/win_sysrt/mini_hipblas.hip](tools/hip/win_sysrt/mini_hipblas.hip) | Source of the small `hipblas.dll` |
| [tools/hip/win_sysrt/check_run_imports.ps1](tools/hip/win_sysrt/check_run_imports.ps1) | Checks, without running anything, that the installed driver's runtime has every HIP function the built programs import |
| `include/strata/platform/hip_compat/strata_hip.h`, `src/core/device.cu` | Small changes so the wave64 build uses the same Windows VRAM-budget code as upstream's Windows AMD build |

## What you need

- Windows 10 / 11 (64-bit) and a Radeon RX Vega 56 or 64 with a Radeon driver whose HIP runtime
  (`System32\amdhip64.dll`) has every HIP function the engine uses. Testing used a driver whose runtime is HIP 5.7;
  other driver versions are untested. Not every driver qualifies: one whose `amdhip64.dll` has file version
  10.0.3444.0 lacks `hipGraphUpload` and `hipLaunchHostFunc`, so `strata.exe` does not start with it (Windows reports
  a missing entry point). The build script checks the installed driver for this (step 2).
- AMD TheRock's Windows SDK with gfx900 support, extracted to a folder (testing used 7.14)
- Visual Studio 2022 Build Tools (MSVC and the Windows SDK), CMake, Ninja, Git and Python 3
- An internet connection for the first build: CMake downloads llama.cpp from GitHub with Git
- RAM and disk as upstream recommends for the model you pick ([docs/MODELS.md](docs/MODELS.md))

## Build and run

Run these from the repository folder in a Command Prompt, with CMake, Ninja and Git on `PATH`.

**1. Check the driver's runtime** (read-only):

```bat
python tools\hip\probe_windows_gfx900.py
```

**2. Build the engine and the two DLLs** with
[tools/hip/build_windows_gfx900_sysrt.bat](tools/hip/build_windows_gfx900_sysrt.bat):

```bat
set "STRATA_EXPERIMENTAL_GFX900_WINDOWS=1"
set "STRATA_GFX900_ROCM_ROOT=C:\path\to\therock-gfx900"
set "STRATA_GFX900_VS_ROOT=C:\path\to\VS2022\BuildTools"
tools\hip\build_windows_gfx900_sysrt.bat check
tools\hip\build_windows_gfx900_sysrt.bat
```

`check` only verifies the prerequisites and builds nothing. Without it, the script builds the engine with code
object v4 into `build-gfx900-sysrt`, builds `amdhip64_7.dll` and `hipblas.dll`, and copies `strata.exe`,
`strata-device.exe` and the two test programs next to them in `build-gfx900-sysrt\run`. Set `STRATA_GFX900_RUN_DIR`
for another run folder and `STRATA_GFX900_JOBS` for the number of parallel build jobs (default 2). Do not copy
TheRock's runtime DLLs into the run folder: the engine must load the forwarder as its `amdhip64_7.dll`.

The forwarder's export list is read from the `System32\amdhip64.dll` installed when you build, so run the script
again after you update or change the Radeon driver.

At the end, the script checks without running anything that the installed driver's runtime has every HIP function the
built programs import. If one is missing, it prints a `MISSING` line with the function names and exits with code 3:
the files are built, but the programs marked `MISSING` will not start with this driver. This check does not prove that
the GPU is found or that the engine works; the self-tests in step 3 do that.

`tools\hip\build_windows_gfx900.bat` builds the engine with TheRock's default code object. That build is for
TheRock's runtime and does not load on the driver's runtime.

<details>
<summary>The same build by hand</summary>

These are the commands used in testing, with local paths replaced by placeholders. Run them in an
"x64 Native Tools Command Prompt for VS 2022".

```bat
set "ROCM=C:\path\to\therock-gfx900"
set "ROCM_F=%ROCM:\=/%"
set "HIP_PLATFORM=amd"
set "HIP_PATH=%ROCM%"
set "ROCM_PATH=%ROCM%"
set "PATH=%ROCM%\bin;%ROCM%\lib\llvm\bin;%PATH%"
cmake -G Ninja -S . -B build-gfx900-sysrt -DCMAKE_BUILD_TYPE=Release ^
 -DSTRATA_HIP_GFX900=ON -DSTRATA_ENABLE_HIP=OFF -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_BUILD_TESTS=ON ^
 -DSTRATA_PREFILL_MMQ=OFF -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_PORTABLE=ON ^
 -DCMAKE_HIP_ARCHITECTURES=gfx900 ^
 "-DCMAKE_C_COMPILER=%ROCM_F%/lib/llvm/bin/clang.exe" ^
 "-DCMAKE_CXX_COMPILER=%ROCM_F%/lib/llvm/bin/clang++.exe" ^
 "-DCMAKE_HIP_COMPILER=%ROCM_F%/lib/llvm/bin/clang++.exe" ^
 "-DCMAKE_HIP_COMPILER_ROCM_ROOT=%ROCM_F%" "-DCMAKE_PREFIX_PATH=%ROCM_F%" ^
 "-DCMAKE_HIP_FLAGS=--rocm-path=%ROCM_F% --rocm-device-lib-path=%ROCM_F%/lib/llvm/amdgcn/bitcode -mcode-object-version=4 --no-offload-compress"
cmake --build build-gfx900-sysrt --target strata strata-device hip_wave64_intrinsics hip_prefill_gemm
set "RUN=C:\path\to\strata-gfx900-run"
mkdir "%RUN%"
powershell -NoProfile -ExecutionPolicy Bypass -File tools\hip\win_sysrt\make_forward_def.ps1 ^
 -ObjDump "%ROCM%\lib\llvm\bin\llvm-objdump.exe" -Out build-gfx900-sysrt\amdhip64_7.def
"%ROCM%\lib\llvm\bin\clang++.exe" -std=c++20 -O2 -D__HIP_PLATFORM_AMD__=1 -D_CRT_SECURE_NO_WARNINGS ^
 -I"%ROCM_F%/include" -D_DLL -D_MT -Xclang --dependent-lib=msvcrt -shared -fuse-ld=lld ^
 tools\hip\win_sysrt\hip57_forward.cpp -o "%RUN%\amdhip64_7.dll" -Xlinker /DEF:build-gfx900-sysrt\amdhip64_7.def
"%ROCM%\lib\llvm\bin\clang++.exe" -x hip --rocm-path=%ROCM_F% --rocm-device-lib-path=%ROCM_F%/lib/llvm/amdgcn/bitcode ^
 -std=c++20 -O3 --offload-arch=gfx900 -mcode-object-version=4 --no-offload-compress ^
 -D__HIP_PLATFORM_AMD__=1 -D__HIP_ROCclr__=1 -D_CRT_SECURE_NO_WARNINGS -D_DLL -D_MT -Xclang --dependent-lib=msvcrt ^
 -I"%ROCM_F%/include" -shared -fuse-ld=lld tools\hip\win_sysrt\mini_hipblas.hip -o "%RUN%\hipblas.dll" ^
 -L"%ROCM_F%/lib" -lamdhip64
for %E in (strata strata-device hip_wave64_intrinsics hip_prefill_gemm) do copy /y build-gfx900-sysrt\%E.exe "%RUN%\"
```

(In a `.bat` file, write `%%E` instead of `%E`.) The driver check at the end of the script, by hand:

```bat
powershell -NoProfile -ExecutionPolicy Bypass -File tools\hip\win_sysrt\check_run_imports.ps1 ^
 -ObjDump "%ROCM%\lib\llvm\bin\llvm-objdump.exe" -Def build-gfx900-sysrt\amdhip64_7.def -RunDir "%RUN%"
```

</details>

**3. Self-tests**, from the run folder:

```bat
hip_wave64_intrinsics.exe
hip_prefill_gemm.exe
strata-device.exe --selftest
```

**4. Chat server.** The model files (pack folder, GGUF shards, MTP head, tokenizer) are the same ones upstream's
installer prepares; this fork does not automate that step. The server reads a config in the installer's
`strata-<model>.json` format. Point `exe` at the run folder's `strata.exe`, add the run folder to `lib_dirs`, and
set `backend` to `hip`:

```json
{
  "exe": "C:\\path\\to\\strata-gfx900-run\\strata.exe",
  "lib_dirs": ["C:\\path\\to\\strata-gfx900-run"],
  "backend": "hip",
  "env": { "STRATA_PREFILL_CPU_SHARE": "auto" }
}
```

The other fields (`args`, `cwd`, `tokenizer`, `model_name`, `log`, `port`) are the same as in an installer-written
config. Then start the server from the repository folder:

```bat
python serve\server.py --engine strata --config C:\path\to\strata-iq2_xs.json --port 8080
```

The chat app and the API are at `http://127.0.0.1:8080`, as upstream describes.

## Measured results

October 2026, one PC, Radeon RX Vega 56 (8 GB), IQ2_XS with MTP, 8192-token context, through the chat server:

| Check | Result |
| --- | --- |
| `hip_wave64_intrinsics`, `hip_prefill_gemm`, `strata-device --selftest` | all pass |
| Writing answers | about 16 tokens/s |
| Reading a short prompt (70 tokens) | about 23 tokens/s |
| Reading a 1,536-token prompt | about 140 tokens/s with `STRATA_PREFILL_CPU_SHARE=auto` (129 without) |

The test PC's PCIe link measured only 3.4 GB/s host to device, which limits prompt speed. For comparison, the Linux
gfx900 port from pull request #2009 records 31.6 tokens/s for writing on a 16 GB MI25
([docs/AMD_GFX900.md](docs/AMD_GFX900.md)). These are single-PC results, not a benchmark average.

## Settings for the two DLLs

| Variable | Effect |
| --- | --- |
| `STRATA_SYSRT_LOG=1` | Prints which runtime was loaded, the converted device properties and each new GEMM shape (stderr) |
| `STRATA_SYSRT_PRELOAD=0` | Turns off loading every kernel before the first stream capture |
| `STRATA_MINIBLAS_F16CVT=0` | FP16 to FP32 by integer arithmetic instead of the hardware conversion |
| `STRATA_MINIBLAS_GENERIC=1` | Uses only the generic tiled GEMM kernel |
| `STRATA_MINIBLAS_TIME=1` | Times each GEMM outside stream captures and prints totals at exit (slows the engine) |

## Limitations

- Only gfx900 was tested, and only one card. With a second AMD card, the forwarder cannot match the adapter for the
  Windows VRAM budget, and the engine falls back to `hipMemGetInfo`.
- mini_hipblas is simpler and slower than rocBLAS. An unsupported GEMM call returns an error; nothing falls back to
  the CPU.
- Upstream's installer, updater and benchmark scripts are unchanged and do not know this setup.
- Starting the programs and finding the GPU were tested only with the HIP 5.7 driver from October 2026. With any
  other driver, run the build script's check and the self-tests before anything else.

## Credits and license

Strata is made by **Niko1221 and the Strata contributors** and is open source under the [MIT License](LICENSE). The
copyright notice and license text in [LICENSE](LICENSE) are upstream's and are kept unchanged. The Linux gfx900 port
that this fork builds on was proposed by [@sagentlab](https://github.com/sagentlab) in upstream
[pull request #2009](https://github.com/Niko1221/Strata/pull/2009) ([docs/AMD_GFX900.md](docs/AMD_GFX900.md)). The
changes in this fork are released under the same MIT License.

Strata uses parts of [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp). The model is
[Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) by the Qwen team, compressed by
[ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF), UkisAI and Unsloth. A few parts
and every model have their own licenses ([which ones](docs/HOW_IT_WORKS.md#license)). HIP, ROCm and TheRock are
AMD's projects.

Thank you to Niko1221 and everyone who contributed to Strata, and to @sagentlab for the Linux gfx900 port. If
Strata is useful to you, please support the upstream project:
[GitHub Sponsors](https://github.com/sponsors/Niko1221) or [Buy Me A Coffee](https://buymeacoffee.com/strataengine).

**About the Sponsor button:** the Sponsor button on this repository is set by
[.github/FUNDING.yml](.github/FUNDING.yml), which uses the same entries as upstream's on purpose. Both links go to
upstream's pages (Niko1221 on GitHub Sponsors, and Buy Me A Coffee), so anything given there supports the upstream
Strata project. This fork takes no donations.

**Reporting problems:** please report problems with this fork here, not to upstream Strata, which does not support it.
This fork is not maintained, so a report may not get an answer.
