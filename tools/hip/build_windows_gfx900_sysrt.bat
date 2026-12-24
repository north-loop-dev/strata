@echo off
rem Experimental Windows gfx900 build for the HIP 5.7 runtime that the Radeon driver installs (README.md, "Build and run").
rem 1. Builds the engine with code object v4 and uncompressed bundles into build-gfx900-sysrt: the driver runtime's
rem    COMGR cannot read code object v6 (TheRock clang's default), and its CLR faults on v5 kernels with dynamic LDS.
rem 2. Builds the amdhip64_7.dll forwarder and the small hipblas.dll from tools\hip\win_sysrt.
rem 3. Copies the engine's executables next to them in a run folder.
rem 4. Checks, without running them, that the installed driver's runtime has every HIP function they import
rem    (exit 3 and the missing names if not: Windows would refuse to start those programs with this driver).
rem Never installs drivers, never changes System32, never runs anything on the GPU.
rem Prerequisites: CMake/Ninja/Git on this process PATH, MSVC+SDK, extracted Windows TheRock gfx900 SDK, Radeon driver.
rem The first configure downloads llama.cpp from GitHub with Git (CMake FetchContent).
rem Required: STRATA_EXPERIMENTAL_GFX900_WINDOWS=1, STRATA_GFX900_ROCM_ROOT, STRATA_GFX900_VS_ROOT.
rem Optional: STRATA_GFX900_RUN_DIR (default: build-gfx900-sysrt\run), STRATA_GFX900_JOBS (default: 2).
rem Usage: build_windows_gfx900_sysrt.bat [check]
rem   check: verifies the prerequisites and prints the folders; builds nothing.
setlocal
if not "%STRATA_EXPERIMENTAL_GFX900_WINDOWS%"=="1" (echo Explicit Windows gfx900 research opt-in required. & exit /b 2)
if not "%~1"=="" if /i not "%~1"=="check" (echo Usage: %~nx0 [check] & exit /b 2)
if not exist "%STRATA_GFX900_ROCM_ROOT%\lib\llvm\bin\clang++.exe" (echo Missing TheRock compiler. & exit /b 2)
if not exist "%STRATA_GFX900_ROCM_ROOT%\lib\llvm\bin\llvm-objdump.exe" (echo Missing llvm-objdump in the TheRock SDK. & exit /b 2)
if not exist "%STRATA_GFX900_VS_ROOT%\VC\Auxiliary\Build\vcvars64.bat" (echo Missing MSVC environment. & exit /b 2)
if not exist "%SystemRoot%\System32\amdhip64.dll" (echo Missing the Radeon driver's HIP runtime, System32\amdhip64.dll. & exit /b 2)

for %%I in ("%~dp0..\..") do set "SRC=%%~fI"
set "SYSRT=%SRC%\tools\hip\win_sysrt"
set "BUILD=%SRC%\build-gfx900-sysrt"
set "RUN=%STRATA_GFX900_RUN_DIR%"
if "%RUN%"=="" set "RUN=%BUILD%\run"
set "JOBS=%STRATA_GFX900_JOBS%"
if "%JOBS%"=="" set "JOBS=2"

set "PATH=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer;%PATH%"
call "%STRATA_GFX900_VS_ROOT%\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
where cmake >nul 2>nul || (echo CMake is not on PATH. & exit /b 2)
where ninja >nul 2>nul || (echo Ninja is not on PATH. & exit /b 2)
where git >nul 2>nul || (echo Git is not on PATH. CMake uses it to download llama.cpp on the first configure. & exit /b 2)
set "ROCM=%STRATA_GFX900_ROCM_ROOT%"
set "HIP_PLATFORM=amd"
set "HIP_PATH=%ROCM%"
set "ROCM_PATH=%ROCM%"
set "PATH=%ROCM%\bin;%ROCM%\lib\llvm\bin;%PATH%"
set "ROCM_F=%ROCM:\=/%"
set "CXX=%ROCM%\lib\llvm\bin\clang++.exe"

echo source: %SRC%
echo build:  %BUILD%
echo run:    %RUN%
if /i "%~1"=="check" (echo Prerequisites found. Nothing was built. & exit /b 0)

rem 1. The engine, code object v4, uncompressed.
cmake -G Ninja -S "%SRC%" -B "%BUILD%" -DCMAKE_BUILD_TYPE=Release ^
 -DSTRATA_HIP_GFX900=ON -DSTRATA_ENABLE_HIP=OFF -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_BUILD_TESTS=ON ^
 -DSTRATA_PREFILL_MMQ=OFF -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_PORTABLE=ON ^
 -DCMAKE_HIP_ARCHITECTURES=gfx900 ^
 "-DCMAKE_C_COMPILER=%ROCM_F%/lib/llvm/bin/clang.exe" ^
 "-DCMAKE_CXX_COMPILER=%ROCM_F%/lib/llvm/bin/clang++.exe" ^
 "-DCMAKE_HIP_COMPILER=%ROCM_F%/lib/llvm/bin/clang++.exe" ^
 "-DCMAKE_HIP_COMPILER_ROCM_ROOT=%ROCM_F%" "-DCMAKE_PREFIX_PATH=%ROCM_F%" ^
 "-DCMAKE_HIP_FLAGS=--rocm-path=%ROCM_F% --rocm-device-lib-path=%ROCM_F%/lib/llvm/amdgcn/bitcode -mcode-object-version=4 --no-offload-compress"
if errorlevel 1 exit /b 1
cmake --build "%BUILD%" --target strata strata-device hip_wave64_intrinsics hip_prefill_gemm --parallel %JOBS%
if errorlevel 1 exit /b 1

rem 2. amdhip64_7.dll: forwards the driver runtime's exports by name (the .def is read from the installed driver).
if not exist "%RUN%" mkdir "%RUN%"
if errorlevel 1 exit /b 1
powershell -NoProfile -ExecutionPolicy Bypass -File "%SYSRT%\make_forward_def.ps1" -ObjDump "%ROCM%\lib\llvm\bin\llvm-objdump.exe" -Out "%BUILD%\amdhip64_7.def"
if errorlevel 1 exit /b 1
"%CXX%" -std=c++20 -O2 -D__HIP_PLATFORM_AMD__=1 -D_CRT_SECURE_NO_WARNINGS -I"%ROCM_F%/include" -D_DLL -D_MT -Xclang --dependent-lib=msvcrt ^
 -shared -fuse-ld=lld "%SYSRT%\hip57_forward.cpp" -o "%RUN%\amdhip64_7.dll" -Xlinker /DEF:"%BUILD%\amdhip64_7.def" -Xlinker /IMPLIB:"%BUILD%\amdhip64_7_fwd.lib"
if errorlevel 1 exit /b 1

rem    hipblas.dll: the GEMM calls the engine uses, on the GPU, code object v4.
"%CXX%" -x hip --rocm-path=%ROCM_F% --rocm-device-lib-path=%ROCM_F%/lib/llvm/amdgcn/bitcode -std=c++20 -O3 ^
 --offload-arch=gfx900 -mcode-object-version=4 --no-offload-compress -D__HIP_PLATFORM_AMD__=1 -D__HIP_ROCclr__=1 -D_CRT_SECURE_NO_WARNINGS ^
 -D_DLL -D_MT -Xclang --dependent-lib=msvcrt -I"%ROCM_F%/include" ^
 -shared -fuse-ld=lld "%SYSRT%\mini_hipblas.hip" -o "%RUN%\hipblas.dll" -L"%ROCM_F%/lib" -lamdhip64 -Xlinker /IMPLIB:"%BUILD%\hipblas_mini.lib"
if errorlevel 1 exit /b 1

rem 3. The engine's executables next to the two DLLs (TheRock's runtime DLLs must not be in this folder).
for %%E in (strata.exe strata-device.exe hip_wave64_intrinsics.exe hip_prefill_gemm.exe) do call :copy_exe %%E || exit /b 1

rem 4. Without running anything: does the installed driver's runtime have every HIP function these programs import?
powershell -NoProfile -ExecutionPolicy Bypass -File "%SYSRT%\check_run_imports.ps1" -ObjDump "%ROCM%\lib\llvm\bin\llvm-objdump.exe" -Def "%BUILD%\amdhip64_7.def" -RunDir "%RUN%"
if errorlevel 3 (echo Built in %RUN%, but the programs marked MISSING will not start with this driver. & exit /b 3)
if errorlevel 1 exit /b 1
echo built: %RUN%
echo Next: run hip_wave64_intrinsics.exe, hip_prefill_gemm.exe and strata-device.exe --selftest in that folder.
exit /b 0

:copy_exe
copy /y "%BUILD%\%~1" "%RUN%\%~1" >nul
if errorlevel 1 (echo Could not copy %~1 to the run folder. & exit /b 1)
exit /b 0
