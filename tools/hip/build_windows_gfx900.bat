@echo off
rem Experimental Windows gfx900 source build. Never installs drivers or runs GPU tests.
rem Prerequisites: CMake/Ninja/Git on this process PATH, MSVC+SDK, extracted Windows TheRock gfx900 SDK.
rem Required: STRATA_EXPERIMENTAL_GFX900_WINDOWS=1, STRATA_GFX900_ROCM_ROOT, STRATA_GFX900_VS_ROOT.
rem Usage: build_windows_gfx900.bat wave64|engine
setlocal
if not "%STRATA_EXPERIMENTAL_GFX900_WINDOWS%"=="1" (echo Explicit Windows gfx900 research opt-in required. & exit /b 2)
if /i "%~1"=="wave64" (set "TARGETS=hip_wave64_intrinsics") else if /i "%~1"=="engine" (set "TARGETS=strata strata-device hip_prefill_gemm") else (echo Usage: %~nx0 wave64^|engine & exit /b 2)
if not exist "%STRATA_GFX900_ROCM_ROOT%\lib\llvm\bin\clang++.exe" (echo Missing TheRock compiler. & exit /b 2)
if not exist "%STRATA_GFX900_VS_ROOT%\VC\Auxiliary\Build\vcvars64.bat" (echo Missing MSVC environment. & exit /b 2)
for %%I in ("%~dp0..\..") do set "SRC=%%~fI"
set "PATH=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer;%PATH%"
call "%STRATA_GFX900_VS_ROOT%\VC\Auxiliary\Build\vcvars64.bat"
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
cmake -G Ninja -S "%SRC%" -B "%SRC%\build-gfx900-win" -DCMAKE_BUILD_TYPE=Release ^
 -DSTRATA_HIP_GFX900=ON -DSTRATA_ENABLE_HIP=OFF -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_BUILD_TESTS=ON ^
 -DSTRATA_PREFILL_MMQ=OFF -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_PORTABLE=ON ^
 -DCMAKE_HIP_ARCHITECTURES=gfx900 ^
 "-DCMAKE_C_COMPILER=%ROCM_F%/lib/llvm/bin/clang.exe" ^
 "-DCMAKE_CXX_COMPILER=%ROCM_F%/lib/llvm/bin/clang++.exe" ^
 "-DCMAKE_HIP_COMPILER=%ROCM_F%/lib/llvm/bin/clang++.exe" ^
 "-DCMAKE_HIP_COMPILER_ROCM_ROOT=%ROCM_F%" "-DCMAKE_PREFIX_PATH=%ROCM_F%" ^
 "-DCMAKE_HIP_FLAGS=--rocm-path=%ROCM_F% --rocm-device-lib-path=%ROCM_F%/lib/llvm/amdgcn/bitcode"
if errorlevel 1 exit /b 1
cmake --build "%SRC%\build-gfx900-win" --target %TARGETS% --parallel 2
exit /b %errorlevel%
