@echo off
rem Rebuild the CUDA engine from the fork (branch conv-restore-prewarm, HEAD f93f22a73)
rem with the SAME flags as the production 0.1.80-windows-x86_64-cuda13-flush build
rem (C:\Users\nussd\build-flush2.bat), but from C:\Users\nussd\nussdk-strata-fork\engine
rem into a FRESH build dir. The production binary dir is NOT touched.
rem
rem Differences vs build-flush2.bat, deliberate:
rem   - STRATA_GEOMETRY=q4_lite kept (the model pack is Qwen4-35B-A3B, 2048/512 shape).
rem   - STRATA_BUILD_HY4_FLASH=OFF kept (HY4-Flash is a different model family; the
rem     build-flush2 note about CUDA 13.2 CCCL + /Zc:preprocessor still applies).
rem   - STRATA_OWN_CPU_QUANT left at the fork default (ON): the fork's own release
rem     pipeline (tools/packaging/build_cuda_windows.py) does not set it, so the
rem     0.1.83-era engine ships with Strata's own CPU quant layer, no ggml link.
rem   - arch list = the production list: 75-real;86-real;89-real;120-real;120-virtual
rem     (RTX 3070 = sm_86 gets machine code).
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
set "PATH=C:\Users\nussd\AppData\Local\Packages\PythonSoftwareFoundation.Python.3.12_qbz5n2kfra8p0\LocalCache\local-packages\Python312\Scripts;%PATH%"
set "CUDA=C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.2"

cd /d C:\Users\nussd\nussdk-strata-fork\engine
if exist build-prewarm-f93f22a rmdir /s /q build-prewarm-f93f22a

echo === configuring ===
cmake -G Ninja -S . -B build-prewarm-f93f22a ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DSTRATA_ENABLE_CUDA=ON ^
  -DSTRATA_BUILD_TESTS=OFF ^
  -DSTRATA_NATIVE_EXPERTS=ON ^
  -DSTRATA_PORTABLE=ON ^
  -DSTRATA_GEOMETRY=q4_lite ^
  -DSTRATA_BUILD_HY4_FLASH=OFF ^
  -DCMAKE_CUDA_ARCHITECTURES=75-real;86-real;89-real;120-real;120-virtual ^
  -DCMAKE_CUDA_COMPILER="%CUDA%/bin/nvcc.exe" ^
  -DCUDAToolkit_ROOT="%CUDA%"
if errorlevel 1 (echo CONFIGURE-FAILED & exit /b 1)

echo === building strata ===
cmake --build build-prewarm-f93f22a -j 6 --target strata
if errorlevel 1 (echo BUILD-FAILED & exit /b 1)

echo === exe ===
dir build-prewarm-f93f22a\strata.exe
echo BUILD-OK