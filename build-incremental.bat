@echo off
setlocal
echo === vcvars64 ===
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
set "PATH=C:\Users\nussd\AppData\Local\Packages\PythonSoftwareFoundation.Python.3.12_qbz5n2kfra8p0\LocalCache\local-packages\Python312\Scripts;%PATH%"
cd /d C:\Users\nussd\nussdk-strata-fork\engine
echo === incremental build strata ===
cmake --build build-prewarm-f93f22a -j 6 --target strata
if errorlevel 1 (echo BUILD-FAILED & exit /b 1)
echo === exe ===
dir build-prewarm-f93f22a\strata.exe
echo BUILD-OK
