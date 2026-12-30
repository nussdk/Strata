# BUILD-REPORT — conv-restore-prewarm CUDA engine build

Date: 2026-12-16 (built on Windows, CUDA 13.2, MSVC 14.44 BuildTools)
Source: `C:\Users\nussd\nussdk-strata-fork`, branch `conv-restore-prewarm`, HEAD `f93f22a73`
("conversation release (#7749)"), working tree clean.
Changed in this build vs the prior engine: `engine/src/program/generate.cpp`,
`engine/include/strata/core/conversation_cache.hpp`, `engine/src/core/conversation_cache_test.cpp`
(test not built: STRATA_BUILD_TESTS=OFF).

## Result: SUCCESS

- Output binary: `C:\Users\nussd\nussdk-strata-fork\engine\build-prewarm-f93f22a\strata.exe`
- Size: 215,205,888 bytes (~205 MiB), mtime 2026-12-16 18:27 local
- `strata.exe --version` → `strata 0.1.83`; `--geometry` self-check → `q4_lite`
- Build log: `C:\Users\nussd\nussdk-strata-fork\build-prewarm.log` (172/172 steps, BUILD-OK,
  warnings only — no errors)
- The production engine directory was NOT touched. No server was restarted or stopped.

## How the production binary was built (findings)

- Production engine: `C:\Users\nussd\AppData\Local\Strata\components\shapes\q4_lite\engine\0.1.80-windows-x86_64-cuda13-flush\strata.exe`
  (195,403,264 bytes, 2026-12-15 23:28). It was built from the OLDER tree
  `C:\Users\nussd\Strata-src\engine` (v0.2.31-era, dirty) by `C:\Users\nussd\build-flush2.bat`
  (log: `C:\Users\nussd\build-flush.log`, ended 23:28 = binary mtime). It has no BUILD.json.
- The official Windows release path is `tools/packaging/build_cuda_windows.py` (variant `cuda13`,
  `SHAPE=q4_lite`), but that produces the packaged `strata-q4-lite` component with vision; the
  running server uses a plain hand-built `strata.exe`, so the build-flush2.bat flags were reused.

## Build command used (fresh build dir, same flags as production)

Script kept at repo root: `build-prewarm-f93f22a.bat`. Equivalent to:

```bat
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
set PATH=C:\Users\nussd\AppData\Local\Packages\PythonSoftwareFoundation.Python.3.12_qbz5n2kfra8p0\LocalCache\local-packages\Python312\Scripts;%PATH%
set CUDA=C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.2
cd /d C:\Users\nussd\nussdk-strata-fork\engine
cmake -G Ninja -S . -B build-prewarm-f93f22a -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_PORTABLE=ON -DSTRATA_GEOMETRY=q4_lite -DSTRATA_BUILD_HY4_FLASH=OFF -DCMAKE_CUDA_ARCHITECTURES=75-real;86-real;89-real;120-real;120-virtual -DCMAKE_CUDA_COMPILER="%CUDA%/bin/nvcc.exe" -DCUDAToolkit_ROOT="%CUDA%"
cmake --build build-prewarm-f93f22a -j 6 --target strata
```

Deliberate differences vs the production build (build-flush2.bat):

1. Source tree: the fork (0.2.33 / engine 0.1.83) instead of the older Strata-src (0.2.31-era).
2. `STRATA_OWN_CPU_QUANT` left at the fork default **ON** (Strata's own CPU quant layer, no
   ggml-cpu link). The production build used OFF (ggml-cpu pool). This matches the fork's own
   release pipeline (`build_cuda_windows.py` does not set it), but it is a real behavioral
   difference in the CPU expert-pool code path — watch first-run output quality/latency.
   Set `-DSTRATA_OWN_CPU_QUANT=OFF` and rebuild if ggml-cpu parity is required.
3. `STRATA_BUILD_HY4_FLASH=OFF` kept (unrelated model family; CUDA 13.2 CCCL needs
   `/Zc:preprocessor`, which the MSVC toolset did not pass in the earlier finding).
4. `STRATA_GEOMETRY=q4_lite` and arch list `75;86;89;120 + 120-virtual` kept identical to
   production (RTX 3070 = sm_86 gets machine code).

## Swap procedure (DO NOT run automatically — manual, with the server stopped)

The running server (this session's chat depends on it) must be stopped before the binary file
can be replaced. Nothing below was executed.

a) **Back up the production engine dir** (from an elevated-or-normal PowerShell, server stopped):

```powershell
$prod = "C:\Users\nussd\AppData\Local\Strata\components\shapes\q4_lite\engine\0.1.80-windows-x86_64-cuda13-flush"
Stop-Process -Name strata -ErrorAction SilentlyContinue   # or: strata launch --stop, if the Terminal manages it
Copy-Item $prod "$prod.bak-f93f22a" -Recurse              # or copy strata.exe to strata.exe.bak-f93f22a
```

(Also back up the launcher config: `Copy-Item C:\Users\nussd\AppData\Local\Strata\launch\strata-qwen4.json ...json.bak-f93f22a`.)

b) **Place the new binary** — two options:

- Non-destructive (recommended): copy the new exe into a NEW version dir and point the
  launcher at it:

```powershell
$new = "C:\Users\nussd\AppData\Local\Strata\components\shapes\q4_lite\engine\0.1.83-windows-x86_64-cuda13-prewarm"
New-Item -ItemType Directory $new | Out-Null
Copy-Item "C:\Users\nussd\nussdk-strata-fork\engine\build-prewarm-f93f22a\strata.exe" $new
# then edit strata-qwen4.json "exe" -> "$new\strata.exe"
```

- In-place: `Copy-Item ...\build-prewarm-f93f22a\strata.exe $prod\strata.exe -Force` (only after step a).

c) **Relaunch with the existing launcher config**:

```powershell
C:\Users\nussd\AppData\Local\Strata\terminal\current\python\python.exe `
  C:\Users\nussd\Strata-src\terminal\serve\server.py --engine strata `
  --config C:\Users\nussd\AppData\Local\Strata\launch\strata-qwen4.json --host 127.0.0.1 --port 8080
```

(or the usual `strata launch` route if the Terminal owns the server; the config file already
carries every model argument, env vars `STRATA_MTP_KEEP/STRATA_HOST_CORE/STRATA_ADAPT_NOWAIT`,
log path `K:\Downloads\llama-cache\strata-engine.log`, and the conversation-spill flags).
Verify afterwards: `curl http://127.0.0.1:8080/health`, `/v1/models`, and one chat completion.

## Notes / limits

- Free space on C: was ~7.2 GiB after the build; the build dir `engine\build-prewarm-f93f22a`
  can be deleted after the swap is validated (keep `build-prewarm.log` and the bat if useful).
- The conversation-release feature also touches `terminal/serve/server.py` (POST
  /v1/conversation/release). The engine binary alone does not add that HTTP route; the running
  Python server comes from `C:\Users\nussd\Strata-src\terminal` — if the release endpoint is
  wanted, the server code must be run from this fork's `terminal/` instead (not done here).
- Tests were not built/run (STRATA_BUILD_TESTS=OFF, matching the production build). The
  changed conversation-cache test would need the `cpu-check` preset build.