# Local Drift from Upstream (`Niko1221/Strata`)

**Local branch:** `local-win-conv-cache`  
**Base:** `origin/main` @ `464a7bde8` (`v0.2.44` / engine `0.1.96`)  
**Previous local branch backup:** `local-win-conv-cache-v0.2.33` (`90bfe9b6c`, branched from `conv-restore-prewarm` / PR [#9992](https://github.com/Niko1221/Strata/pull/9992))  
**Updated:** 2026-12-25

> Keep `conv-restore-prewarm` untouched (original PR #9992 branch, shipped in `v0.2.37`). Do not push `local-win-conv-cache` to `conv-restore-prewarm`.

## Why this branch exists

On a 48 GB Windows host running Qwen4-35B-A3B (`--max-context 262144`, `k8v4`, ~19 GiB pinned expert arena), physical `ullAvailPhys` regularly sits around 2.6–3.3 GiB while Windows commit (`RAM + page file`) still has 30+ GiB free. A ~255k conversation snapshot is ~3.0 GiB, so upstream's default physical-RAM gate (`need + 2560 MiB <= min(ullAvailPhys, commit)`) refused both parking and SSD restore.

## Local engine patches

| Change | Files | Upstream status / Rebase note |
|---|---|---|
| **1. Evict RAM-parked entries before SSD restore** | — | **Upstreamed** in `origin/main` (`v0.2.44`). Local hunk dropped (upstream also guards `parked.serial` during eviction and beats the watchdog during slow SSD I/O). |
| **2. Keep persistent SSD spill files on RAM-gate refusal** | — | **Upstreamed** in `origin/main` (`v0.2.44`, `take_serial(..., bool* ram_short)`). Local hunk dropped. |
| **3. Windows commit-backed admission for conversation cache only (`sample_host_commit_memory()`)** | `engine/include/strata/core/conversation_memory.hpp`, `engine/src/core/conversation_memory.cpp`, `engine/src/core/conversation_memory_test.cpp`, `engine/src/program/generate.cpp` | **Local-only.** Uses Windows `commit` (`ullAvailPageFile` + pagefile growth) instead of `min(ullAvailPhys, commit)` strictly for `park_source` (including the `spill_direct` 512 MiB path), SSD restore `limits.admit` + RAM-eviction `admit`, and host K/V exchange. Leaves `sample_host_memory()` unchanged for startup/expert-arena/auto-cache sizing. Upstream intentionally avoids paging parked RAM entries by default (`#2049`), so if ever upstreamed this should be opt-in. |

## Note on PR #9992 (`conv-restore-prewarm`)

- Copy-stream prewarm and QUIT flush shipped in **Strata `v0.2.37`**.
- `POST /v1/conversation/release` (commits `f93f22a73` / `b7fc38701` on `conv-restore-prewarm`) is **not** in `origin/main` (`v0.2.44`).

## Related local config (outside this repo)

* `C:\Users\nussd\AppData\Local\Strata\launch\strata-qwen4.json`
  * `"exe"` → `C:\Users\nussd\nussdk-strata-fork\engine\build-prewarm-f93f22a\strata.exe`
  * `--conversation-cache-mib 4096` (holds 1 hot 256k session in RAM, spills any 2nd to the 32 GiB SSD tier)
  * `--conversation-cache-min-tokens 16384` (prevents small side/subagent requests from churning RAM/SSD)
  * `--conversation-cache-min-free-mib 256`
* `C:\Users\nussd\strata-patched\start-patched.cmd`
  * Runs `serve\server.py` from `C:\Users\nussd\nussdk-strata-fork\terminal`
  * Bound to `--host 0.0.0.0 --port 8080` (reachable on both `127.0.0.1:8080` and LAN `192.168.10.249:8080`)

## Rebuilding locally

Stop the running server, then run:
```bat
C:\Users\nussd\nussdk-strata-fork\build-incremental.bat
```
(Reuses `engine\build-prewarm-f93f22a` for fast incremental Ninja builds; use `build-prewarm-f93f22a.bat` for a clean rebuild.)
