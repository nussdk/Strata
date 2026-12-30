# Local Drift from Upstream (`Niko1221/Strata`)

**Local branch:** `local-win-conv-cache`  
**Base:** `origin/main` @ `464a7bde8` (`v0.2.44` / engine `0.1.96`)  
**Previous local branch backup:** `local-win-conv-cache-v0.2.33` (`90bfe9b6c`, branched from `conv-restore-prewarm` / PR [#9992](https://github.com/Niko1221/Strata/pull/9992))  
**Updated:** 2026-12-28

> Keep `conv-restore-prewarm` untouched (original PR #9992 branch, shipped in `v0.2.37`). Do not push `local-win-conv-cache` to `conv-restore-prewarm`.

## Why this branch exists

On a 48 GB Windows host running Qwen4-35B-A3B (`--max-context 262144`, `k8v4`, ~19 GiB pinned expert arena), physical `ullAvailPhys` regularly sits around 2.6–3.3 GiB while Windows commit (`RAM + page file`) still has 30+ GiB free. A ~255k conversation snapshot is ~3.0 GiB, so upstream's default physical-RAM gate (`need + 2560 MiB <= min(ullAvailPhys, commit)`) refused both parking and SSD restore.

## Local engine patches

| Change | Files | Upstream status / Rebase note |
|---|---|---|
| **1. Evict RAM-parked entries before SSD restore** | — | **Upstreamed** in `origin/main` (`v0.2.44`). Local hunk dropped (upstream also guards `parked.serial` during eviction and beats the watchdog during slow SSD I/O). |
| **2. Keep persistent SSD spill files on RAM-gate refusal** | — | **Upstreamed** in `origin/main` (`v0.2.44`, `take_serial(..., bool* ram_short)`). Local hunk dropped. |
| **3. Windows commit-backed admission for conversation cache only (`sample_host_commit_memory()`)** | `engine/include/strata/core/conversation_memory.hpp`, `engine/src/core/conversation_memory.cpp`, `engine/src/core/conversation_memory_test.cpp`, `engine/src/program/generate.cpp` | **Local-only.** Uses Windows `commit` (`ullAvailPageFile` + pagefile growth) instead of `min(ullAvailPhys, commit)` strictly for `park_source` (including the `spill_direct` 512 MiB path), SSD restore `limits.admit` + RAM-eviction `admit`, and host K/V exchange. Leaves `sample_host_memory()` unchanged for startup/expert-arena/auto-cache sizing. Upstream intentionally avoids paging parked RAM entries by default (`#2049`), so if ever upstreamed this should be opt-in. |
| **4. Sliced pinned RAM tier for NemoChonk (`ncx`) on Windows** | `engine/src/nemochonk/ncx/ncx_main.cu` | **Upstream PR [#12078](https://github.com/Niko1221/Strata/pull/12078)** (`nussdk:ncx-sliced-pinned-ram`). Replaces single contiguous `cudaHostAlloc` with `512 MiB` slices (`NCX_PIN_SLICE_MIB`, 16-byte aligned expert offsets, O(1) `pin_ptr`/`pin_dev` lookup, half-slice OOM fallback, raised Windows auto `win_pin_cap` to `28/22 GiB`, `tier.free_pin()` in `~Engine()`). Bypasses Windows WDDM's ~15 GiB single-allocation pin ceiling: raised pinned RAM on a 48 GB Windows host from `12–13.1 GiB` to **`30.18 GiB` (61 device-mapped slices)**, covering 100% of non-resident experts for `GSQ-RCO-IQ3_S` and lifting RTX 3070 8 GB decode from ~26–28 tok/s to **~39–41.5 tok/s** (prefill PCIe 5.9–11.3 -> 15.5–16.4 GB/s). |
| **5. Headless Windows VRAM extra margin (`NCX_VRAM_EXTRA_MIB`) + 32 MiB fine OOM retry** | `engine/src/nemochonk/ncx/ncx_main.cu` | **Local-only (opt-in).** Adds optional `NCX_VRAM_EXTRA_MIB` inside `ncx_mem_info()` on Windows discrete GPUs (`*fb = min(*tb, *fb + add)`) to reclaim WDDM's conservative free-VRAM margin on a headless compute GPU (RTX 3070 while display runs on GTX 1070), and lowers the expert-pool OOM retry backoff from `256 MiB` (8 tries) → `32 MiB` (32 tries, with a 32 MiB safety trim after backoff so CUDA graph capture never OOMs). |
| **6. Elastic KV trim + hot expert pool restore on compaction / rewind + tight KV shrink** | `engine/src/nemochonk/ncx/ncx_kvarena.hpp`, `engine/src/nemochonk/ncx/ncx_main.cu`, `engine/src/nemochonk/ncx/ncx_serve.inc` | **Local-only (candidate for upstream PR).** Adds `KvArena::shrink_to(tokens)` and `Engine::trim_kv_for(keep_tokens)` invoked on checkpoint restore (`ncx_ckpt_restore`) and STOP rollback (after `pp_end()`), unmapping freed VMM KV pages past the rewound position and calling `restore_hot_pool_after_kv()` so hot VRAM expert slots evicted during long context are reclaimed immediately after compaction/rewind instead of waiting for a full session reset. Also tightens `ensure_kv_for()`'s OOM fallback from a single `need_kv + 256 MiB` panic shrink to iterative `remaining_kv + 32 MiB` shrinks, avoiding ~400 MiB of unnecessary hot-expert eviction on 8 GB Windows GPUs. |

## Note on PR #9992 (`conv-restore-prewarm`)

- Copy-stream prewarm and QUIT flush shipped in **Strata `v0.2.37`**.
- `POST /v1/conversation/release` (commits `f93f22a73` / `b7fc38701` on `conv-restore-prewarm`) is **not** in `origin/main` (`v0.2.44`).

## Watching upstream: NemoChonk (`ncx`) SSD conversation-cache spill (hold)

**Updated:** 2026-12-29  
**Local preserved branch:** `ncx-conv-spill-helium` (`c46e85896`, branched from `origin/main` @ `464a7bde8` / `v0.2.44`, 6 files, `+2791 / -73`, local-only / not pushed). Bench worktrees (`strata-bench-helium`, `strata-bench-qwen4`, `strata-bench-user`) were removed after committing helium.

Holding off on opening an upstream PR or commenting until these settle (also note upstream `main` moved to `60ae5d102c` on 2026-12-29, and `AGENTS.md` forbids competing PRs and flags >600-line PRs without a scope-approved issue; HIP/SYCL/Metal were not built):

- **Issue [#11317](https://github.com/Niko1221/Strata/issues/11317)** (`OPEN`) — `[Engine] NemoChonk: disk tier for the conversation cache that survives restarts` (active discussion on USCE vs standalone disk tier).
- **PR [#10580](https://github.com/Niko1221/Strata/pull/10580)** (`OPEN`, `+340 / -5`, 3 files, `CONFLICTING`) — `[Engine] ncx serve: add opt-in disk tier for conversation cache (--conversation-cache-dir / --conversation-cache-gb)`.
- **PR [#11616](https://github.com/Niko1221/Strata/pull/11616)** (`DRAFT`, `+7274 / -1583`, 55 files, `CONFLICTING`) — `[Engine] Integrate NCX with USCE for unified RAM and SSD session caching`, stacked behind:
  - **Issue [#12086](https://github.com/Niko1221/Strata/issues/12086)** (`OPEN`) — `[Engine] Share an in-process SSD conversation cache (SnapshotStore) across split Qwen and native engines`
  - **PR #12190** (`DRAFT`) — `beforetheflood:pr-a/layer-split-ssd` (`SnapshotStore` base)

## Related local config (outside this repo)

* `C:\Users\nussd\AppData\Local\Strata\launch\strata-qwen4.json`
  * `"backend": "cuda"`, `"model_name": "qwen4-35b-a3b"`, `"idle_unload_s": 1800` (30 min idle unload), `"exe"` → `C:\Users\nussd\nussdk-strata-fork\engine\build-prewarm-f93f22a\strata.exe`
  * `--draft dflash2 --draft-model K:\Downloads\llama-cache\dflash2\strata\qwen4-35b-a3b-dflash2-onpolicy-q4_0.df2p --draft-fallback none --spec 8 --draft-conf 0.35` (`--mtp` kept only for `draft_vocab.bin`)
  * `--conversation-cache-mib 4096` (holds 1 hot 256k session in RAM, spills any 2nd to the 32 GiB SSD tier)
  * `--conversation-cache-min-tokens 16384` (prevents small side/subagent requests from churning RAM/SSD)
  * `--conversation-cache-min-free-mib 256`
* `C:\Users\nussd\AppData\Local\Strata\launch\strata-nemochonk.json`
  * `"backend": "cuda"`, `"idle_unload_s": 1800` (30 min idle unload), `"exe"` → `C:\Users\nussd\nussdk-strata-fork\engine\build-nemochonk\strata-nemochonk.exe` (built from CMake target `ncx`)
  * Model: `E:\Downloads\llama-cache\NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf` + `"nemochonk_dmtp5"` (`E:\Downloads\llama-cache\NemoChonk-Nano-95B-A7B-DMTP5.strata`) (`--ctx 262144`, `--kv q8_0`, `--vram-reserve-mib 0`, `--vram-gib 7.75`, `--spec 1`, `--conversation-cache-mib 4096`, `--conversation-cache-min-tokens 16384`, `--ram-gib 35`, `--cpu-experts 14`)
  * `"env"`: `NCX_RAM_KEEP_GIB=1.5`, `NCX_PAGEABLE_RAM_GIB=20`, `NCX_VRAM_EXTRA_MIB=480`, `NCX_PP_FRAC=0.88`, `NCX_PP_LM_FRAC=0.88`, `NCX_CPU_MAX_PINNED=24`, `NCX_CPU_MAX_PAGEABLE=24`, `NCX_SPEC_SAMPLED=1`, `NCX_MTP_DEPTH=3`, `NCX_SPEC_MAXT=8` (8 GB RTX 3070 + i7-14700KF: `1,357` hot VRAM slots / `7,627 MiB` VRAM, `30.17 GiB` pinned RAM, **~68–70.7 tok/s** decode!)
  * Note: removed stale Windows User env var `STRATA_ENGINE_BACKEND=hip` so Monitor uses NVML for NVIDIA GPUs
* `C:\Users\nussd\strata-patched\mcp-servers.json`
  * Shared MCP config passed via `--mcp-config` by `llama-swap.yaml`, `start-nemochonk.cmd`, and `start-patched.cmd` (`websearch` at `http://192.168.1.13:8889/mcp`, Bearer auth, SearXNG `web_search` / `news_search` / `fetch_page`)
* `C:\Users\nussd\strata-patched\llama-swap.yaml` & `start-llama-swap.cmd`
  * Runs `llama-swap` on `0.0.0.0:8888` (`-watch-config`) managing the exclusive `strata` group (`nemochonk-gsq-rco-iq3_s` + `qwen4-35b-a3b`), each binding Strata directly on `0.0.0.0:8080`
* `C:\Users\nussd\strata-patched\start-patched.cmd`, `start-nemochonk.cmd`, & `build-nemochonk.cmd`
  * Standalone Strata launchers (on `0.0.0.0:8080`) and NemoChonk `ncx` incremental build script

## Rebuilding locally

### Qwen4 (`strata.exe`)
Stop the running server, then run:
```bat
C:\Users\nussd\nussdk-strata-fork\build-incremental.bat
```
(Reuses `engine\build-prewarm-f93f22a` for fast incremental Ninja builds; use `build-prewarm-f93f22a.bat` for a clean rebuild.)

### NemoChonk (`strata-nemochonk.exe` / `ncx`)
Stop the running server, then run:
```bat
C:\Users\nussd\strata-patched\build-nemochonk.cmd
```
(Builds `--target ncx` for `sm_86` with `-DCCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING` for CUDA 13.2 + MSVC, and copies `build-nemochonk\ncx.exe` → `build-nemochonk\strata-nemochonk.exe`.)
