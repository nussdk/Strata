# Conversation release (#7749): client tags and `POST /v1/conversation/release`

Lets a client name its conversation (subagent sessions in particular) and free the parked K/V when the
conversation ends, instead of letting short-lived sessions occupy the conversation cache's slots
(4 by default, ~4-5 GB parked in total) until the LRU evicts them.

Unchanged: parking and reuse still happen by prompt prefix exactly as before; a request without a tag behaves
exactly as before.

## How it works

1. **Tagging a request.** `/v1/chat/completions` accepts the conversation tag either as the
   `X-Strata-Conversation-Key` header or the body field `strata_conversation_key` (the body field wins).
   A tag is 1-128 printable ASCII characters without spaces (`conversation_key_problem` in
   `terminal/serve/server_parts/core.py`); anything else is a 400. The server passes it to the engine as the
   `ckey=<tag>` GEN key (`StrataEngine.sampling_keys`, main engine only - the split engine refuses unknown
   GEN keys, and Hy4-Flash / Inkling / Ling-3.2 / Qwen4 return earlier).

2. **The engine indexes the parked entry.** `engine/src/program/generate.cpp`: after a request parks its
   conversation (`park_source`), the entry's serial goes into `conv_tags[tag]` (RAM tier). A newer park under
   the same tag drops the older entry (its bytes are freed, unless a borrow is reading it - then it stays
   parked but unindexed). The tag rides the entry as the runtime-only `SavedConversation::client_key`
   (`engine/include/strata/core/conversation_cache.hpp`); it is not written to session files. When an entry is
   evicted to the SSD spill tier, `spill_write` records `conv_spill_tags[tag] = <spill serial>` (under
   `conv_spill_mu`, because the background spill writer does that).

3. **Releasing.** The server sends `RELEASE <key>` between requests; the engine answers `REL <0|1> <bytes>`:
   - RAM tier: `ConversationCache::drop_serial(serial)` (new: removes the entry and returns its bytes; it is
     the serve loop's job to check `ConversationCache::guarded(serial)` first - a released entry a borrow is
     restoring goes into `conv_pending_delete` and is freed at the next line).
   - SSD tier: `ConversationSpill::drop_serial(serial)` deletes the file and its index entry.
   - Unknown or already-released key: `REL 0 0` - idempotent, never an error.
   - The engine logs `conversation cache: released ...; parked=P bytes=B`, which the server's `ConvCacheLog`
     parses (`RELEASED` regex), so `/metrics` and the Monitor's card show the freed cache.

4. **HTTP surface** (`terminal/serve/server.py`):
   - `POST /v1/conversation/release` with `{"key": "..."}` -> `200 {"released": bool, "bytes": int}`.
   - `DELETE /v1/conversation/<key>` (percent-decoded) -> same.
   - Both go through `Service.conversation_release` (FIFO-guarded like `/slots` save/restore; 501 when the
     engine is older and has no RELEASE, 503 when no model is loaded).

## Files changed

- `engine/include/strata/core/conversation_cache.hpp` - `SavedConversation::client_key` (runtime only);
  `ConversationCache::last_serial()`, `guarded(serial)`, `drop_serial(serial)`.
- `engine/src/core/conversation_cache_test.cpp` - checks for the new API (14420 checks pass, g++ -std=c++20).
- `engine/src/program/generate.cpp` - tag maps, `ckey=` GEN key, tagging at park, `RELEASE <key>` command,
  pending-delete drain, spill-tag recording, `#879` clear drops the tag maps.
- `terminal/serve/server_parts/core.py` - `conversation_key_problem`, `CONV_KEY_MAX`.
- `terminal/serve/server.py` - header/body tag extraction in `_openai`, `ckey=` in `sampling_keys`,
  `StrataEngine.conversation_release`, `Service.conversation_release`, the two routes (`do_DELETE`),
  `ConvCacheLog.RELEASED`.
- `terminal/serve/test_conversation_release.py` - new: 13 tests (tag validation, `ckey=` emission, header/body
  wiring on `/v1/chat/completions`, both release routes incl. idempotency, 400s, metrics-log parsing).

## Verification

- `g++ -std=c++20 -Iengine/include engine/src/core/conversation_cache_test.cpp` builds and passes.
- `python -m unittest serve.test_conversation_release` (13 tests) and the existing
  `serve.test_server` (460), `serve.test_slots`, `serve.test_conv_cache_ink_log`,
  `serve.test_request_accounting` pass; the full `pytest terminal/serve` sweep was run as well.
- `generate.cpp` itself was not compiled here (it needs the CUDA toolchain): the change set is the serve-loop
  statements above plus the header API, which the standalone test exercises. The engine build steps
  (`tools/check`'s cuda-compile / cmake-cpu) are the remaining gate.

## Manual test

```sh
# tag a chat request, then free it
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
     -H 'X-Strata-Conversation-Key: subagent-1' \
     -d '{"model":"m","messages":[{"role":"user","content":"hi"}]}'
curl -s -X POST http://127.0.0.1:8080/v1/conversation/release -d '{"key":"subagent-1"}'
# -> {"released": true, "bytes": <n>}   (or {"released": false, "bytes": 0} when nothing was parked under it)
curl -s -X DELETE http://127.0.0.1:8080/v1/conversation/subagent-1
curl -s -X POST http://127.0.0.1:8080/v1/conversation/release -d '{"key":"subagent-1"}'   # repeat: idempotent
# -> {"released": false, "bytes": 0} the second time, never an error
curl -s http://127.0.0.1:8080/metrics | grep conversation_cache   # parked/bytes dropped
```
