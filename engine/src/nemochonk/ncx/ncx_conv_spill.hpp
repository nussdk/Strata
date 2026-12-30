// ncx_conv_spill.hpp - Lightweight CUDA-safe interface for NemoChonk (ncx) SSD conversation-cache offloading & persistence.
// Kept free of <filesystem>, <windows.h>, POSIX headers, and heavy templates so nvcc (C++17) and MSVC (C++20) both compile cleanly.
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

struct NcxImgSig {
    uint64_t hash = 0;
    uint64_t bytes = 0;
    int n_tokens = 0;
};

struct NcxCkpt {
    std::vector<int> toks;      // tokens covered by the state (size == pos)
    std::vector<uint8_t> blob;  // per GDP layer: q_conv, k_conv, v_conv, ssm
    std::vector<NcxImgSig> imgs;  // complete images whose [IMG] placeholders lie inside toks
    uint64_t used = 0;
    // MTP drafter state (sp-draft): hidden of last token when MTP cells cover [0, toks.size()-1).
    bool mtp_ok = false;
    std::vector<uint16_t> hprev;
};

struct NcxParkedConv {
    std::vector<int> toks;
    std::vector<NcxImgSig> imgs;
    std::vector<NcxCkpt> ckpts;
    std::vector<uint8_t> dsa_kv;    // per DSA layer: kc [saved_len, kv_rb], vc [saved_len, kv_rb], ikc [saved_len, IDX_HD * 2]
    std::vector<uint8_t> mtp_ring;  // Fast Partial-MTP bounded INT8 KV ring (kc_i8, vc_i8, ks_f32, vs_f32)
    int saved_len = 0;
    int prompt_len = 0;  // token length of the turn's prompt so thinking-turn follow-ups supersede prior snapshots (#10551)
    int mtp_mpos = 0, mtp_mpos_lo = 0, mtp_ring_max = 0, mtp_w = 0;
    uint64_t used = 0;

    size_t total_bytes() const {
        size_t bytes = dsa_kv.size() + mtp_ring.size() + toks.size() * sizeof(int);
        for (const auto& c : ckpts) bytes += c.blob.size() + c.hprev.size() * 2 + c.toks.size() * sizeof(int);
        return bytes;
    }
};

namespace ncx_spill {

inline constexpr uint32_t kFormatVersion = 1;
inline constexpr uint64_t kMinCapBytes = uint64_t(64) << 20;      // 64 MiB minimum tier size
inline constexpr uint64_t kDefaultFloorBytes = uint64_t(2) << 30; // 2 GiB free-space floor
inline constexpr uint64_t kMaxAutoCapBytes = uint64_t(32) << 30;  // 32 GiB auto ceiling

struct Identity {
    uint64_t model = 0;
    uint64_t config = 0;
};

struct ConfigParams {
    uint32_t format_version = kFormatVersion;
    int kv_type = 0;
    int att_hd = 0;
    int idx_hd = 0;
    int gdp_heads = 0;
    int gdp_v = 0;
    int gdp_qk = 0;
    int dq = 0;
    int dk = 0;
    int dv = 0;
    int hidden = 0;
    int n_dsa_layers = 0;
    int n_gdp_layers = 0;
    bool mtp_loaded = false;
    int mtp_window = 0;
};

struct Budget {
    uint64_t cap = 0;
    uint64_t used = 0;
    uint64_t reserved = 0;
};

struct CkptStub {
    size_t n_toks = 0;
    std::vector<NcxImgSig> imgs;
    bool mtp_ok = false;
    std::vector<int> own_toks;  // empty when prefix of entry's toks
};

struct Match {
    uint64_t serial = 0;
    size_t prefix_tokens = 0;
    size_t ckpt_index = 0;
    bool mtp_ok = false;
    size_t img_count = 0;
};

// Free-space sizing helpers (exact parity with strata::core::conversation_spill.hpp).
uint64_t default_budget(uint64_t free_bytes, uint64_t floor_bytes = kDefaultFloorBytes);
uint64_t start_cap(uint64_t free_bytes, int64_t flag_mib, uint64_t floor_bytes = kDefaultFloorBytes);
bool free_disk_bytes(const std::string& dir, uint64_t& avail_out, std::string& err);

// Fast content fingerprint of model pack file (size + up to 64 KiB at start, middle, end + is_gguf).
bool fingerprint_file(const std::string& path, bool is_gguf, uint64_t& fp_out, std::string& err);

// Config fingerprint covering format version, kv_type, dimensions, layer counts, and MTP loaded/window.
uint64_t fingerprint_config(const ConfigParams& cfg);

// Incremental 64-bit word-mix integrity hash (non-cryptographic, detects accidental corruption).
struct Hash64 {
    uint64_t h = 0x9E3779B97F4A7C15ull;
    uint64_t total = 0;
    uint8_t tail[8] = {};
    size_t tail_len = 0;

    void reset(uint64_t seed = 0x9E3779B97F4A7C15ull);
    void update(const void* data, size_t n);
    uint64_t finish() const;
};

// Deterministic key for deduplicating live/parked/SSD snapshots (ids, imgs, prompt_len ignored for exact live match).
uint64_t snapshot_key(const std::vector<int>& toks, const std::vector<NcxImgSig>& imgs);

// Lower the calling thread's scheduling priority (best effort: Windows BELOW_NORMAL, Linux nice +10 + lowest best-effort ioprio).
void lower_thread_priority();

// Cost-benefit tracker (exact parity with strata::core::SpillCost).
struct SpillCost {
    static constexpr int64_t kMinTokens = 512;
    static constexpr double kAlpha = 0.3;
    static constexpr double kMargin = 1.25;

    double reread_tokens_per_ms = 2.0;
    double write_bytes_per_ms = 1.0e6;
    double read_bytes_per_ms = 1.0e6;

    static void blend(double& avg, double sample) {
        if (sample > 0.0 && sample < 1e300) avg = avg * (1.0 - kAlpha) + sample * kAlpha;
    }
    void saw_prompt(int64_t tokens, double ms) {
        if (tokens >= kMinTokens && ms > 0.0) blend(reread_tokens_per_ms, static_cast<double>(tokens) / ms);
    }
    void saw_write(uint64_t bytes, double ms) {
        if (bytes > 0 && ms > 0.0) blend(write_bytes_per_ms, static_cast<double>(bytes) / ms);
    }
    void saw_read(uint64_t bytes, double ms) {
        if (bytes > 0 && ms > 0.0) blend(read_bytes_per_ms, static_cast<double>(bytes) / ms);
    }
    double reread_ms(int64_t tokens) const {
        return tokens > 0 ? static_cast<double>(tokens) / reread_tokens_per_ms : 0.0;
    }
    double round_trip_ms(uint64_t bytes) const {
        return static_cast<double>(bytes) / write_bytes_per_ms + static_cast<double>(bytes) / read_bytes_per_ms;
    }
    bool worth(int64_t tokens, uint64_t bytes) const {
        return reread_ms(tokens) > kMargin * round_trip_ms(bytes);
    }
};

// Thread-safe SSD conversation spill manager (pimpl keeps <filesystem> and OS headers out of .cu translation units).
class ConvSpill {
public:
    ConvSpill();
    ~ConvSpill();
    ConvSpill(const ConvSpill&) = delete;
    ConvSpill& operator=(const ConvSpill&) = delete;

    // Open spill tier under `root`.
    // When `persist_id` != nullptr: tries `<root>/ncx-fp-<16hex_model_fp>` with exclusive `.lock`.
    // If locked by another live process, falls back to per-process `<root>/ncx-<pid>-<16hex_nonce>` (`persistent() == false`).
    // In persistent mode, retained valid disk bytes are credited toward cap: `start_cap(avail_bytes + retained, flag_mib, floor_bytes)`.
    // Returns cap bytes (> 0 on success, 0 if disabled/disk full).
    uint64_t open(const std::string& root, uint64_t avail_bytes, int64_t flag_mib, uint64_t floor_bytes,
                  const Identity* persist_id, std::string& why, size_t* cleaned_out = nullptr, size_t* adopted_out = nullptr);

    // Direct open with an explicit cap (convenient for tests). When `persist_id` != nullptr, adopts existing valid entries.
    bool open_with_cap(const std::string& root, uint64_t cap_bytes, const Identity* persist_id,
                       std::string& error, size_t* cleaned_out = nullptr, size_t* adopted_out = nullptr);

    void close();

    bool enabled() const;
    bool persistent() const;
    std::string dir() const;
    size_t size() const;
    uint64_t bytes() const;
    uint64_t cap() const;
    Budget budget() const;
    bool has_serial(uint64_t serial) const;

    // Streaming write of `conv` to `<ns>/conv-<serial>.ncxconv` (+ `.ncxmeta` when persistent).
    // Performs atomic temp-file write + replace, incremental 64-bit hash, superseded cleanup, and LRU cap eviction.
    bool put(const NcxParkedConv& conv, const Identity& id, std::string& error,
             uint64_t* serial_out = nullptr, uint64_t* written_bytes_out = nullptr);

    // Find longest checkpoint prefix matching `prompt` (strictly shorter than `prompt.size()`) with matching images.
    Match best(const std::vector<int>& prompt, const std::vector<uint64_t>& req_img_h,
               const std::vector<uint64_t>& req_img_b) const;

    // Streaming load of entry `serial` with full identity & incremental 64-bit hash verification.
    // On persistent tier: updates recency & mtime on hit; deletes corrupt files on failure (except when `*ram_short` is true).
    // On non-persistent tier: removes entry & file either way.
    bool load_serial(uint64_t serial, const Identity& id, NcxParkedConv& out, std::string& error,
                     bool* ram_short = nullptr, uint64_t* read_bytes_out = nullptr);

    bool drop_serial(uint64_t serial);

    // Remove entries superseded by `(toks, imgs)` (strict full-token prefix OR thinking-stripped `prompt_len` prefix,
    // with matching images). Returns number of entries removed.
    size_t drop_superseded(const std::vector<int>& toks, const std::vector<NcxImgSig>& imgs);

    // Read-only probe of valid retained disk bytes (`.ncxconv` + `.ncxmeta`) for `persist_id` under `root`.
    static uint64_t retained_bytes(const std::string& root, const Identity& persist_id);

    // Remove unheld dead `ncx-*` folders (and unheld other-model `ncx-fp-*` folders when `persist == true`).
    // Never touches foreign folders (e.g. `fp-*`) or arbitrary files.
    static size_t clean_dead(const std::string& root, bool persist = false, uint64_t keep_model_fp = 0);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Background writer thread running at lowered priority for RAM-evicted NcxParkedConv snapshots.
// Bounded in-flight depth: at most 1 write in flight + 1 queued (push() blocks past that).
// Written snapshots are returned via take_done() so the caller frees/reuses them on its own thread.
class BackgroundWriter {
public:
    struct Done {
        std::unique_ptr<NcxParkedConv> item;
        uint64_t serial = 0;  // 0 on write failure
        uint64_t key = 0;
    };

    explicit BackgroundWriter(std::function<uint64_t(const NcxParkedConv&, uint64_t key)> write_fn,
                              std::function<void()> on_start = {});
    ~BackgroundWriter();
    BackgroundWriter(const BackgroundWriter&) = delete;
    BackgroundWriter& operator=(const BackgroundWriter&) = delete;

    void push(std::unique_ptr<NcxParkedConv> item, uint64_t key = 0);
    void wait_idle();
    bool wait_idle_until(std::chrono::steady_clock::time_point deadline);
    bool idle() const;
    std::vector<Done> take_done();
    void for_each_held(const std::function<void(const NcxParkedConv&, uint64_t key)>& fn) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace ncx_spill
