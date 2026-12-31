#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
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
    // MTP drafter state (sp-draft): its K/V cells are positional like the trunk KV (cell j = token j+1 paired with the hidden of j), so a
    // checkpoint only needs the hidden of its last token. mtp_ok == the MTP cells cover exactly [0, toks.size()-1) when it was saved.
    bool mtp_ok = false;
    std::vector<uint16_t> hprev;
};

struct NcxParkedConv {
    std::vector<int> toks;
    std::vector<NcxImgSig> imgs;
    std::vector<NcxCkpt> ckpts;
    std::vector<uint8_t> dsa_kv;  // per DSA layer: kc [saved_len, kv_rb], vc [saved_len, kv_rb], ikc [saved_len, IDX_HD * 2]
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

struct NcxConvSpillConfig {
    std::string dir;
    int64_t mib = -1;
    bool persist = false;
    int64_t idle_s = 20;
};

inline size_t ncx_lcp(const std::vector<int>& a, const std::vector<int>& b, size_t lim) {
    size_t n = std::min(std::min(a.size(), b.size()), lim), i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return i;
}

inline bool ncx_imgs_prefix_match(const std::vector<NcxImgSig>& c_imgs, const std::vector<uint64_t>& req_h, const std::vector<uint64_t>& req_b) {
    if (c_imgs.size() > req_h.size()) return false;
    for (size_t i = 0; i < c_imgs.size(); ++i) {
        if (c_imgs[i].hash != req_h[i] || c_imgs[i].bytes != req_b[i]) return false;
    }
    return true;
}

inline bool ncx_imgs_match_live(const std::vector<NcxImgSig>& c_imgs, const std::vector<NcxImgSig>& live_imgs) {
    if (c_imgs.size() > live_imgs.size()) return false;
    for (size_t i = 0; i < c_imgs.size(); ++i) {
        if (c_imgs[i].hash != live_imgs[i].hash || c_imgs[i].bytes != live_imgs[i].bytes || c_imgs[i].n_tokens != live_imgs[i].n_tokens) return false;
    }
    return true;
}

/// A non-cryptographic 64-bit word-mix hash, matching ink2's conversation hash.
inline uint64_t ncx_spill_hash64(const void* data, size_t n, uint64_t seed = 0x9E3779B97F4A7C15ull) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t h = seed ^ (n * 0xC2B2AE3D27D4EB4Full);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t w;
        std::memcpy(&w, p + i, 8);
        h ^= w * 0x9E3779B185EBCA87ull;
        h = (h << 31) | (h >> 33);
        h *= 0xC2B2AE3D27D4EB4Full;
    }
    uint64_t t = 0;
    for (size_t k = 0; i + k < n; ++k) t |= static_cast<uint64_t>(p[i + k]) << (8 * k);
    h ^= t * 0x165667B19E3779F9ull;
    h ^= h >> 29;
    h *= 0xBF58476D1CE4E5B9ull;
    h ^= h >> 32;
    return h;
}

/// A deterministic key for the token/image part of a conversation.
inline uint64_t ncx_spill_conv_key(const std::vector<int>& toks, const std::vector<NcxImgSig>& imgs) {
    uint64_t key = ncx_spill_hash64(toks.data(), toks.size() * sizeof(int));
    const uint64_t count = static_cast<uint64_t>(imgs.size());
    key = ncx_spill_hash64(&count, sizeof count, key);
    for (const auto& im : imgs) {
        const uint64_t v[3] = {im.hash, im.bytes, static_cast<uint64_t>(static_cast<int64_t>(im.n_tokens))};
        key = ncx_spill_hash64(v, sizeof v, key);
    }
    return key;
}

struct NcxSpillIdentity {
    uint64_t model_fp = 0;
    uint64_t config_fp = 0;
};

inline constexpr uint64_t kNcxSpillMinCap = uint64_t(64) << 20;

struct NcxSpillCost {
    static constexpr int64_t kMinTokens = 512;
    static constexpr double kAlpha = 0.3, kMargin = 1.25;
    double reread_tokens_per_ms = 2.0;
    double write_bytes_per_ms = 1.0e6, read_bytes_per_ms = 1.0e6;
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
    double reread_ms(int64_t tokens) const { return tokens > 0 ? static_cast<double>(tokens) / reread_tokens_per_ms : 0.0; }
    double round_trip_ms(uint64_t bytes) const {
        return static_cast<double>(bytes) / write_bytes_per_ms + static_cast<double>(bytes) / read_bytes_per_ms;
    }
    bool worth(int64_t tokens, uint64_t bytes) const { return reread_ms(tokens) > kMargin * round_trip_ms(bytes); }
};
