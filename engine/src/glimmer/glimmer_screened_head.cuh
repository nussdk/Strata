#pragma once
// engine/src/glimmer/glimmer_screened_head.cuh
// 1-bit GPU-screened LM head for strata-glimmer.
// Keeps full FP16 LM-head weights in zero-copy mapped host memory, screens all
// vocabulary rows in VRAM with a 1-bit sign matrix + FP32 mean-abs row scales
// (bank-conflict-free tiled LUT for q=1, warp-reused LUT for q>1), selects
// exact top-K candidates via 3-pass radix + ascending-ID tie-breaking, deduplicates
// multi-query unions with a deadlock-free 2-phase GPU hash table, and projects
// only the shortlisted FP16 rows over PCIe (cached in shared memory when it fits).
//
// Reference LUT / tiled sign-screen math:
//   exl3_8gb_turbo/{screen.cu,tiled16.cu} (Apache-2.0)

#include "glimmer_gguf.hpp"
#include "glimmer_host_dequant.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace strata::glimmer::schead {

constexpr int kMaxQ = 16;
constexpr int kMinK = 1;
constexpr int kDefaultK = 256;
constexpr int kMaxK = 1024;
constexpr int kHashCap = 32768;
constexpr float kExcludedLogit = -65504.0f;

static_assert((kHashCap & (kHashCap - 1)) == 0, "kHashCap must be a power of two");
static_assert(kMaxQ * kMaxK * 2 <= kHashCap, "kHashCap must keep hash load factor <= 0.5");

struct Cand {
    float score;
    int32_t id;
};
static_assert(sizeof(Cand) == 8, "Cand must be 8 bytes");

// Exact 25 qtypes supported by strata::glimmer::dequant_row in glimmer_host_dequant.hpp.
inline bool supports_qtype(int qtype) noexcept {
    switch (qtype) {
    case 0:  // F32
    case 1:  // F16
    case 2:  // Q4_0
    case 3:  // Q4_1
    case 6:  // Q5_0
    case 7:  // Q5_1
    case 8:  // Q8_0
    case 10: // Q2_K
    case 11: // Q3_K
    case 12: // Q4_K
    case 13: // Q5_K
    case 14: // Q6_K
    case 16: // IQ2_XXS
    case 17: // IQ2_XS
    case 18: // IQ3_XXS
    case 19: // IQ1_S
    case 20: // IQ4_NL
    case 21: // IQ3_S
    case 22: // IQ2_S
    case 23: // IQ4_XS
    case 29: // IQ1_M
    case 30: // BF16
    case 39: // MXFP4
    case 40: // NVFP4
    case 42: // Q2_0
        return true;
    default:
        return false;
    }
}

// Host IEEE-754 FP32 -> FP16 round-to-nearest-even.
inline uint16_t f32_to_fp16_rne(float x) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t exp_raw = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x007FFFFFu;

    if (exp_raw == 0xFFu) {
        if (mant != 0u) {
            return static_cast<uint16_t>(sign | 0x7E00u); // quiet NaN
        }
        return static_cast<uint16_t>(sign | 0x7C00u); // Inf
    }

    const int exp = static_cast<int>(exp_raw) - 127 + 15;
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u); // overflow to Inf
    }
    if (exp <= 0) {
        if (exp < -10) {
            return static_cast<uint16_t>(sign); // underflow to signed zero
        }
        // Subnormal: restore implicit 1 and round to nearest even.
        const uint32_t sig = mant | 0x00800000u;
        const int shift = 14 - exp; // in [14, 24]
        const uint32_t half_lsb = 1u << (shift - 1);
        const uint32_t rem_mask = (1u << shift) - 1u;
        uint32_t h_mant = sig >> shift;
        const uint32_t rem = sig & rem_mask;
        if (rem > half_lsb || (rem == half_lsb && (h_mant & 1u) != 0u)) {
            ++h_mant;
        }
        return static_cast<uint16_t>(sign | h_mant);
    }

    // Normal FP16 value: round 13 discarded mantissa bits to nearest even.
    uint32_t h = sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u) != 0u)) {
        ++h; // carry into exponent cleanly yields next normal or Inf
    }
    return static_cast<uint16_t>(h);
}

namespace detail {

inline void* alloc_aligned_4k(size_t bytes) noexcept {
    if (bytes == 0) return nullptr;
#ifdef _WIN32
    return _aligned_malloc(bytes, 4096);
#else
    void* p = nullptr;
    if (posix_memalign(&p, 4096, bytes) != 0) return nullptr;
    return p;
#endif
}

inline void free_aligned_4k(void* p) noexcept {
    if (!p) return;
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}

inline size_t align_up_256(size_t n) noexcept {
    return (n + 255u) & ~static_cast<size_t>(255u);
}

inline bool set_err(std::string* err_out, const std::string& msg) {
    if (err_out) *err_out = msg;
    return false;
}

inline bool set_cuda_err(std::string* err_out, const char* what, cudaError_t st) {
    if (err_out) {
        *err_out = std::string(what) + ": " + cudaGetErrorString(st);
    }
    return false;
}

__device__ __forceinline__ float fp16_u16_to_f32(uint16_t bits) {
    float x;
    asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(bits));
    return x;
}

__device__ __forceinline__ float warp_reduce_sum(float x) {
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
        x += __shfl_down_sync(0xFFFFFFFFu, x, s);
    }
    return x;
}

// Monotonic float -> uint32 mapping; NaN maps to 0u (strictly below -Inf),
// and -0.0f / +0.0f both map to 0x80000000u so they tie cleanly.
__device__ __forceinline__ uint32_t float_to_u32_ordered(float x) {
    if (isnan(x)) return 0u;
    uint32_t u = __float_as_uint(x);
    if (u == 0x80000000u) u = 0u;
    const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

__device__ __forceinline__ float apply_logit_post(float v, float logit_scale, float logit_softcap) {
    if (logit_scale != 1.0f) v *= logit_scale;
    if (logit_softcap > 0.0f) v = logit_softcap * tanhf(v / logit_softcap);
    return v;
}

__device__ __forceinline__ uint32_t hash_id(int32_t id) {
    return (static_cast<uint32_t>(id) * 2654435761u) & static_cast<uint32_t>(kHashCap - 1);
}

} // namespace detail

// 1. Build 4-bit sign-sum lookup table for q queries: [q, K_dim * 4].
__global__ void k_lut(const float* __restrict__ x_f32,
                      float* __restrict__ table,
                      int q, int K_dim) {
    const int r = static_cast<int>(blockIdx.y);
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int lut_len = K_dim * 4;
    if (r >= q || i >= lut_len) return;

    const int g = i >> 4;
    const int m = i & 15;
    const size_t base = static_cast<size_t>(r) * static_cast<size_t>(K_dim) +
                        static_cast<size_t>(g) * 4u;
    float sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float a = x_f32[base + j];
        sum += (m & (1 << j)) ? a : -a;
    }
    table[static_cast<size_t>(r) * static_cast<size_t>(lut_len) + static_cast<size_t>(i)] = sum;
}

// 2. Generalized bank-conflict-free tiled 1-bit scorer for q == 1.
//    Supports n_words = K_dim >> 5, n_stripes = n_words >> 5 <= 6, tail_words = n_words & 31.
__global__ void k_tiled_score_q1(const uint32_t* __restrict__ bits,
                                 const float* __restrict__ scales,
                                 const float* __restrict__ table,
                                 float* __restrict__ out,
                                 int K_dim, int V) {
    __shared__ float tile[8 * 1536]; // 48 KiB
    const int n_words = K_dim >> 5;
    const int n_stripes = n_words >> 5;
    const int tail_words = n_words & 31;
    const int n_fill = n_stripes * 256 * 8;

    for (int i = static_cast<int>(threadIdx.x); i < n_fill; i += static_cast<int>(blockDim.x)) {
        const int group = i >> 3;
        const int idx = i & 7;
        const int column = group & 7;
        const int stripe = group >> 8;
        const int slot = (group >> 3) & 31;
        tile[idx * 1536 + stripe * 256 + column * 32 + slot] = table[16 * group + idx];
    }
    __syncthreads();

    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int warps = static_cast<int>(blockDim.x >> 5);
    for (int row = static_cast<int>(blockIdx.x) * warps + static_cast<int>(threadIdx.x >> 5);
         row < V;
         row += static_cast<int>(gridDim.x) * warps) {
        const uint32_t* src = bits + static_cast<size_t>(row) * static_cast<size_t>(n_words);
        float acc = 0.0f;
        for (int stripe = 0; stripe < n_stripes; ++stripe) {
            const uint32_t word = src[lane + stripe * 32];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t nib = (word >> (4 * j)) & 15u;
                const uint32_t mask = 0u - (nib >> 3);
                const uint32_t idx = (nib ^ mask) & 7u;
                const float val = tile[idx * 1536 + stripe * 256 + j * 32 + lane];
                acc += __uint_as_float(__float_as_uint(val) ^ (mask << 31));
            }
        }
        if (lane < tail_words) {
            const int k = n_stripes * 32 + lane;
            const uint32_t word = src[k];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc += table[(k * 8 + j) * 16 + ((word >> (4 * j)) & 15u)];
            }
        }
        acc = detail::warp_reduce_sum(acc);
        if (lane == 0) out[row] = acc * scales[row];
    }
}

// 3. Multi-query 1-bit scorer: each warp reuses one packed row for up to 4 queries.
__global__ void k_score_q(const uint32_t* __restrict__ bits,
                          const float* __restrict__ scales,
                          const float* __restrict__ table,
                          float* __restrict__ out,
                          int q, int K_dim, int V) {
    const int row = static_cast<int>((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    if (row >= V) return;

    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int base = static_cast<int>(blockIdx.y) * 4;
    const int n_words = K_dim >> 5;
    const size_t lut_len = static_cast<size_t>(K_dim) * 4u;
    const uint32_t* src = bits + static_cast<size_t>(row) * static_cast<size_t>(n_words);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int j = lane; j < n_words; j += 32) {
        const uint32_t word = src[j];
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const size_t k = static_cast<size_t>((8 * j + p) * 16 + ((word >> (4 * p)) & 15u));
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (base + r < q) {
                    acc[r] += table[static_cast<size_t>(base + r) * lut_len + k];
                }
            }
        }
    }
    const float sc = scales[row];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (base + r < q) {
            const float sum = detail::warp_reduce_sum(acc[r]);
            if (lane == 0) {
                out[static_cast<size_t>(base + r) * static_cast<size_t>(V) +
                    static_cast<size_t>(row)] = sum * sc;
            }
        }
    }
}

// 4. Exact top-K selection per query via 3-pass radix (11+11+10 bits over monotonic
//    float_to_u32_ordered, NaN -> 0u) + pass 4 ascending-ID tie-breaking via
//    warp ballot + shared memory prefix sum.
//    Launch: grid = (q), block = (256).
__global__ void k_topk_radix_select(const float* __restrict__ scores,
                                    int32_t* __restrict__ out_ids,
                                    int q, int V, int K) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= q) return;

    const int t = static_cast<int>(threadIdx.x);
    const int lane = t & 31;
    const int warp = t >> 5;
    const int n_warps = static_cast<int>(blockDim.x >> 5);

    const float* row_scores = scores + static_cast<size_t>(r) * static_cast<size_t>(V);
    int32_t* row_out = out_ids + static_cast<size_t>(r) * static_cast<size_t>(K);

    if (K >= V) {
        for (int i = t; i < V; i += static_cast<int>(blockDim.x)) {
            row_out[i] = i;
        }
        return;
    }

    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_gt_count;
    __shared__ uint32_t s_warp_gt[8];
    __shared__ uint32_t s_warp_eq[8];
    __shared__ uint32_t s_warp_gt_off[8];
    __shared__ uint32_t s_warp_eq_off[8];
    __shared__ uint32_t s_gt_written;
    __shared__ uint32_t s_eq_written;

    if (t == 0) {
        s_prefix = 0u;
        s_rem = static_cast<uint32_t>(K);
    }
    __syncthreads();

    constexpr int kShifts[3] = {21, 10, 0};
    constexpr uint32_t kMasks[3] = {0x7FFu, 0x7FFu, 0x3FFu};
    constexpr int kBins[3] = {2048, 2048, 1024};

    uint32_t match_mask = 0u;
    for (int pass = 0; pass < 3; ++pass) {
        const int n_bins = kBins[pass];
        const int shift = kShifts[pass];
        const uint32_t bin_mask = kMasks[pass];
        const uint32_t prefix = s_prefix;

        for (int b = t; b < n_bins; b += static_cast<int>(blockDim.x)) {
            s_hist[b] = 0u;
        }
        __syncthreads();

        for (int i = t; i < V; i += static_cast<int>(blockDim.x)) {
            const uint32_t key = detail::float_to_u32_ordered(row_scores[i]);
            if ((key & match_mask) == prefix) {
                const uint32_t bucket = (key >> shift) & bin_mask;
                atomicAdd(&s_hist[bucket], 1u);
            }
        }
        __syncthreads();

        if (t == 0) {
            uint32_t rem = s_rem;
            uint32_t chosen = 0u;
            for (int b = n_bins - 1; b >= 0; --b) {
                const uint32_t c = s_hist[b];
                if (rem <= c) {
                    chosen = static_cast<uint32_t>(b);
                    break;
                }
                rem -= c;
            }
            s_prefix = prefix | (chosen << shift);
            s_rem = rem;
        }
        __syncthreads();
        match_mask |= (bin_mask << shift);
    }

    const uint32_t threshold = s_prefix;
    const uint32_t need_eq = s_rem;
    if (t == 0) {
        s_gt_count = static_cast<uint32_t>(K) - need_eq;
        s_gt_written = 0u;
        s_eq_written = 0u;
    }
    __syncthreads();
    const uint32_t gt_total = s_gt_count;

    // Pass 4: deterministic ascending-ID output of all key > threshold,
    // plus the first need_eq entries with key == threshold.
    const uint32_t lane_lt_mask = (1u << lane) - 1u;
    for (int base = 0; base < V; base += static_cast<int>(blockDim.x)) {
        const int idx = base + t;
        bool is_gt = false;
        bool is_eq = false;
        if (idx < V) {
            const uint32_t key = detail::float_to_u32_ordered(row_scores[idx]);
            is_gt = (key > threshold);
            is_eq = (key == threshold);
        }

        const uint32_t gt_ballot = __ballot_sync(0xFFFFFFFFu, is_gt);
        const uint32_t eq_ballot = __ballot_sync(0xFFFFFFFFu, is_eq);
        if (lane == 0) {
            s_warp_gt[warp] = static_cast<uint32_t>(__popc(gt_ballot));
            s_warp_eq[warp] = static_cast<uint32_t>(__popc(eq_ballot));
        }
        __syncthreads();

        if (t == 0) {
            uint32_t g_acc = 0u;
            uint32_t e_acc = 0u;
            for (int w = 0; w < n_warps; ++w) {
                s_warp_gt_off[w] = g_acc;
                s_warp_eq_off[w] = e_acc;
                g_acc += s_warp_gt[w];
                e_acc += s_warp_eq[w];
            }
            s_warp_gt[0] = g_acc;
            s_warp_eq[0] = e_acc;
        }
        __syncthreads();

        if (is_gt) {
            const uint32_t pos = s_gt_written + s_warp_gt_off[warp] +
                                 static_cast<uint32_t>(__popc(gt_ballot & lane_lt_mask));
            if (pos < gt_total) {
                row_out[pos] = idx;
            }
        }
        if (is_eq) {
            const uint32_t eq_rank = s_eq_written + s_warp_eq_off[warp] +
                                     static_cast<uint32_t>(__popc(eq_ballot & lane_lt_mask));
            if (eq_rank < need_eq) {
                row_out[gt_total + eq_rank] = idx;
            }
        }

        __syncthreads();
        if (t == 0) {
            s_gt_written += s_warp_gt[0];
            s_eq_written += s_warp_eq[0];
        }
        __syncthreads();

        if (s_gt_written >= gt_total && s_eq_written >= need_eq) {
            break;
        }
    }
}

// 5. 2-phase deadlock-free GPU hash union dedup (used when q > 1).
__global__ void k_unique_clear(int32_t* __restrict__ ht_key,
                               int32_t* __restrict__ ht_val,
                               int32_t* __restrict__ num_unique) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < kHashCap) {
        ht_key[i] = -1;
        ht_val[i] = -1;
    }
    if (i == 0 && num_unique) {
        num_unique[0] = 0;
    }
}

__global__ void k_unique_insert(const int32_t* __restrict__ cand_ids,
                                int32_t* __restrict__ ht_key,
                                int32_t* __restrict__ ht_val,
                                int32_t* __restrict__ unique_ids,
                                int32_t* __restrict__ num_unique,
                                int total_cands) {
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= total_cands) return;

    const int32_t id = cand_ids[idx];
    if (id < 0) return;

    uint32_t slot = detail::hash_id(id);
    for (int probe = 0; probe < kHashCap; ++probe) {
        const int32_t prev = atomicCAS(&ht_key[slot], -1, id);
        if (prev == -1) {
            const int32_t u = atomicAdd(num_unique, 1);
            unique_ids[u] = id;
            ht_val[slot] = u;
            return;
        }
        if (prev == id) {
            return;
        }
        slot = (slot + 1u) & static_cast<uint32_t>(kHashCap - 1);
    }
}

__global__ void k_unique_lookup(const int32_t* __restrict__ cand_ids,
                                const int32_t* __restrict__ ht_key,
                                const int32_t* __restrict__ ht_val,
                                int32_t* __restrict__ cand_pos,
                                int total_cands) {
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= total_cands) return;

    const int32_t id = cand_ids[idx];
    if (id < 0) {
        cand_pos[idx] = -1;
        return;
    }

    uint32_t slot = detail::hash_id(id);
    for (int probe = 0; probe < kHashCap; ++probe) {
        const int32_t k = ht_key[slot];
        if (k == id) {
            cand_pos[idx] = ht_val[slot];
            return;
        }
        if (k == -1) {
            break;
        }
        slot = (slot + 1u) & static_cast<uint32_t>(kHashCap - 1);
    }
    cand_pos[idx] = -1;
}

// 6. Exact FP16-row dot product against zero-copy mapped host buffer.
//    One CTA per unique candidate. Uses dynamic smem (K_dim / 2) * sizeof(uint32_t)
//    when use_smem is true, or direct reads from mapped host memory otherwise.
__global__ void k_project_mapped(const uint32_t* __restrict__ d_rows_mapped,
                                 const int32_t* __restrict__ unique_ids,
                                 const int32_t* __restrict__ d_num_unique,
                                 int static_num_unique,
                                 const float* __restrict__ x_f32,
                                 float* __restrict__ proj_scores,
                                 int q, int K_dim, int V, int max_u, bool use_smem) {
    extern __shared__ uint32_t s_row[];
    __shared__ float s_partial[8];

    const int u_idx = static_cast<int>(blockIdx.x);
    const int n_u = d_num_unique ? *d_num_unique : static_num_unique;
    if (u_idx >= n_u || u_idx >= max_u) return;

    const int32_t id = unique_ids[u_idx];
    if (id < 0 || id >= V) return;

    const int t = static_cast<int>(threadIdx.x);
    const int n_pairs = K_dim >> 1;
    const uint32_t* src = d_rows_mapped + static_cast<size_t>(id) * static_cast<size_t>(n_pairs);

    if (use_smem) {
        for (int j = t; j < n_pairs; j += static_cast<int>(blockDim.x)) {
            s_row[j] = src[j];
        }
        __syncthreads();
    }

    const uint32_t* row_ptr = use_smem ? s_row : src;
    for (int r = 0; r < q; ++r) {
        const float* xr = x_f32 + static_cast<size_t>(r) * static_cast<size_t>(K_dim);
        float sum = 0.0f;
        for (int j = t; j < n_pairs; j += static_cast<int>(blockDim.x)) {
            const uint32_t w = row_ptr[j];
            sum += detail::fp16_u16_to_f32(static_cast<uint16_t>(w & 0xFFFFu)) * xr[2 * j];
            sum += detail::fp16_u16_to_f32(static_cast<uint16_t>(w >> 16)) * xr[2 * j + 1];
        }
        sum = detail::warp_reduce_sum(sum);
        if ((t & 31) == 0) s_partial[t >> 5] = sum;
        __syncthreads();
        if (t < 32) {
            const int n_warps = static_cast<int>(blockDim.x >> 5);
            const float dot = detail::warp_reduce_sum(t < n_warps ? s_partial[t] : 0.0f);
            if (t == 0) {
                proj_scores[static_cast<size_t>(r) * static_cast<size_t>(max_u) +
                            static_cast<size_t>(u_idx)] = dot;
            }
        }
        __syncthreads();
    }
}

// 7a. Argmax epilogue: scale + softcap + lowest-ID tie-break.
__global__ void k_compact_argmax(const float* __restrict__ proj_scores,
                                 const int32_t* __restrict__ cand_ids,
                                 const int32_t* __restrict__ cand_pos,
                                 int32_t* __restrict__ out_ids,
                                 int q, int K, int max_u,
                                 float logit_scale, float logit_softcap) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= q) return;

    const int t = static_cast<int>(threadIdx.x);
    const float* p_row = proj_scores + static_cast<size_t>(r) * static_cast<size_t>(max_u);
    const int32_t* c_ids = cand_ids + static_cast<size_t>(r) * static_cast<size_t>(K);
    const int32_t* c_pos = cand_pos ? (cand_pos + static_cast<size_t>(r) * static_cast<size_t>(K)) : nullptr;

    float best_v = -INFINITY;
    int32_t best_id = std::numeric_limits<int32_t>::max();
    bool best_valid = false;

    for (int j = t; j < K; j += static_cast<int>(blockDim.x)) {
        const int32_t id = c_ids[j];
        const int32_t pos = c_pos ? c_pos[j] : j;
        if (id < 0 || pos < 0 || pos >= max_u) continue;
        const float v = detail::apply_logit_post(p_row[pos], logit_scale, logit_softcap);
        if (isnan(v)) continue;
        if (!best_valid || v > best_v || (v == best_v && id < best_id)) {
            best_v = v;
            best_id = id;
            best_valid = true;
        }
    }

    // Warp reduce
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, s);
        const int32_t oid = __shfl_down_sync(0xFFFFFFFFu, best_id, s);
        const int ovalid = __shfl_down_sync(0xFFFFFFFFu, best_valid ? 1 : 0, s);
        if (ovalid && (!best_valid || ov > best_v || (ov == best_v && oid < best_id))) {
            best_v = ov;
            best_id = oid;
            best_valid = true;
        }
    }

    __shared__ float s_v[8];
    __shared__ int32_t s_id[8];
    __shared__ int s_valid[8];
    const int lane = t & 31;
    const int warp = t >> 5;
    if (lane == 0) {
        s_v[warp] = best_v;
        s_id[warp] = best_id;
        s_valid[warp] = best_valid ? 1 : 0;
    }
    __syncthreads();

    if (t < 32) {
        const int n_warps = static_cast<int>(blockDim.x >> 5);
        float bv = (t < n_warps) ? s_v[t] : -INFINITY;
        int32_t bid = (t < n_warps) ? s_id[t] : std::numeric_limits<int32_t>::max();
        int bval = (t < n_warps) ? s_valid[t] : 0;
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, s);
            const int32_t oid = __shfl_down_sync(0xFFFFFFFFu, bid, s);
            const int ovalid = __shfl_down_sync(0xFFFFFFFFu, bval, s);
            if (ovalid && (!bval || ov > bv || (ov == bv && oid < bid))) {
                bv = ov;
                bid = oid;
                bval = 1;
            }
        }
        if (t == 0) {
            out_ids[r] = bval ? bid : (K > 0 ? c_ids[0] : 0);
        }
    }
}

// 7b. Draft top-16 epilogue: descending, lowest-ID tie-break, writes Cand[16] + valid count.
template <typename CntT>
__global__ void k_compact_draft_topk16(const float* __restrict__ proj_scores,
                                       const int32_t* __restrict__ cand_ids,
                                       const int32_t* __restrict__ cand_pos,
                                       Cand* __restrict__ out_cands,
                                       CntT* __restrict__ out_cnt,
                                       int q, int K, int max_u,
                                       float logit_scale, float logit_softcap) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= q) return;

    const int t = static_cast<int>(threadIdx.x);
    const int lane = t & 31;
    const int warp = t >> 5;
    const int n_warps = static_cast<int>(blockDim.x >> 5);

    const float* p_row = proj_scores + static_cast<size_t>(r) * static_cast<size_t>(max_u);
    const int32_t* c_ids = cand_ids + static_cast<size_t>(r) * static_cast<size_t>(K);
    const int32_t* c_pos = cand_pos ? (cand_pos + static_cast<size_t>(r) * static_cast<size_t>(K)) : nullptr;
    Cand* dst = out_cands + static_cast<size_t>(r) * 16u;

    const int top_n = (K < 16) ? K : 16;

    __shared__ float s_v[8];
    __shared__ int32_t s_id[8];
    __shared__ int s_valid[8];
    __shared__ float s_last_v;
    __shared__ int32_t s_last_id;
    __shared__ int s_picked;

    if (t == 0) {
        s_last_v = INFINITY;
        s_last_id = -1;
        s_picked = 0;
    }
    __syncthreads();

    for (int slot = 0; slot < top_n; ++slot) {
        const float last_v = s_last_v;
        const int32_t last_id = s_last_id;

        float best_v = -INFINITY;
        int32_t best_id = std::numeric_limits<int32_t>::max();
        bool best_valid = false;

        for (int j = t; j < K; j += static_cast<int>(blockDim.x)) {
            const int32_t id = c_ids[j];
            const int32_t pos = c_pos ? c_pos[j] : j;
            if (id < 0 || pos < 0 || pos >= max_u) continue;
            const float v = detail::apply_logit_post(p_row[pos], logit_scale, logit_softcap);
            if (isnan(v)) continue;
            if (slot > 0) {
                if (!(v < last_v || (v == last_v && id > last_id))) continue;
            }
            if (!best_valid || v > best_v || (v == best_v && id < best_id)) {
                best_v = v;
                best_id = id;
                best_valid = true;
            }
        }

        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, s);
            const int32_t oid = __shfl_down_sync(0xFFFFFFFFu, best_id, s);
            const int ovalid = __shfl_down_sync(0xFFFFFFFFu, best_valid ? 1 : 0, s);
            if (ovalid && (!best_valid || ov > best_v || (ov == best_v && oid < best_id))) {
                best_v = ov;
                best_id = oid;
                best_valid = true;
            }
        }
        if (lane == 0) {
            s_v[warp] = best_v;
            s_id[warp] = best_id;
            s_valid[warp] = best_valid ? 1 : 0;
        }
        __syncthreads();

        if (t < 32) {
            float bv = (t < n_warps) ? s_v[t] : -INFINITY;
            int32_t bid = (t < n_warps) ? s_id[t] : std::numeric_limits<int32_t>::max();
            int bval = (t < n_warps) ? s_valid[t] : 0;
            #pragma unroll
            for (int s = 16; s > 0; s >>= 1) {
                const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, s);
                const int32_t oid = __shfl_down_sync(0xFFFFFFFFu, bid, s);
                const int ovalid = __shfl_down_sync(0xFFFFFFFFu, bval, s);
                if (ovalid && (!bval || ov > bv || (ov == bv && oid < bid))) {
                    bv = ov;
                    bid = oid;
                    bval = 1;
                }
            }
            if (t == 0) {
                if (bval) {
                    dst[slot] = Cand{bv, bid};
                    s_last_v = bv;
                    s_last_id = bid;
                    s_picked = slot + 1;
                } else {
                    dst[slot] = Cand{kExcludedLogit, -1};
                }
            }
        }
        __syncthreads();
    }

    for (int slot = top_n + t; slot < 16; slot += static_cast<int>(blockDim.x)) {
        dst[slot] = Cand{kExcludedLogit, -1};
    }
    if (t == 0 && out_cnt) {
        out_cnt[r] = static_cast<CntT>(s_picked);
    }
}

// 7c. Masked logits epilogue: fill excluded with -65504.0f, scatter exact shortlisted K.
__global__ void k_fill_excluded(float* __restrict__ logits_out, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
                     static_cast<size_t>(threadIdx.x);
    if (i < n) logits_out[i] = kExcludedLogit;
}

__global__ void k_compact_scatter_logits(const float* __restrict__ proj_scores,
                                         const int32_t* __restrict__ cand_ids,
                                         const int32_t* __restrict__ cand_pos,
                                         float* __restrict__ logits_out,
                                         int q, int K, int V, int max_u,
                                         float logit_scale, float logit_softcap) {
    const int r = static_cast<int>(blockIdx.y);
    const int j = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (r >= q || j >= K) return;

    const int32_t id = cand_ids[static_cast<size_t>(r) * static_cast<size_t>(K) + static_cast<size_t>(j)];
    const int32_t pos = cand_pos
        ? cand_pos[static_cast<size_t>(r) * static_cast<size_t>(K) + static_cast<size_t>(j)]
        : j;
    if (id < 0 || id >= V || pos < 0 || pos >= max_u) return;

    const float v = detail::apply_logit_post(
        proj_scores[static_cast<size_t>(r) * static_cast<size_t>(max_u) + static_cast<size_t>(pos)],
        logit_scale, logit_softcap);
    logits_out[static_cast<size_t>(r) * static_cast<size_t>(V) + static_cast<size_t>(id)] = v;
}

class ScreenedHead {
public:
    ScreenedHead() = default;
    ~ScreenedHead() { reset(); }

    ScreenedHead(const ScreenedHead&) = delete;
    ScreenedHead& operator=(const ScreenedHead&) = delete;

    ScreenedHead(ScreenedHead&& o) noexcept { swap(o); }
    ScreenedHead& operator=(ScreenedHead&& o) noexcept {
        if (this != &o) {
            reset();
            swap(o);
        }
        return *this;
    }

    void swap(ScreenedHead& o) noexcept {
        std::swap(ready_, o.ready_);
        std::swap(n_in_, o.n_in_);
        std::swap(n_out_, o.n_out_);
        std::swap(k_, o.k_);
        std::swap(vram_bytes_, o.vram_bytes_);
        std::swap(host_bytes_, o.host_bytes_);
        std::swap(host_is_pinned_, o.host_is_pinned_);
        std::swap(host_is_registered_, o.host_is_registered_);
        std::swap(use_smem_proj_, o.use_smem_proj_);
        std::swap(h_fp16_, o.h_fp16_);
        std::swap(d_rows_mapped_, o.d_rows_mapped_);
        std::swap(d_bits_, o.d_bits_);
        std::swap(d_scales_, o.d_scales_);
        std::swap(d_lut_, o.d_lut_);
        std::swap(d_cand_ids_, o.d_cand_ids_);
        std::swap(d_cand_pos_, o.d_cand_pos_);
        std::swap(d_unique_ids_, o.d_unique_ids_);
        std::swap(d_proj_scores_, o.d_proj_scores_);
        std::swap(d_ht_key_, o.d_ht_key_);
        std::swap(d_ht_val_, o.d_ht_val_);
        std::swap(d_num_unique_, o.d_num_unique_);
        std::swap(d_scores_internal_, o.d_scores_internal_);
    }

    static size_t estimate_host_bytes(int n_in, int n_out) noexcept {
        if (n_in <= 0 || n_out <= 0) return 0;
        return static_cast<size_t>(n_in) * static_cast<size_t>(n_out) * sizeof(uint16_t);
    }

    static size_t estimate_vram_bytes(int n_in, int n_out, int k,
                                      bool alloc_internal_scores = false) noexcept {
        if (n_in <= 0 || n_out <= 0 || (n_in % 32) != 0) return 0;
        const int k_eff = std::clamp(k, kMinK, std::min(kMaxK, n_out));
        const size_t n_words = static_cast<size_t>(n_in >> 5);
        size_t total = 0;
        total += detail::align_up_256(static_cast<size_t>(n_out) * n_words * sizeof(uint32_t)); // d_bits
        total += detail::align_up_256(static_cast<size_t>(n_out) * sizeof(float));              // d_scales
        total += detail::align_up_256(static_cast<size_t>(kMaxQ) * static_cast<size_t>(n_in) * 4u * sizeof(float)); // d_lut
        total += detail::align_up_256(static_cast<size_t>(kMaxQ) * static_cast<size_t>(k_eff) * sizeof(int32_t));   // d_cand_ids
        total += detail::align_up_256(static_cast<size_t>(kMaxQ) * static_cast<size_t>(k_eff) * sizeof(int32_t));   // d_cand_pos
        total += detail::align_up_256(static_cast<size_t>(kMaxQ) * static_cast<size_t>(k_eff) * sizeof(int32_t));   // d_unique_ids
        total += detail::align_up_256(static_cast<size_t>(kMaxQ) * static_cast<size_t>(kMaxQ) *
                                      static_cast<size_t>(k_eff) * sizeof(float));                                  // d_proj_scores
        total += detail::align_up_256(static_cast<size_t>(kHashCap) * sizeof(int32_t));                             // d_ht_key
        total += detail::align_up_256(static_cast<size_t>(kHashCap) * sizeof(int32_t));                             // d_ht_val
        total += detail::align_up_256(sizeof(int32_t));                                                             // d_num_unique
        if (alloc_internal_scores) {
            total += detail::align_up_256(static_cast<size_t>(kMaxQ) * static_cast<size_t>(n_out) * sizeof(float));
        }
        return total;
    }

    void reset() noexcept {
        if (d_bits_)            cudaFree(d_bits_);
        if (d_scales_)          cudaFree(d_scales_);
        if (d_lut_)             cudaFree(d_lut_);
        if (d_cand_ids_)        cudaFree(d_cand_ids_);
        if (d_cand_pos_)        cudaFree(d_cand_pos_);
        if (d_unique_ids_)      cudaFree(d_unique_ids_);
        if (d_proj_scores_)     cudaFree(d_proj_scores_);
        if (d_ht_key_)          cudaFree(d_ht_key_);
        if (d_ht_val_)          cudaFree(d_ht_val_);
        if (d_num_unique_)      cudaFree(d_num_unique_);
        if (d_scores_internal_) cudaFree(d_scores_internal_);

        if (h_fp16_) {
            if (host_is_pinned_) {
                cudaFreeHost(h_fp16_);
            } else {
                if (host_is_registered_) {
                    cudaHostUnregister(h_fp16_);
                }
                detail::free_aligned_4k(h_fp16_);
            }
        }

        ready_ = false;
        n_in_ = 0;
        n_out_ = 0;
        k_ = 0;
        vram_bytes_ = 0;
        host_bytes_ = 0;
        host_is_pinned_ = false;
        host_is_registered_ = false;
        use_smem_proj_ = false;
        h_fp16_ = nullptr;
        d_rows_mapped_ = nullptr;
        d_bits_ = nullptr;
        d_scales_ = nullptr;
        d_lut_ = nullptr;
        d_cand_ids_ = nullptr;
        d_cand_pos_ = nullptr;
        d_unique_ids_ = nullptr;
        d_proj_scores_ = nullptr;
        d_ht_key_ = nullptr;
        d_ht_val_ = nullptr;
        d_num_unique_ = nullptr;
        d_scores_internal_ = nullptr;
    }

    bool build_from_gguf(const GgufReader& gm, const std::string& tensor_name,
                         int n_in, int n_out, int k, float nvfp4_scale,
                         size_t& host_pin_rem, bool alloc_internal_scores,
                         cudaStream_t stream, std::string* err_out = nullptr) {
        reset();
        if (!validate_geometry(n_in, n_out, k, err_out)) return false;

        size_t shard_idx = 0;
        const GgufTensorInfo* ti = gm.find_tensor(tensor_name, &shard_idx);
        if (!ti) {
            return detail::set_err(err_out, "Missing GGUF tensor: " + tensor_name);
        }
        if (!supports_qtype(ti->qtype)) {
            return detail::set_err(err_out, "Unsupported LM-head qtype " +
                                   std::to_string(ti->qtype) + " for " + tensor_name);
        }
        if (ti->dims.size() < 2 ||
            ti->dims[0] != static_cast<uint64_t>(n_in) ||
            ti->dims[1] != static_cast<uint64_t>(n_out)) {
            return detail::set_err(err_out, "LM-head shape mismatch for " + tensor_name);
        }
        const size_t row_bytes = qtype_row_bytes(ti->qtype, n_in);
        if (row_bytes == 0) {
            return detail::set_err(err_out, "Invalid row bytes for LM-head tensor " + tensor_name);
        }

        const int k_eff = std::min(k, n_out);
        if (!alloc_host_mapped(n_in, n_out, host_pin_rem, err_out)) {
            reset();
            return false;
        }
        if (!alloc_device_buffers(n_in, n_out, k_eff, alloc_internal_scores, err_out)) {
            reset();
            return false;
        }

        const int n_words = n_in >> 5;
        std::vector<uint32_t> h_bits(static_cast<size_t>(n_out) * static_cast<size_t>(n_words));
        std::vector<float> h_scales(static_cast<size_t>(n_out));
        std::vector<float> f32_row(static_cast<size_t>(n_in));

        constexpr int kSliceRows = 1024;
        std::vector<uint8_t> slice_buf(static_cast<size_t>(kSliceRows) * row_bytes);

        try {
            for (int r0 = 0; r0 < n_out; r0 += kSliceRows) {
                const int cnt = std::min(kSliceRows, n_out - r0);
                const uint64_t rel_off = static_cast<uint64_t>(r0) * static_cast<uint64_t>(row_bytes);
                const size_t nbytes = static_cast<size_t>(cnt) * row_bytes;
                gm.read_tensor_slice(shard_idx, *ti, rel_off, slice_buf.data(), nbytes);
                for (int i = 0; i < cnt; ++i) {
                    const uint8_t* row_src = slice_buf.data() + static_cast<size_t>(i) * row_bytes;
                    if (!encode_row(ti->qtype, row_src, n_in, r0 + i, nvfp4_scale,
                                    f32_row.data(), h_bits.data(), h_scales.data())) {
                        reset();
                        return detail::set_err(err_out, "dequant_row failed on row " +
                                               std::to_string(r0 + i) + " of " + tensor_name);
                    }
                }
            }
        } catch (const std::exception& e) {
            reset();
            return detail::set_err(err_out, std::string("Failed reading LM-head slice: ") + e.what());
        }

        if (!finalize_build(n_in, n_out, k_eff, h_bits, h_scales, stream, err_out)) {
            reset();
            return false;
        }
        return true;
    }

    bool build_from_raw_rows(int qtype, const uint8_t* raw_rows,
                             int n_in, int n_out, int k, float nvfp4_scale,
                             bool alloc_internal_scores, cudaStream_t stream,
                             std::string* err_out = nullptr) {
        reset();
        if (!validate_geometry(n_in, n_out, k, err_out)) return false;
        if (!raw_rows) return detail::set_err(err_out, "Null raw_rows pointer");
        if (!supports_qtype(qtype)) {
            return detail::set_err(err_out, "Unsupported LM-head qtype " + std::to_string(qtype));
        }
        const size_t row_bytes = qtype_row_bytes(qtype, n_in);
        if (row_bytes == 0) {
            return detail::set_err(err_out, "Invalid row bytes for qtype " + std::to_string(qtype));
        }

        const int k_eff = std::min(k, n_out);
        size_t host_pin_rem = std::numeric_limits<size_t>::max();
        if (!alloc_host_mapped(n_in, n_out, host_pin_rem, err_out)) {
            reset();
            return false;
        }
        if (!alloc_device_buffers(n_in, n_out, k_eff, alloc_internal_scores, err_out)) {
            reset();
            return false;
        }

        const int n_words = n_in >> 5;
        std::vector<uint32_t> h_bits(static_cast<size_t>(n_out) * static_cast<size_t>(n_words));
        std::vector<float> h_scales(static_cast<size_t>(n_out));
        std::vector<float> f32_row(static_cast<size_t>(n_in));

        for (int r = 0; r < n_out; ++r) {
            const uint8_t* row_src = raw_rows + static_cast<size_t>(r) * row_bytes;
            if (!encode_row(qtype, row_src, n_in, r, nvfp4_scale,
                            f32_row.data(), h_bits.data(), h_scales.data())) {
                reset();
                return detail::set_err(err_out, "dequant_row failed on row " + std::to_string(r));
            }
        }

        if (!finalize_build(n_in, n_out, k_eff, h_bits, h_scales, stream, err_out)) {
            reset();
            return false;
        }
        return true;
    }

    bool ready() const noexcept { return ready_; }
    size_t vram_bytes() const noexcept { return vram_bytes_; }
    size_t host_bytes() const noexcept { return host_bytes_; }
    int k() const noexcept { return k_; }
    int n_in() const noexcept { return n_in_; }
    int n_out() const noexcept { return n_out_; }
    bool host_is_pinned() const noexcept { return host_is_pinned_; }

    bool greedy_argmax(const float* x_f32, int T, float logit_scale, float logit_softcap,
                       int32_t* d_out_ids, float* d_scores_scratch,
                       cudaStream_t stream) const {
        if (!ready_ || !x_f32 || !d_out_ids || T <= 0) return false;
        float* scores = d_scores_scratch ? d_scores_scratch : d_scores_internal_;
        if (!scores) return false;

        for (int t0 = 0; t0 < T; t0 += kMaxQ) {
            const int q = std::min(kMaxQ, T - t0);
            const float* x_chunk = x_f32 + static_cast<size_t>(t0) * static_cast<size_t>(n_in_);
            int max_u = 0;
            const int32_t* cand_pos = nullptr;
            if (!launch_screen_and_project(x_chunk, q, scores, max_u, cand_pos, stream)) {
                return false;
            }
            k_compact_argmax<<<q, 256, 0, stream>>>(
                d_proj_scores_, d_cand_ids_, cand_pos, d_out_ids + t0,
                q, k_, max_u, logit_scale, logit_softcap);
        }
        return true;
    }

    bool masked_logits(const float* x_f32, int T, float logit_scale, float logit_softcap,
                       float* d_logits_out, cudaStream_t stream) const {
        if (!ready_ || !x_f32 || !d_logits_out || T <= 0) return false;

        for (int t0 = 0; t0 < T; t0 += kMaxQ) {
            const int q = std::min(kMaxQ, T - t0);
            const float* x_chunk = x_f32 + static_cast<size_t>(t0) * static_cast<size_t>(n_in_);
            float* out_chunk = d_logits_out + static_cast<size_t>(t0) * static_cast<size_t>(n_out_);
            int max_u = 0;
            const int32_t* cand_pos = nullptr;
            if (!launch_screen_and_project(x_chunk, q, out_chunk, max_u, cand_pos, stream)) {
                return false;
            }
            const size_t total = static_cast<size_t>(q) * static_cast<size_t>(n_out_);
            const unsigned int fill_blocks = static_cast<unsigned int>((total + 255u) / 256u);
            k_fill_excluded<<<fill_blocks, 256, 0, stream>>>(out_chunk, total);
            const dim3 sc_grid(static_cast<unsigned int>((k_ + 255) / 256), static_cast<unsigned int>(q));
            k_compact_scatter_logits<<<sc_grid, 256, 0, stream>>>(
                d_proj_scores_, d_cand_ids_, cand_pos, out_chunk,
                q, k_, n_out_, max_u, logit_scale, logit_softcap);
        }
        return true;
    }

    bool draft_topk16(const float* x_f32, int T, float logit_scale, float logit_softcap,
                      void* d_cands_out, uint8_t* d_cand_cnt_out,
                      float* d_scores_scratch, cudaStream_t stream) const {
        return draft_topk16_impl<uint8_t>(x_f32, T, logit_scale, logit_softcap,
                                          d_cands_out, d_cand_cnt_out, d_scores_scratch, stream);
    }

    bool draft_topk16(const float* x_f32, int T, float logit_scale, float logit_softcap,
                      void* d_cands_out, int* d_cand_cnt_out,
                      float* d_scores_scratch, cudaStream_t stream) const {
        return draft_topk16_impl<int>(x_f32, T, logit_scale, logit_softcap,
                                      d_cands_out, d_cand_cnt_out, d_scores_scratch, stream);
    }

private:
    static bool validate_geometry(int n_in, int n_out, int k, std::string* err_out) {
        if (n_in <= 0 || (n_in % 32) != 0) {
            return detail::set_err(err_out, "n_in must be a positive multiple of 32");
        }
        if (n_out <= 0) {
            return detail::set_err(err_out, "n_out must be positive");
        }
        if (k < kMinK || k > kMaxK) {
            return detail::set_err(err_out, "k must be in [1, 1024]");
        }
        return true;
    }

    bool alloc_host_mapped(int n_in, int n_out, size_t& host_pin_rem, std::string* err_out) {
        const size_t bytes = estimate_host_bytes(n_in, n_out);
        if (bytes == 0) return detail::set_err(err_out, "Invalid host buffer size");

        bool pinned = false;
        void* p = nullptr;
        if (bytes <= host_pin_rem) {
            const cudaError_t st = cudaHostAlloc(&p, bytes, cudaHostAllocMapped | cudaHostAllocPortable);
            if (st == cudaSuccess && p != nullptr) {
                pinned = true;
                host_pin_rem -= bytes;
            } else {
                cudaGetLastError(); // clear sticky error before fallback
                p = nullptr;
            }
        }
        if (!p) {
            p = detail::alloc_aligned_4k(bytes);
            if (!p) return detail::set_err(err_out, "Failed to allocate 4K-aligned host LM-head buffer");
            const cudaError_t st = cudaHostRegister(p, bytes, cudaHostRegisterMapped);
            if (st != cudaSuccess) {
                detail::free_aligned_4k(p);
                return detail::set_cuda_err(err_out, "cudaHostRegister(Mapped) failed", st);
            }
            host_is_registered_ = true;
        }

        void* d_ptr = nullptr;
        const cudaError_t st = cudaHostGetDevicePointer(&d_ptr, p, 0);
        if (st != cudaSuccess || !d_ptr) {
            if (pinned) {
                cudaFreeHost(p);
                host_pin_rem += bytes;
            } else {
                cudaHostUnregister(p);
                detail::free_aligned_4k(p);
                host_is_registered_ = false;
            }
            return detail::set_cuda_err(err_out, "cudaHostGetDevicePointer failed", st);
        }

        h_fp16_ = static_cast<uint16_t*>(p);
        d_rows_mapped_ = static_cast<uint32_t*>(d_ptr);
        host_bytes_ = bytes;
        host_is_pinned_ = pinned;
        return true;
    }

    bool alloc_device_buffers(int n_in, int n_out, int k_eff,
                              bool alloc_internal_scores, std::string* err_out) {
        const size_t n_words = static_cast<size_t>(n_in >> 5);
        size_t allocated = 0;

        auto alloc = [&](auto** ptr, size_t bytes, const char* name) -> bool {
            const cudaError_t st = cudaMalloc(reinterpret_cast<void**>(ptr), bytes);
            if (st != cudaSuccess) {
                return detail::set_cuda_err(err_out, name, st);
            }
            allocated += detail::align_up_256(bytes);
            return true;
        };

        if (!alloc(&d_bits_,        static_cast<size_t>(n_out) * n_words * sizeof(uint32_t), "cudaMalloc(d_bits)")) return false;
        if (!alloc(&d_scales_,      static_cast<size_t>(n_out) * sizeof(float),              "cudaMalloc(d_scales)")) return false;
        if (!alloc(&d_lut_,         static_cast<size_t>(kMaxQ) * static_cast<size_t>(n_in) * 4u * sizeof(float), "cudaMalloc(d_lut)")) return false;
        if (!alloc(&d_cand_ids_,    static_cast<size_t>(kMaxQ) * static_cast<size_t>(k_eff) * sizeof(int32_t),   "cudaMalloc(d_cand_ids)")) return false;
        if (!alloc(&d_cand_pos_,    static_cast<size_t>(kMaxQ) * static_cast<size_t>(k_eff) * sizeof(int32_t),   "cudaMalloc(d_cand_pos)")) return false;
        if (!alloc(&d_unique_ids_,  static_cast<size_t>(kMaxQ) * static_cast<size_t>(k_eff) * sizeof(int32_t),   "cudaMalloc(d_unique_ids)")) return false;
        if (!alloc(&d_proj_scores_, static_cast<size_t>(kMaxQ) * static_cast<size_t>(kMaxQ) *
                                    static_cast<size_t>(k_eff) * sizeof(float),              "cudaMalloc(d_proj_scores)")) return false;
        if (!alloc(&d_ht_key_,      static_cast<size_t>(kHashCap) * sizeof(int32_t),         "cudaMalloc(d_ht_key)")) return false;
        if (!alloc(&d_ht_val_,      static_cast<size_t>(kHashCap) * sizeof(int32_t),         "cudaMalloc(d_ht_val)")) return false;
        if (!alloc(&d_num_unique_,  sizeof(int32_t),                                         "cudaMalloc(d_num_unique)")) return false;
        if (alloc_internal_scores) {
            if (!alloc(&d_scores_internal_,
                       static_cast<size_t>(kMaxQ) * static_cast<size_t>(n_out) * sizeof(float),
                       "cudaMalloc(d_scores_internal)")) return false;
        }
        vram_bytes_ = allocated;
        return true;
    }

    bool encode_row(int qtype, const uint8_t* row_src, int n_in, int row_idx,
                    float nvfp4_scale, float* f32_row,
                    uint32_t* h_bits, float* h_scales) noexcept {
        if (!dequant_row(qtype, row_src, f32_row, n_in)) return false;
        if (qtype == 40 && nvfp4_scale != 1.0f) {
            for (int j = 0; j < n_in; ++j) f32_row[j] *= nvfp4_scale;
        }

        uint16_t* dst_fp16 = h_fp16_ + static_cast<size_t>(row_idx) * static_cast<size_t>(n_in);
        for (int j = 0; j < n_in; ++j) {
            dst_fp16[j] = f32_to_fp16_rne(f32_row[j]);
        }

        // Compute 1-bit signs (>= 0) and FP32 mean-abs scales FROM THE STORED FP16 VALUES.
        const int n_words = n_in >> 5;
        uint32_t* bits_row = h_bits + static_cast<size_t>(row_idx) * static_cast<size_t>(n_words);
        double abs_sum = 0.0;
        for (int w = 0; w < n_words; ++w) {
            uint32_t word = 0u;
            for (int b = 0; b < 32; ++b) {
                const float vf = fp16_bits_to_f32(dst_fp16[w * 32 + b]);
                if (vf >= 0.0f) word |= (1u << b);
                abs_sum += std::fabs(static_cast<double>(vf));
            }
            bits_row[w] = word;
        }
        h_scales[row_idx] = static_cast<float>(abs_sum / static_cast<double>(n_in));
        return true;
    }

    bool finalize_build(int n_in, int n_out, int k_eff,
                        const std::vector<uint32_t>& h_bits,
                        const std::vector<float>& h_scales,
                        cudaStream_t stream, std::string* err_out) {
        cudaError_t st = cudaMemcpyAsync(d_bits_, h_bits.data(),
                                         h_bits.size() * sizeof(uint32_t),
                                         cudaMemcpyHostToDevice, stream);
        if (st != cudaSuccess) return detail::set_cuda_err(err_out, "cudaMemcpyAsync(d_bits)", st);
        st = cudaMemcpyAsync(d_scales_, h_scales.data(),
                             h_scales.size() * sizeof(float),
                             cudaMemcpyHostToDevice, stream);
        if (st != cudaSuccess) return detail::set_cuda_err(err_out, "cudaMemcpyAsync(d_scales)", st);
        st = cudaStreamSynchronize(stream);
        if (st != cudaSuccess) return detail::set_cuda_err(err_out, "cudaStreamSynchronize(build)", st);

        int dev = 0;
        cudaGetDevice(&dev);
        int max_smem_optin = 49152;
        cudaDeviceGetAttribute(&max_smem_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        const size_t need_smem = static_cast<size_t>(n_in >> 1) * sizeof(uint32_t);
        if (need_smem <= static_cast<size_t>(max_smem_optin)) {
            if (need_smem > 49152u) {
                st = cudaFuncSetAttribute(k_project_mapped,
                                          cudaFuncAttributeMaxDynamicSharedMemorySize,
                                          static_cast<int>(need_smem));
                if (st == cudaSuccess) {
                    use_smem_proj_ = true;
                } else {
                    cudaGetLastError();
                    use_smem_proj_ = false;
                }
            } else {
                use_smem_proj_ = true;
            }
        } else {
            use_smem_proj_ = false;
        }

        n_in_ = n_in;
        n_out_ = n_out;
        k_ = k_eff;
        ready_ = true;
        return true;
    }

    // Zero host syncs: 100% CUDA Graph & cond_loop capturable.
    bool launch_screen_and_project(const float* x_chunk, int q, float* d_scores,
                                   int& max_u_out, const int32_t*& cand_pos_out,
                                   cudaStream_t stream) const {
        const int lut_len = n_in_ * 4;
        const dim3 lut_grid(static_cast<unsigned int>((lut_len + 255) / 256), static_cast<unsigned int>(q));
        k_lut<<<lut_grid, 256, 0, stream>>>(x_chunk, d_lut_, q, n_in_);

        const int n_words = n_in_ >> 5;
        const int n_stripes = n_words >> 5;
        if (n_stripes <= 6) {
            constexpr int kThreads = 512;
            constexpr int kWarps = kThreads / 32;
            const int blocks = std::min((n_out_ + kWarps - 1) / kWarps, 192);
            for (int r = 0; r < q; ++r) {
                k_tiled_score_q1<<<blocks, kThreads, 0, stream>>>(
                    d_bits_, d_scales_,
                    d_lut_ + static_cast<size_t>(r) * static_cast<size_t>(lut_len),
                    d_scores + static_cast<size_t>(r) * static_cast<size_t>(n_out_),
                    n_in_, n_out_);
            }
        } else {
            constexpr int kThreads = 256;
            constexpr int kWarps = kThreads / 32;
            const dim3 sc_grid(static_cast<unsigned int>((n_out_ + kWarps - 1) / kWarps),
                               static_cast<unsigned int>((q + 3) / 4));
            k_score_q<<<sc_grid, kThreads, 0, stream>>>(
                d_bits_, d_scales_, d_lut_, d_scores, q, n_in_, n_out_);
        }

        k_topk_radix_select<<<q, 256, 0, stream>>>(d_scores, d_cand_ids_, q, n_out_, k_);

        const size_t smem_bytes = use_smem_proj_
            ? static_cast<size_t>(n_in_ >> 1) * sizeof(uint32_t)
            : 0u;

        if (q == 1) {
            max_u_out = k_;
            cand_pos_out = nullptr;
            k_project_mapped<<<k_, 256, smem_bytes, stream>>>(
                d_rows_mapped_, d_cand_ids_, nullptr, k_,
                x_chunk, d_proj_scores_, 1, n_in_, n_out_, k_, use_smem_proj_);
        } else {
            const int total_cands = q * k_;
            const unsigned int clr_blocks = static_cast<unsigned int>((kHashCap + 255) / 256);
            const unsigned int cand_blocks = static_cast<unsigned int>((total_cands + 255) / 256);
            k_unique_clear<<<clr_blocks, 256, 0, stream>>>(d_ht_key_, d_ht_val_, d_num_unique_);
            k_unique_insert<<<cand_blocks, 256, 0, stream>>>(
                d_cand_ids_, d_ht_key_, d_ht_val_, d_unique_ids_, d_num_unique_, total_cands);
            k_unique_lookup<<<cand_blocks, 256, 0, stream>>>(
                d_cand_ids_, d_ht_key_, d_ht_val_, d_cand_pos_, total_cands);

            max_u_out = total_cands;
            cand_pos_out = d_cand_pos_;
            k_project_mapped<<<total_cands, 256, smem_bytes, stream>>>(
                d_rows_mapped_, d_unique_ids_, d_num_unique_, 0,
                x_chunk, d_proj_scores_, q, n_in_, n_out_, total_cands, use_smem_proj_);
        }
        return true;
    }

    template <typename CntT>
    bool draft_topk16_impl(const float* x_f32, int T, float logit_scale, float logit_softcap,
                           void* d_cands_out, CntT* d_cand_cnt_out,
                           float* d_scores_scratch, cudaStream_t stream) const {
        if (!ready_ || !x_f32 || !d_cands_out || T <= 0) return false;
        float* scores = d_scores_scratch ? d_scores_scratch : d_scores_internal_;
        if (!scores) return false;

        auto* cands = static_cast<Cand*>(d_cands_out);
        for (int t0 = 0; t0 < T; t0 += kMaxQ) {
            const int q = std::min(kMaxQ, T - t0);
            const float* x_chunk = x_f32 + static_cast<size_t>(t0) * static_cast<size_t>(n_in_);
            int max_u = 0;
            const int32_t* cand_pos = nullptr;
            if (!launch_screen_and_project(x_chunk, q, scores, max_u, cand_pos, stream)) {
                return false;
            }
            k_compact_draft_topk16<CntT><<<q, 256, 0, stream>>>(
                d_proj_scores_, d_cand_ids_, cand_pos,
                cands + static_cast<size_t>(t0) * 16u,
                d_cand_cnt_out ? (d_cand_cnt_out + t0) : nullptr,
                q, k_, max_u, logit_scale, logit_softcap);
        }
        return true;
    }

    bool ready_ = false;
    int n_in_ = 0;
    int n_out_ = 0;
    int k_ = 0;
    size_t vram_bytes_ = 0;
    size_t host_bytes_ = 0;
    bool host_is_pinned_ = false;
    bool host_is_registered_ = false;
    bool use_smem_proj_ = false;

    uint16_t* h_fp16_ = nullptr;
    uint32_t* d_rows_mapped_ = nullptr;
    uint32_t* d_bits_ = nullptr;
    float* d_scales_ = nullptr;
    float* d_lut_ = nullptr;
    int32_t* d_cand_ids_ = nullptr;
    int32_t* d_cand_pos_ = nullptr;
    int32_t* d_unique_ids_ = nullptr;
    float* d_proj_scores_ = nullptr;
    int32_t* d_ht_key_ = nullptr;
    int32_t* d_ht_val_ = nullptr;
    int32_t* d_num_unique_ = nullptr;
    float* d_scores_internal_ = nullptr;
};

} // namespace strata::glimmer::schead
