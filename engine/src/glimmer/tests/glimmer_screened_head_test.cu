// engine/src/glimmer/tests/glimmer_screened_head_test.cu
// Standalone unit tests for glimmer_screened_head.cuh.

#include "glimmer_screened_head.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace sc = strata::glimmer::schead;

#define CHECK_CUDA(expr)                                                                    \
    do {                                                                                    \
        const cudaError_t _st = (expr);                                                     \
        if (_st != cudaSuccess) {                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s (%s)\n",                          \
                         __FILE__, __LINE__, #expr, cudaGetErrorString(_st));               \
            return false;                                                                   \
        }                                                                                   \
    } while (0)

#define CHECK_TRUE(cond, msg)                                                               \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "FAIL at %s:%d: %s\n", __FILE__, __LINE__, (msg));         \
            return false;                                                                   \
        }                                                                                   \
    } while (0)

static bool test_supports_qtype_and_fp16() {
    const int expected_supported[] = {
        0, 1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14,
        16, 17, 18, 19, 20, 21, 22, 23, 29, 30, 39, 40, 42
    };
    int count = 0;
    for (int qt = -1; qt <= 50; ++qt) {
        const bool want = std::find(std::begin(expected_supported),
                                    std::end(expected_supported), qt) != std::end(expected_supported);
        CHECK_TRUE(sc::supports_qtype(qt) == want, "supports_qtype mismatch");
        if (sc::supports_qtype(qt)) ++count;
    }
    CHECK_TRUE(count == 25, "must support exactly 25 qtypes");

    // Verify f32_to_fp16_rne round-trip on normal, zero, inf, nan, subnormal.
    CHECK_TRUE(sc::f32_to_fp16_rne(0.0f) == 0x0000u, "+0");
    CHECK_TRUE(sc::f32_to_fp16_rne(-0.0f) == 0x8000u, "-0");
    CHECK_TRUE(sc::f32_to_fp16_rne(1.0f) == 0x3C00u, "1.0");
    CHECK_TRUE(sc::f32_to_fp16_rne(-2.0f) == 0xC000u, "-2.0");
    CHECK_TRUE(sc::f32_to_fp16_rne(std::numeric_limits<float>::infinity()) == 0x7C00u, "+inf");
    CHECK_TRUE(sc::f32_to_fp16_rne(-std::numeric_limits<float>::infinity()) == 0xFC00u, "-inf");
    CHECK_TRUE((sc::f32_to_fp16_rne(std::numeric_limits<float>::quiet_NaN()) & 0x7C00u) == 0x7C00u, "nan");
    CHECK_TRUE(sc::f32_to_fp16_rne(1e-7f) != 0x0000u, "subnormal nonzero");
    CHECK_TRUE(sc::f32_to_fp16_rne(1e5f) == 0x7C00u, "overflow to inf");
    std::printf("PASS test_supports_qtype_and_fp16\n");
    return true;
}

static bool run_score_case(int D, int V, int q, cudaStream_t stream) {
    std::mt19937 rng(42 + D + V + q);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    const int n_words = D >> 5;
    std::vector<uint32_t> h_bits(static_cast<size_t>(V) * n_words);
    std::vector<float> h_scales(static_cast<size_t>(V));
    std::vector<float> h_x(static_cast<size_t>(q) * D);
    std::vector<float> h_ref_lut(static_cast<size_t>(q) * D * 4);
    std::vector<float> h_ref_out(static_cast<size_t>(q) * V);

    for (auto& w : h_bits) w = rng();
    for (auto& s : h_scales) s = std::fabs(dist(rng)) + 0.05f;
    for (auto& x : h_x) x = dist(rng);

    for (int r = 0; r < q; ++r) {
        for (int g = 0; g < D / 4; ++g) {
            for (int m = 0; m < 16; ++m) {
                float sum = 0.0f;
                for (int j = 0; j < 4; ++j) {
                    const float a = h_x[r * D + g * 4 + j];
                    sum += (m & (1 << j)) ? a : -a;
                }
                h_ref_lut[r * (D * 4) + g * 16 + m] = sum;
            }
        }
        for (int row = 0; row < V; ++row) {
            float acc = 0.0f;
            for (int j = 0; j < n_words; ++j) {
                const uint32_t word = h_bits[static_cast<size_t>(row) * n_words + j];
                for (int p = 0; p < 8; ++p) {
                    const int nib = static_cast<int>((word >> (4 * p)) & 15u);
                    acc += h_ref_lut[r * (D * 4) + (8 * j + p) * 16 + nib];
                }
            }
            h_ref_out[static_cast<size_t>(r) * V + row] = acc * h_scales[row];
        }
    }

    uint32_t* d_bits = nullptr;
    float* d_scales = nullptr;
    float* d_x = nullptr;
    float* d_lut = nullptr;
    float* d_out = nullptr;
    CHECK_CUDA(cudaMalloc(&d_bits, h_bits.size() * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_scales, h_scales.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_lut, h_ref_lut.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out, h_ref_out.size() * sizeof(float)));

    CHECK_CUDA(cudaMemcpyAsync(d_bits, h_bits.data(), h_bits.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_scales, h_scales.data(), h_scales.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice, stream));

    const dim3 lut_grid(static_cast<unsigned int>((D * 4 + 255) / 256), static_cast<unsigned int>(q));
    sc::k_lut<<<lut_grid, 256, 0, stream>>>(d_x, d_lut, q, D);

    std::vector<float> h_lut(h_ref_lut.size());
    CHECK_CUDA(cudaMemcpyAsync(h_lut.data(), d_lut, h_lut.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    for (size_t i = 0; i < h_lut.size(); ++i) {
        CHECK_TRUE(std::fabs(h_lut[i] - h_ref_lut[i]) <= 1e-5f, "LUT mismatch");
    }

    std::vector<float> h_out(h_ref_out.size());
    // Test k_score_q
    {
        constexpr int kWarps = 256 / 32;
        const dim3 sc_grid(static_cast<unsigned int>((V + kWarps - 1) / kWarps),
                           static_cast<unsigned int>((q + 3) / 4));
        sc::k_score_q<<<sc_grid, 256, 0, stream>>>(d_bits, d_scales, d_lut, d_out, q, D, V);
        CHECK_CUDA(cudaMemcpyAsync(h_out.data(), d_out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        float max_err = 0.0f;
        for (size_t i = 0; i < h_out.size(); ++i) {
            const float denom = std::max(1.0f, std::fabs(h_ref_out[i]));
            max_err = std::max(max_err, std::fabs(h_out[i] - h_ref_out[i]) / denom);
        }
        if (max_err >= 5e-4f) std::fprintf(stderr, "k_score_q max_err=%g (D=%d V=%d q=%d)\n", max_err, D, V, q);
        CHECK_TRUE(max_err < 5e-4f, "k_score_q mismatch");
    }

    // Test k_tiled_score_q1 when q == 1 and n_stripes <= 6
    if (q == 1 && ((D >> 5) >> 5) <= 6) {
        CHECK_CUDA(cudaMemsetAsync(d_out, 0, h_out.size() * sizeof(float), stream));
        constexpr int kWarps = 256 / 32;
        const int blocks = std::min((V + kWarps - 1) / kWarps, 1024);
        sc::k_tiled_score_q1<<<blocks, 256, 0, stream>>>(d_bits, d_scales, d_lut, d_out, D, V);
        CHECK_CUDA(cudaMemcpyAsync(h_out.data(), d_out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        float max_err = 0.0f;
        for (size_t i = 0; i < h_out.size(); ++i) {
            const float denom = std::max(1.0f, std::fabs(h_ref_out[i]));
            max_err = std::max(max_err, std::fabs(h_out[i] - h_ref_out[i]) / denom);
        }
        if (max_err >= 5e-4f) std::fprintf(stderr, "k_tiled_score_q1 max_err=%g (D=%d V=%d q=%d)\n", max_err, D, V, q);
        CHECK_TRUE(max_err < 5e-4f, "k_tiled_score_q1 mismatch");
    }

    cudaFree(d_bits);
    cudaFree(d_scales);
    cudaFree(d_x);
    cudaFree(d_lut);
    cudaFree(d_out);
    return true;
}

static bool test_lut_and_scoring(cudaStream_t stream) {
    CHECK_TRUE(run_score_case(256, 517, 1, stream), "D=256,V=517,q=1");
    CHECK_TRUE(run_score_case(256, 517, 5, stream), "D=256,V=517,q=5");
    CHECK_TRUE(run_score_case(6656, 4096, 1, stream), "D=6656,V=4096,q=1");
    CHECK_TRUE(run_score_case(6656, 4096, 3, stream), "D=6656,V=4096,q=3");
    std::printf("PASS test_lut_and_scoring\n");
    return true;
}

static bool test_radix_topk_ties_and_nans(cudaStream_t stream) {
    constexpr int q = 3;
    constexpr int V = 1029;
    constexpr int K = 17;
    std::vector<float> h_scores(q * V, -5.0f);

    // Row 0: heavy tie at 1.0f, plus NaNs, plus two higher values.
    h_scores[0 * V + 100] = 5.0f;
    h_scores[0 * V + 50]  = 5.0f;
    h_scores[0 * V + 5]   = std::numeric_limits<float>::quiet_NaN();
    h_scores[0 * V + 900] = std::numeric_limits<float>::quiet_NaN();
    for (int i = 0; i < V; ++i) {
        if (i % 25 == 0 && i != 50 && i != 100 && i != 900) h_scores[0 * V + i] = 1.0f;
    }

    // Row 1: -0.0f and +0.0f ties, negative values.
    for (int i = 0; i < V; ++i) h_scores[1 * V + i] = -10.0f - static_cast<float>(i) * 0.001f;
    h_scores[1 * V + 300] = -0.0f;
    h_scores[1 * V + 10]  = 0.0f;
    h_scores[1 * V + 700] = -0.0f;
    h_scores[1 * V + 20]  = 0.0f;
    h_scores[1 * V + 500] = -0.0f;

    // Row 2: random + NaN + Inf
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-20.0f, 20.0f);
    for (int i = 0; i < V; ++i) h_scores[2 * V + i] = dist(rng);
    h_scores[2 * V + 13] = std::numeric_limits<float>::infinity();
    h_scores[2 * V + 14] = -std::numeric_limits<float>::infinity();
    h_scores[2 * V + 15] = std::numeric_limits<float>::quiet_NaN();

    float* d_scores = nullptr;
    int32_t* d_out = nullptr;
    CHECK_CUDA(cudaMalloc(&d_scores, h_scores.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out, q * K * sizeof(int32_t)));
    CHECK_CUDA(cudaMemcpyAsync(d_scores, h_scores.data(), h_scores.size() * sizeof(float), cudaMemcpyHostToDevice, stream));

    sc::k_topk_radix_select<<<q, 256, 0, stream>>>(d_scores, d_out, q, V, K);

    std::vector<int32_t> h_out(q * K);
    CHECK_CUDA(cudaMemcpyAsync(h_out.data(), d_out, h_out.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    for (int r = 0; r < q; ++r) {
        std::vector<int32_t> ref_ids(V);
        for (int i = 0; i < V; ++i) ref_ids[i] = i;
        std::stable_sort(ref_ids.begin(), ref_ids.end(), [&](int32_t a, int32_t b) {
            const float va = h_scores[r * V + a];
            const float vb = h_scores[r * V + b];
            const bool na = std::isnan(va);
            const bool nb = std::isnan(vb);
            if (na != nb) return !na; // NaNs go last
            if (na && nb) return a < b;
            if (va != vb) return va > vb;
            return a < b;
        });
        std::set<int32_t> want_set(ref_ids.begin(), ref_ids.begin() + K);
        std::set<int32_t> got_set(h_out.begin() + r * K, h_out.begin() + (r + 1) * K);
        CHECK_TRUE(got_set == want_set, "radix topk set mismatch (ties/NaNs)");
    }

    cudaFree(d_scores);
    cudaFree(d_out);
    std::printf("PASS test_radix_topk_ties_and_nans\n");
    return true;
}

static bool test_unique_dedup(cudaStream_t stream) {
    constexpr int q = 8;
    constexpr int K = 64;
    constexpr int total = q * K;
    std::mt19937 rng(99);
    std::uniform_int_distribution<int32_t> id_dist(0, 79);

    std::vector<int32_t> h_cand(total);
    std::set<int32_t> unique_ref;
    for (int i = 0; i < total; ++i) {
        h_cand[i] = id_dist(rng);
        unique_ref.insert(h_cand[i]);
    }

    int32_t *d_cand = nullptr, *d_ht_k = nullptr, *d_ht_v = nullptr, *d_uniq = nullptr, *d_num = nullptr, *d_pos = nullptr;
    CHECK_CUDA(cudaMalloc(&d_cand, total * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_ht_k, sc::kHashCap * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_ht_v, sc::kHashCap * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_uniq, total * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_num, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_pos, total * sizeof(int32_t)));
    CHECK_CUDA(cudaMemcpyAsync(d_cand, h_cand.data(), total * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    sc::k_unique_clear<<<(sc::kHashCap + 255) / 256, 256, 0, stream>>>(d_ht_k, d_ht_v, d_num);
    sc::k_unique_insert<<<(total + 255) / 256, 256, 0, stream>>>(d_cand, d_ht_k, d_ht_v, d_uniq, d_num, total);
    sc::k_unique_lookup<<<(total + 255) / 256, 256, 0, stream>>>(d_cand, d_ht_k, d_ht_v, d_pos, total);

    int32_t h_num = 0;
    std::vector<int32_t> h_uniq(total), h_pos(total);
    CHECK_CUDA(cudaMemcpyAsync(&h_num, d_num, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaMemcpyAsync(h_uniq.data(), d_uniq, total * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaMemcpyAsync(h_pos.data(), d_pos, total * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    CHECK_TRUE(static_cast<size_t>(h_num) == unique_ref.size(), "unique count mismatch");
    std::set<int32_t> unique_got(h_uniq.begin(), h_uniq.begin() + h_num);
    CHECK_TRUE(unique_got == unique_ref, "unique id set mismatch");
    for (int i = 0; i < total; ++i) {
        CHECK_TRUE(h_pos[i] >= 0 && h_pos[i] < h_num, "cand_pos out of range");
        CHECK_TRUE(h_uniq[h_pos[i]] == h_cand[i], "cand_pos mapping mismatch");
    }

    cudaFree(d_cand);
    cudaFree(d_ht_k);
    cudaFree(d_ht_v);
    cudaFree(d_uniq);
    cudaFree(d_num);
    cudaFree(d_pos);
    std::printf("PASS test_unique_dedup\n");
    return true;
}

static bool test_end_to_end_and_graph(cudaStream_t stream) {
    constexpr int D = 256;
    constexpr int V = 517;
    constexpr int K = 64;
    const float logit_scale = 0.75f;
    const float logit_softcap = 15.0f;

    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);

    std::vector<uint16_t> h_w_f16(static_cast<size_t>(V) * D);
    std::vector<float> h_w_f32(static_cast<size_t>(V) * D);
    for (size_t i = 0; i < h_w_f16.size(); ++i) {
        h_w_f16[i] = sc::f32_to_fp16_rne(dist(rng));
        h_w_f32[i] = strata::glimmer::fp16_bits_to_f32(h_w_f16[i]);
    }

    sc::ScreenedHead head;
    std::string err;
    const bool ok = head.build_from_raw_rows(
        1 /* F16 */, reinterpret_cast<const uint8_t*>(h_w_f16.data()),
        D, V, K, 1.0f, true, stream, &err);
    CHECK_TRUE(ok, err.c_str());
    CHECK_TRUE(head.ready(), "head must be ready");
    CHECK_TRUE(head.n_in() == D && head.n_out() == V && head.k() == K, "geometry mismatch");

    // Make queries strongly aligned with chosen rows so 1-bit screening always captures them.
    for (int T : {1, 5, 32, 64}) {
        std::vector<float> h_x(static_cast<size_t>(T) * D);
        std::vector<int32_t> target_rows(static_cast<size_t>(T));
        for (int t = 0; t < T; ++t) {
            target_rows[t] = (t * 37 + 11) % V;
            for (int j = 0; j < D; ++j) {
                h_x[t * D + j] = h_w_f32[target_rows[t] * D + j] + 0.05f * dist(rng);
            }
        }

        float* d_x = nullptr;
        int32_t* d_ids = nullptr;
        float* d_logits = nullptr;
        sc::Cand* d_cands = nullptr;
        uint8_t* d_cnt8 = nullptr;
        int* d_cnti = nullptr;
        CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_ids, T * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_logits, static_cast<size_t>(T) * V * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_cands, static_cast<size_t>(T) * 16u * sizeof(sc::Cand)));
        CHECK_CUDA(cudaMalloc(&d_cnt8, T * sizeof(uint8_t)));
        CHECK_CUDA(cudaMalloc(&d_cnti, T * sizeof(int)));
        CHECK_CUDA(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice, stream));

        CHECK_TRUE(head.greedy_argmax(d_x, T, logit_scale, logit_softcap, d_ids, nullptr, stream), "greedy_argmax");
        CHECK_TRUE(head.masked_logits(d_x, T, logit_scale, logit_softcap, d_logits, stream), "masked_logits");
        CHECK_TRUE(head.draft_topk16(d_x, T, logit_scale, logit_softcap, d_cands, d_cnt8, nullptr, stream), "draft_topk16 u8");

        std::vector<int32_t> h_ids(T);
        std::vector<float> h_logits(static_cast<size_t>(T) * V);
        std::vector<sc::Cand> h_cands(static_cast<size_t>(T) * 16u);
        std::vector<uint8_t> h_cnt8(T);
        CHECK_CUDA(cudaMemcpyAsync(h_ids.data(), d_ids, T * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(h_logits.data(), d_logits, h_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(h_cands.data(), d_cands, h_cands.size() * sizeof(sc::Cand), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(h_cnt8.data(), d_cnt8, T * sizeof(uint8_t), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        for (int t = 0; t < T; ++t) {
            CHECK_TRUE(h_ids[t] == target_rows[t], "greedy_argmax did not pick aligned row");
            CHECK_TRUE(h_cnt8[t] == 16, "draft_topk16 valid count must be 16");
            CHECK_TRUE(h_cands[t * 16].id == h_ids[t], "draft_topk16[0] must match argmax");
            for (int s = 1; s < 16; ++s) {
                const auto& prev = h_cands[t * 16 + s - 1];
                const auto& cur  = h_cands[t * 16 + s];
                CHECK_TRUE(prev.score > cur.score || (prev.score == cur.score && prev.id < cur.id),
                           "draft_topk16 not sorted desc with lowest-id tie-break");
            }
            int included = 0;
            for (int v = 0; v < V; ++v) {
                if (h_logits[t * V + v] != sc::kExcludedLogit) ++included;
            }
            CHECK_TRUE(included == K, "masked_logits must scatter exactly K values");

            // Check exact dot product on winning row
            float ref_dot = 0.0f;
            for (int j = 0; j < D; ++j) ref_dot += h_w_f32[h_ids[t] * D + j] * h_x[t * D + j];
            const float ref_post = logit_softcap * std::tanh((ref_dot * logit_scale) / logit_softcap);
            CHECK_TRUE(std::fabs(h_logits[t * V + h_ids[t]] - ref_post) < 1e-4f, "masked_logits exact value mismatch");
            CHECK_TRUE(std::fabs(h_cands[t * 16].score - ref_post) < 1e-4f, "draft_topk16 exact value mismatch");
        }

        // Also check int* overload of draft_topk16
        CHECK_TRUE(head.draft_topk16(d_x, T, logit_scale, logit_softcap, d_cands, d_cnti, nullptr, stream), "draft_topk16 int");
        std::vector<int> h_cnti(T);
        CHECK_CUDA(cudaMemcpyAsync(h_cnti.data(), d_cnti, T * sizeof(int), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        for (int t = 0; t < T; ++t) CHECK_TRUE(h_cnti[t] == 16, "draft_topk16 int count mismatch");

        // CUDA Graph capture parity test for T=1 and T=5
        if (T == 1 || T == 5) {
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            CHECK_TRUE(head.greedy_argmax(d_x, T, logit_scale, logit_softcap, d_ids, nullptr, stream), "graph greedy");
            CHECK_TRUE(head.draft_topk16(d_x, T, logit_scale, logit_softcap, d_cands, d_cnt8, nullptr, stream), "graph topk16");
            CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
            CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            CHECK_CUDA(cudaMemsetAsync(d_ids, 0xFF, T * sizeof(int32_t), stream));
            CHECK_CUDA(cudaMemsetAsync(d_cnt8, 0, T * sizeof(uint8_t), stream));
            CHECK_CUDA(cudaGraphLaunch(exec, stream));
            std::vector<int32_t> g_ids(T);
            std::vector<uint8_t> g_cnt(T);
            CHECK_CUDA(cudaMemcpyAsync(g_ids.data(), d_ids, T * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(g_cnt.data(), d_cnt8, T * sizeof(uint8_t), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            CHECK_TRUE(g_ids == h_ids, "CUDA graph greedy_argmax parity mismatch");
            CHECK_TRUE(g_cnt == h_cnt8, "CUDA graph draft_topk16 parity mismatch");
            cudaGraphExecDestroy(exec);
            cudaGraphDestroy(graph);
        }

        cudaFree(d_x);
        cudaFree(d_ids);
        cudaFree(d_logits);
        cudaFree(d_cands);
        cudaFree(d_cnt8);
        cudaFree(d_cnti);
    }

    std::printf("PASS test_end_to_end_and_graph\n");
    return true;
}

static bool test_raw_qtypes_and_nvfp4_scale(cudaStream_t stream) {
    constexpr int D = 256;
    constexpr int V = 32;
    constexpr int K = 16;

    // 1. Q8_0 (qtype 8)
    {
        const size_t rb = strata::glimmer::qtype_row_bytes(8, D);
        std::vector<uint8_t> raw(static_cast<size_t>(V) * rb, 0);
        for (int r = 0; r < V; ++r) {
            for (int b = 0; b < D / 32; ++b) {
                uint8_t* blk = raw.data() + static_cast<size_t>(r) * rb + b * 34;
                const uint16_t d_h = sc::f32_to_fp16_rne(0.25f);
                std::memcpy(blk, &d_h, 2);
                auto* qs = reinterpret_cast<int8_t*>(blk + 2);
                for (int j = 0; j < 32; ++j) qs[j] = static_cast<int8_t>((r + b + j) % 15 - 7);
            }
        }
        sc::ScreenedHead h;
        std::string err;
        CHECK_TRUE(h.build_from_raw_rows(8, raw.data(), D, V, K, 1.0f, true, stream, &err), err.c_str());
    }

    // 2. Q4_K (qtype 12)
    {
        const size_t rb = strata::glimmer::qtype_row_bytes(12, D);
        std::vector<uint8_t> raw(static_cast<size_t>(V) * rb, 0);
        for (int r = 0; r < V; ++r) {
            uint8_t* blk = raw.data() + static_cast<size_t>(r) * rb;
            const uint16_t d_h = sc::f32_to_fp16_rne(0.5f);
            const uint16_t m_h = sc::f32_to_fp16_rne(0.1f);
            std::memcpy(blk, &d_h, 2);
            std::memcpy(blk + 2, &m_h, 2);
            std::memset(blk + 4, 3, 12);
            std::memset(blk + 16, static_cast<uint8_t>((r & 15) | ((r & 15) << 4)), 128);
        }
        sc::ScreenedHead h;
        std::string err;
        CHECK_TRUE(h.build_from_raw_rows(12, raw.data(), D, V, K, 1.0f, true, stream, &err), err.c_str());
    }

    // 3. Q6_K (qtype 14)
    {
        const size_t rb = strata::glimmer::qtype_row_bytes(14, D);
        std::vector<uint8_t> raw(static_cast<size_t>(V) * rb, 0);
        for (int r = 0; r < V; ++r) {
            uint8_t* blk = raw.data() + static_cast<size_t>(r) * rb;
            std::memset(blk, static_cast<uint8_t>(r & 0xFF), 128);
            std::memset(blk + 128, 0x55, 64);
            std::memset(blk + 192, 2, 16);
            const uint16_t d_h = sc::f32_to_fp16_rne(0.25f);
            std::memcpy(blk + 208, &d_h, 2);
        }
        sc::ScreenedHead h;
        std::string err;
        CHECK_TRUE(h.build_from_raw_rows(14, raw.data(), D, V, K, 1.0f, true, stream, &err), err.c_str());
    }

    // 4. NVFP4 (qtype 40) with nvfp4_scale = 0.25f vs 1.0f
    {
        const size_t rb = strata::glimmer::qtype_row_bytes(40, D);
        std::vector<uint8_t> raw(static_cast<size_t>(V) * rb, 0);
        for (int r = 0; r < V; ++r) {
            for (int b = 0; b < D / 64; ++b) {
                uint8_t* blk = raw.data() + static_cast<size_t>(r) * rb + b * 36;
                std::memset(blk, 0x38, 4); // UE4M3 scale = 1.0
                std::memset(blk + 4, 0x22, 32); // nonzero E2M1 values
            }
        }
        sc::ScreenedHead h1, h2;
        std::string err;
        CHECK_TRUE(h1.build_from_raw_rows(40, raw.data(), D, V, K, 1.0f, true, stream, &err), err.c_str());
        CHECK_TRUE(h2.build_from_raw_rows(40, raw.data(), D, V, K, 0.25f, true, stream, &err), err.c_str());

        std::vector<float> h_x(D, 1.0f);
        float *d_x = nullptr, *d_l1 = nullptr, *d_l2 = nullptr;
        CHECK_CUDA(cudaMalloc(&d_x, D * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_l1, V * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_l2, V * sizeof(float)));
        CHECK_CUDA(cudaMemcpyAsync(d_x, h_x.data(), D * sizeof(float), cudaMemcpyHostToDevice, stream));
        CHECK_TRUE(h1.masked_logits(d_x, 1, 1.0f, 0.0f, d_l1, stream), "nvfp4 scale=1.0");
        CHECK_TRUE(h2.masked_logits(d_x, 1, 1.0f, 0.0f, d_l2, stream), "nvfp4 scale=0.25");

        std::vector<float> l1(V), l2(V);
        CHECK_CUDA(cudaMemcpyAsync(l1.data(), d_l1, V * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(l2.data(), d_l2, V * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        int matched = 0;
        for (int v = 0; v < V; ++v) {
            if (l1[v] != sc::kExcludedLogit && l2[v] != sc::kExcludedLogit) {
                CHECK_TRUE(std::fabs(l2[v] - 0.25f * l1[v]) < 1e-3f, "NVFP4 scale=0.25 ratio mismatch");
                ++matched;
            }
        }
        CHECK_TRUE(matched > 0, "NVFP4 must have overlapping shortlisted rows");
        cudaFree(d_x);
        cudaFree(d_l1);
        cudaFree(d_l2);
    }

    std::printf("PASS test_raw_qtypes_and_nvfp4_scale\n");
    return true;
}

int main() {
    int dev_cnt = 0;
    if (cudaGetDeviceCount(&dev_cnt) != cudaSuccess || dev_cnt <= 0) {
        std::printf("SKIP glimmer_screened_head_test (no CUDA device)\n");
        return 77;
    }
    cudaStream_t stream = nullptr;
    if (cudaStreamCreate(&stream) != cudaSuccess) {
        std::fprintf(stderr, "cudaStreamCreate failed\n");
        return 1;
    }

    const bool ok =
        test_supports_qtype_and_fp16() &&
        test_lut_and_scoring(stream) &&
        test_radix_topk_ties_and_nans(stream) &&
        test_unique_dedup(stream) &&
        test_end_to_end_and_graph(stream) &&
        test_raw_qtypes_and_nvfp4_scale(stream);

    cudaStreamDestroy(stream);
    if (!ok) {
        std::fprintf(stderr, "FAILED glimmer_screened_head_test\n");
        return 1;
    }
    std::printf("ALL glimmer_screened_head_test PASSED\n");
    return 0;
}
