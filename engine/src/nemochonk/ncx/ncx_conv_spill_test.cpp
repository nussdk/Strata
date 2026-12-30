// ncx_conv_spill_test.cpp - Standalone pure-C++20 unit tests for ncx SSD conversation-cache offloading & persistence.
#include "ncx_conv_spill.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace {

int g_pass = 0;
int g_fail = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

struct TempDir {
    fs::path path;
    explicit TempDir(const std::string& tag) {
        const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
        path = fs::temp_directory_path() / ("ncx_spill_test_" + tag + "_" + std::to_string(now));
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path, ec);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

void write_bytes(const fs::path& p, const std::vector<uint8_t>& data) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
}

NcxParkedConv make_conv(int n_toks, uint8_t seed, int prompt_len = 0,
                        std::vector<NcxImgSig> imgs = {}, size_t kv_bytes = 64 * 1024,
                        bool with_mtp = true) {
    NcxParkedConv p;
    p.saved_len = n_toks;
    p.prompt_len = prompt_len > 0 ? prompt_len : n_toks;
    p.imgs = imgs;
    p.toks.resize(static_cast<size_t>(n_toks));
    for (int i = 0; i < n_toks; ++i) p.toks[static_cast<size_t>(i)] = 100 + i;

    NcxCkpt c1;
    const int half = n_toks > 32 ? n_toks / 2 : n_toks;
    c1.toks.assign(p.toks.begin(), p.toks.begin() + half);
    c1.imgs = imgs;
    c1.blob.assign(1024, seed);
    c1.mtp_ok = with_mtp;
    if (with_mtp) c1.hprev.assign(32, static_cast<uint16_t>(0x1234 ^ seed));
    p.ckpts.push_back(std::move(c1));

    if (half < n_toks) {
        NcxCkpt c2;
        c2.toks = p.toks;
        c2.imgs = imgs;
        c2.blob.assign(2048, static_cast<uint8_t>(seed + 1));
        for (size_t i = 0; i < c2.blob.size(); ++i) c2.blob[i] ^= static_cast<uint8_t>(i & 0xFF);
        c2.mtp_ok = with_mtp;
        if (with_mtp) c2.hprev.assign(32, static_cast<uint16_t>(0x5678 ^ seed));
        p.ckpts.push_back(std::move(c2));
    }

    p.dsa_kv.resize(kv_bytes);
    for (size_t i = 0; i < kv_bytes; ++i) p.dsa_kv[i] = static_cast<uint8_t>((seed * 31 + i) & 0xFF);

    if (with_mtp) {
        p.mtp_mpos = n_toks - 1;
        p.mtp_mpos_lo = 0;
        p.mtp_ring_max = n_toks;
        p.mtp_w = 128;
        p.mtp_ring.resize(4096);
        for (size_t i = 0; i < p.mtp_ring.size(); ++i) p.mtp_ring[i] = static_cast<uint8_t>((seed + i * 7) & 0xFF);
    }
    return p;
}

bool eq_conv(const NcxParkedConv& a, const NcxParkedConv& b) {
    if (a.saved_len != b.saved_len || a.prompt_len != b.prompt_len ||
        a.mtp_mpos != b.mtp_mpos || a.mtp_mpos_lo != b.mtp_mpos_lo ||
        a.mtp_ring_max != b.mtp_ring_max || a.mtp_w != b.mtp_w ||
        a.toks != b.toks || a.dsa_kv != b.dsa_kv || a.mtp_ring != b.mtp_ring ||
        a.imgs.size() != b.imgs.size() || a.ckpts.size() != b.ckpts.size()) {
        return false;
    }
    for (size_t i = 0; i < a.imgs.size(); ++i) {
        if (a.imgs[i].hash != b.imgs[i].hash || a.imgs[i].bytes != b.imgs[i].bytes ||
            a.imgs[i].n_tokens != b.imgs[i].n_tokens) return false;
    }
    for (size_t i = 0; i < a.ckpts.size(); ++i) {
        const auto& x = a.ckpts[i];
        const auto& y = b.ckpts[i];
        if (x.toks != y.toks || x.blob != y.blob || x.mtp_ok != y.mtp_ok || x.hprev != y.hprev ||
            x.imgs.size() != y.imgs.size()) return false;
        for (size_t j = 0; j < x.imgs.size(); ++j) {
            if (x.imgs[j].hash != y.imgs[j].hash || x.imgs[j].bytes != y.imgs[j].bytes ||
                x.imgs[j].n_tokens != y.imgs[j].n_tokens) return false;
        }
    }
    return true;
}

void test_1_fingerprinting() {
    TempDir td("fp");
    const fs::path f = td.path / "model.strata";
    std::vector<uint8_t> data(300 * 1024, 0x42);
    write_bytes(f, data);

    uint64_t fp1 = 0, fp2 = 0, fp_gguf = 0;
    std::string err;
    CHECK(ncx_spill::fingerprint_file(f.string(), false, fp1, err));
    CHECK(ncx_spill::fingerprint_file(f.string(), false, fp2, err));
    CHECK(fp1 == fp2 && fp1 != 0);

    // is_gguf flag changes fingerprint
    CHECK(ncx_spill::fingerprint_file(f.string(), true, fp_gguf, err));
    CHECK(fp_gguf != fp1);

    // Mutate middle byte
    data[data.size() / 2] ^= 0xFF;
    write_bytes(f, data);
    uint64_t fp_mid = 0;
    CHECK(ncx_spill::fingerprint_file(f.string(), false, fp_mid, err));
    CHECK(fp_mid != fp1);

    // Mutate end byte
    data[data.size() - 1] ^= 0xAA;
    write_bytes(f, data);
    uint64_t fp_end = 0;
    CHECK(ncx_spill::fingerprint_file(f.string(), false, fp_end, err));
    CHECK(fp_end != fp_mid);

    // Config fingerprint reacts to kv_type and mtp_window
    ncx_spill::ConfigParams c1;
    c1.kv_type = 0;
    c1.att_hd = 256;
    c1.idx_hd = 128;
    c1.gdp_heads = 24;
    c1.gdp_v = 64;
    c1.gdp_qk = 128;
    c1.dq = 3072;
    c1.dk = 9216;
    c1.dv = 4608;
    c1.hidden = 3072;
    c1.n_dsa_layers = 8;
    c1.n_gdp_layers = 32;
    c1.mtp_loaded = false;
    c1.mtp_window = 0;
    const uint64_t cf1 = ncx_spill::fingerprint_config(c1);
    c1.kv_type = 1;
    CHECK(ncx_spill::fingerprint_config(c1) != cf1);
    c1.kv_type = 0;
    c1.mtp_loaded = true;
    c1.mtp_window = 8192;
    CHECK(ncx_spill::fingerprint_config(c1) != cf1);
}

void test_2_nonpersistent_cleanup_and_foreign_safety() {
    TempDir td("cleanup");
    const fs::path dead_ncx = td.path / "ncx-99999-0123456789abcdef";
    const fs::path dead_ncx_fp = td.path / "ncx-fp-1111222233334444";
    const fs::path foreign_qwen = td.path / "fp-abcdef0123456789";
    const fs::path foreign_proc = td.path / "12345-abcdef0123456789";
    const fs::path foreign_file = td.path / "keep_me.txt";
    fs::create_directories(dead_ncx);
    fs::create_directories(dead_ncx_fp);
    fs::create_directories(foreign_qwen);
    fs::create_directories(foreign_proc);
    write_bytes(foreign_file, {1, 2, 3});

    std::string err;
    size_t cleaned = 0;
    ncx_spill::ConvSpill sp;
    CHECK(sp.open_with_cap(td.path.string(), 128ull << 20, nullptr, err, &cleaned));
    CHECK(!sp.persistent());
    CHECK(cleaned == 1);  // only dead_ncx
    CHECK(!fs::exists(dead_ncx));
    CHECK(fs::exists(dead_ncx_fp));   // non-persistent mode leaves ncx-fp-* alone
    CHECK(fs::exists(foreign_qwen));  // NEVER touch Qwen4 fp-*
    CHECK(fs::exists(foreign_proc));  // NEVER touch foreign per-process dir
    CHECK(fs::exists(foreign_file));  // NEVER touch arbitrary files
    const fs::path own_dir = sp.dir();
    CHECK(fs::exists(own_dir));
    CHECK(own_dir.filename().string().rfind("ncx-", 0) == 0);
    sp.close();
    CHECK(!fs::exists(own_dir));  // removed on clean close

    // Persistent mode cleans dead other-model ncx-fp-*, still never touches foreign fp-*
    ncx_spill::Identity id{0xAAAABBBBCCCCDDDDull, 0x1234ull};
    ncx_spill::ConvSpill sp2;
    size_t cleaned2 = 0;
    CHECK(sp2.open_with_cap(td.path.string(), 128ull << 20, &id, err, &cleaned2));
    CHECK(sp2.persistent());
    CHECK(cleaned2 == 1);
    CHECK(!fs::exists(dead_ncx_fp));
    CHECK(fs::exists(foreign_qwen));
    CHECK(fs::exists(foreign_proc));
    CHECK(fs::exists(foreign_file));
    sp2.close();
}

void test_3_lock_contention_fallback() {
    TempDir td("lock");
    ncx_spill::Identity id{0x0102030405060708ull, 0x99ull};
    std::string err;

    ncx_spill::ConvSpill s1;
    CHECK(s1.open_with_cap(td.path.string(), 128ull << 20, &id, err));
    CHECK(s1.persistent());
    CHECK(fs::path(s1.dir()).filename().string() == "ncx-fp-0102030405060708");

    ncx_spill::ConvSpill s2;
    CHECK(s2.open_with_cap(td.path.string(), 128ull << 20, &id, err));
    CHECK(!s2.persistent());
    CHECK(s2.dir() != s1.dir());
    const fs::path s2_dir = s2.dir();
    CHECK(s2_dir.filename().string().rfind("ncx-", 0) == 0);
    CHECK(s2_dir.filename().string().rfind("ncx-fp-", 0) != 0);

    s2.close();
    CHECK(!fs::exists(s2_dir));
    CHECK(fs::exists(s1.dir()));
    s1.close();
}

void test_4_round_trip() {
    TempDir td("rt");
    ncx_spill::Identity id{0xDEADBEEF12345678ull, 0xCAFEBABEull};
    std::string err;

    ncx_spill::ConvSpill sp;
    CHECK(sp.open_with_cap(td.path.string(), 128ull << 20, nullptr, err));

    std::vector<NcxImgSig> imgs = {{0x1111ull, 4096, 16}, {0x2222ull, 8192, 32}};
    NcxParkedConv orig = make_conv(128, 7, 100, imgs, 256 * 1024, true);

    uint64_t serial = 0, written = 0;
    CHECK(sp.put(orig, id, err, &serial, &written));
    CHECK(serial != 0 && written > orig.dsa_kv.size());

    std::vector<int> prompt = orig.toks;
    prompt.push_back(9999);
    std::vector<uint64_t> rh = {0x1111ull, 0x2222ull};
    std::vector<uint64_t> rb = {4096, 8192};
    ncx_spill::Match m = sp.best(prompt, rh, rb);
    CHECK(m.serial == serial && m.prefix_tokens == 128 && m.mtp_ok && m.img_count == 2);

    // Mismatched image fails match
    std::vector<uint64_t> bad_rh = {0x1111ull, 0x9999ull};
    CHECK(sp.best(prompt, bad_rh, rb).serial == 0);

    NcxParkedConv loaded;
    uint64_t read_b = 0;
    bool ram_short = false;
    CHECK(sp.load_serial(serial, id, loaded, err, &ram_short, &read_b));
    CHECK(!ram_short && read_b == written);
    CHECK(eq_conv(orig, loaded));
    // Non-persistent load removes entry
    CHECK(sp.size() == 0);
}

void test_5_persistent_adoption_config_mismatch_and_cap_credit() {
    TempDir td("adopt");
    ncx_spill::Identity id{0xFEEDFACECAFE0001ull, 0xABCDEF01ull};
    ncx_spill::Identity id_bad_cfg{id.model, 0xABCDEF02ull};
    std::string err;

    const uint64_t avail = ncx_spill::kDefaultFloorBytes + (80ull << 20);  // 80 MiB above floor
    uint64_t cap1 = 0;
    size_t cleaned = 0, adopted = 0;
    {
        ncx_spill::ConvSpill sp;
        cap1 = sp.open(td.path.string(), avail, 100, ncx_spill::kDefaultFloorBytes, &id, err, &cleaned, &adopted);
        CHECK(cap1 == (80ull << 20));
        CHECK(sp.persistent() && adopted == 0);

        NcxParkedConv conv = make_conv(64, 19, 64, {}, 20ull << 20, true);
        uint64_t ser = 0;
        CHECK(sp.put(conv, id, err, &ser));
        CHECK(ser != 0);
        sp.close();
    }

    // Verify retained_bytes reports our persisted files
    const uint64_t ret = ncx_spill::ConvSpill::retained_bytes(td.path.string(), id);
    CHECK(ret >= (20ull << 20));

    // Simulate OS free space dropping by the retained bytes: cap must credit them back!
    const uint64_t avail_after = avail - ret;
    {
        ncx_spill::ConvSpill sp;
        const uint64_t cap2 = sp.open(td.path.string(), avail_after, 100, ncx_spill::kDefaultFloorBytes, &id, err, &cleaned, &adopted);
        CHECK(cap2 == (80ull << 20));
        CHECK(adopted == 1);
        CHECK(sp.size() == 1);
        std::vector<int> prompt;
        for (int i = 0; i < 70; ++i) prompt.push_back(100 + i);
        const ncx_spill::Match m = sp.best(prompt, {}, {});
        CHECK(m.serial != 0 && m.prefix_tokens == 64);
        sp.close();
    }

    // Reopen with mismatched config fingerprint: adopted == 0 and stale files removed
    {
        ncx_spill::ConvSpill sp;
        CHECK(sp.open_with_cap(td.path.string(), 128ull << 20, &id_bad_cfg, err, &cleaned, &adopted));
        CHECK(adopted == 0);
        CHECK(sp.size() == 0);
        sp.close();
        CHECK(ncx_spill::ConvSpill::retained_bytes(td.path.string(), id) == 0);
    }
}

void test_6_lazy_corruption_detection() {
    TempDir td("corrupt");
    ncx_spill::Identity id{0x123456789ABCDEF0ull, 0x4242ull};
    std::string err;

    uint64_t serial = 0;
    fs::path conv_file;
    {
        ncx_spill::ConvSpill sp;
        CHECK(sp.open_with_cap(td.path.string(), 128ull << 20, &id, err));
        NcxParkedConv conv = make_conv(64, 5, 64, {}, 128 * 1024, false);
        CHECK(sp.put(conv, id, err, &serial));
        conv_file = fs::path(sp.dir()) / ("conv-" + std::to_string(serial) + ".ncxconv");
        sp.close();
    }

    // Flip one byte in the payload WITHOUT changing file size -> .ncxmeta adoption still succeeds (lazy!)
    {
        std::fstream f(conv_file, std::ios::in | std::ios::out | std::ios::binary);
        CHECK(f.is_open());
        f.seekp(1000);
        char b = 0;
        f.read(&b, 1);
        f.seekp(1000);
        b ^= 0x55;
        f.write(&b, 1);
    }

    {
        ncx_spill::ConvSpill sp;
        size_t adopted = 0;
        CHECK(sp.open_with_cap(td.path.string(), 128ull << 20, &id, err, nullptr, &adopted));
        CHECK(adopted == 1);  // adopted lazily from .ncxmeta + size check

        NcxParkedConv out;
        bool ram_short = false;
        CHECK(!sp.load_serial(serial, id, out, err, &ram_short));
        CHECK(!ram_short);
        CHECK(sp.size() == 0);
        CHECK(!fs::exists(conv_file));
        CHECK(!fs::exists(fs::path(conv_file).replace_extension(".ncxmeta")));
        sp.close();
    }
}

void test_7_superseded_cleanup() {
    TempDir td("sup");
    ncx_spill::Identity id{0xABCDEF1234567890ull, 0x7777ull};
    std::string err;

    ncx_spill::ConvSpill sp;
    CHECK(sp.open_with_cap(td.path.string(), 128ull << 20, &id, err));

    std::vector<NcxImgSig> img1 = {{0xAA11ull, 1000, 4}};
    // Turn 1: prompt_len=40, total=60 (e.g., 20 tokens of thinking tail at [40..60))
    NcxParkedConv turn1 = make_conv(60, 1, 40, img1, 16 * 1024, false);
    uint64_t s1 = 0;
    CHECK(sp.put(turn1, id, err, &s1));
    CHECK(sp.size() == 1);

    // Turn 2: thinking block stripped, shares prompt [0..40) and diverges at 40, grows to 80
    NcxParkedConv turn2 = make_conv(80, 2, 70, img1, 16 * 1024, false);
    turn2.toks[40] = 55555;
    turn2.ckpts.back().toks = turn2.toks;
    uint64_t s2 = 0;
    CHECK(sp.put(turn2, id, err, &s2));
    CHECK(!sp.has_serial(s1));  // superseded via thinking-stripped prompt_len prefix!
    CHECK(sp.has_serial(s2));
    CHECK(sp.size() == 1);

    // Different image is NOT superseded
    std::vector<NcxImgSig> img2 = {{0xBB22ull, 1000, 4}};
    NcxParkedConv other = make_conv(120, 3, 120, img2, 16 * 1024, false);
    uint64_t s3 = 0;
    CHECK(sp.put(other, id, err, &s3));
    CHECK(sp.size() == 2);  // both s2 and s3 remain

    // Strict full-token prefix with matching image IS superseded via drop_superseded
    std::vector<int> grown = turn2.toks;
    grown.push_back(777);
    CHECK(sp.drop_superseded(grown, img1) == 1);
    CHECK(!sp.has_serial(s2));
    CHECK(sp.has_serial(s3));
    sp.close();
}

void test_8_cap_lru_eviction_and_recency_refresh() {
    TempDir td("lru");
    ncx_spill::Identity id{0x0F0E0D0C0B0A0908ull, 0x3333ull};
    std::string err;

    // Cap fits ~2 entries of 1 MiB each, not 3.
    const uint64_t cap = (2560ull << 10);  // 2.5 MiB
    ncx_spill::ConvSpill sp;
    CHECK(sp.open_with_cap(td.path.string(), cap, &id, err));

    NcxParkedConv c1 = make_conv(64, 1, 64, {}, 1024 * 1024, false);
    NcxParkedConv c2 = make_conv(64, 2, 64, {}, 1024 * 1024, false);
    NcxParkedConv c3 = make_conv(64, 3, 64, {}, 1024 * 1024, false);
    // Make tokens distinct so they don't supersede each other
    for (int i = 0; i < 64; ++i) {
        c1.toks[i] = 1000 + i;
        c2.toks[i] = 2000 + i;
        c3.toks[i] = 3000 + i;
    }
    for (auto* c : {&c1, &c2, &c3}) {
        for (auto& ck : c->ckpts) ck.toks.assign(c->toks.begin(), c->toks.begin() + static_cast<std::ptrdiff_t>(ck.toks.size()));
    }

    uint64_t s1 = 0, s2 = 0, s3 = 0;
    CHECK(sp.put(c1, id, err, &s1));
    CHECK(sp.put(c2, id, err, &s2));
    CHECK(sp.size() == 2);

    // Refresh c1 via persistent load_serial so c2 becomes LRU
    NcxParkedConv tmp;
    CHECK(sp.load_serial(s1, id, tmp, err));

    // Insert c3 -> must evict c2 (LRU), keeping c1 and c3
    CHECK(sp.put(c3, id, err, &s3));
    CHECK(sp.has_serial(s1));
    CHECK(!sp.has_serial(s2));
    CHECK(sp.has_serial(s3));
    CHECK(sp.bytes() <= cap);
    sp.close();
}

void test_9_background_writer() {
    TempDir td("bg");
    ncx_spill::Identity id{0x5555666677778888ull, 0x1111ull};
    std::string err;

    ncx_spill::ConvSpill sp;
    CHECK(sp.open_with_cap(td.path.string(), 64ull << 20, &id, err));

    bool on_start_called = false;
    {
        ncx_spill::BackgroundWriter writer(
            [&](const NcxParkedConv& p, uint64_t) -> uint64_t {
                uint64_t ser = 0;
                std::string werr;
                return sp.put(p, id, werr, &ser) ? ser : 0;
            },
            [&]() {
                ncx_spill::lower_thread_priority();
                on_start_called = true;
            });

        auto p1 = std::make_unique<NcxParkedConv>(make_conv(64, 11, 64, {}, 64 * 1024, false));
        for (int i = 0; i < 64; ++i) p1->toks[i] = 5000 + i;
        for (auto& ck : p1->ckpts) ck.toks.assign(p1->toks.begin(), p1->toks.begin() + static_cast<std::ptrdiff_t>(ck.toks.size()));
        auto p2 = std::make_unique<NcxParkedConv>(make_conv(64, 12, 64, {}, 64 * 1024, false));
        for (int i = 0; i < 64; ++i) p2->toks[i] = 6000 + i;
        for (auto& ck : p2->ckpts) ck.toks.assign(p2->toks.begin(), p2->toks.begin() + static_cast<std::ptrdiff_t>(ck.toks.size()));

        writer.push(std::move(p1), 101);
        writer.push(std::move(p2), 102);

        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        CHECK(writer.wait_idle_until(deadline));
        CHECK(writer.idle());
        CHECK(on_start_called);

        auto done = writer.take_done();
        CHECK(done.size() == 2);
        CHECK(done[0].serial != 0 && done[1].serial != 0);
        CHECK(sp.size() == 2);
    }
    sp.close();
}

void test_10_cost_benefit_gate() {
    ncx_spill::SpillCost sc;
    // Defaults: reread 2 tok/ms, write 1e6 B/ms, read 1e6 B/ms, margin 1.25.
    // 100 tokens -> 50 ms reread; 200 MiB -> 400 ms round trip -> NOT worth it.
    CHECK(!sc.worth(100, 200ull << 20));
    // 8192 tokens -> 4096 ms reread; 200 MiB -> 419 ms round trip -> worth it!
    CHECK(sc.worth(8192, 200ull << 20));

    // saw_prompt ignores passes < kMinTokens (512)
    const double before = sc.reread_tokens_per_ms;
    sc.saw_prompt(256, 1000.0);
    CHECK(sc.reread_tokens_per_ms == before);

    // saw_prompt updates average when >= 512 tokens
    sc.saw_prompt(1024, 100.0);  // 10.24 tok/ms
    CHECK(sc.reread_tokens_per_ms > before);

    // Very slow write/read speeds should reject moderate token counts
    for (int i = 0; i < 20; ++i) {
        sc.saw_write(100ull << 20, 5000.0);
        sc.saw_read(100ull << 20, 5000.0);
    }
    CHECK(!sc.worth(2000, 100ull << 20));
}

}  // namespace

int main() {
    test_1_fingerprinting();
    test_2_nonpersistent_cleanup_and_foreign_safety();
    test_3_lock_contention_fallback();
    test_4_round_trip();
    test_5_persistent_adoption_config_mismatch_and_cap_credit();
    test_6_lazy_corruption_detection();
    test_7_superseded_cleanup();
    test_8_cap_lru_eviction_and_recency_refresh();
    test_9_background_writer();
    test_10_cost_benefit_gate();

    std::printf("ncx_conv_spill_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
