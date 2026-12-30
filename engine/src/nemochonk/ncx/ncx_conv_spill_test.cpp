#include "ncx_conv_spill.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

void require_ok(bool ok, const std::string& err, const std::string& what) {
    require(ok, what + (err.empty() ? std::string() : ": " + err));
}

fs::path make_temp_root() {
    const auto stamp = static_cast<uint64_t>(
        std::chrono::high_resolution_clock::now().time_since_epoch().count());
    const auto pid = ncx_spill_detail::own_pid();
    for (uint64_t attempt = 0; attempt < 1000; ++attempt) {
        const std::string name = "ncx-conv-spill-test-" + std::to_string(pid) + "-" +
                                 std::to_string(stamp) + "-" + std::to_string(attempt);
        const fs::path root = fs::temp_directory_path() / name;
        std::error_code ec;
        if (fs::create_directory(root, ec)) return root;
        require(!ec, "cannot create temporary test root: " + ec.message());
    }
    throw std::runtime_error("cannot allocate a unique temporary test root");
}

struct TempRootGuard {
    explicit TempRootGuard(fs::path path) : root(std::move(path)) {}
    ~TempRootGuard() {
        std::error_code ec;
        fs::remove_all(root, ec);
    }
    fs::path root;
};

fs::path make_subdir(const fs::path& root, const std::string& name) {
    const fs::path dir = root / name;
    std::error_code ec;
    fs::create_directories(dir, ec);
    require(!ec, "cannot create test directory " + dir.string() + ": " + ec.message());
    return dir;
}

void write_file(const fs::path& path, const std::vector<uint8_t>& bytes) {
    std::FILE* fp = ncx_spill_fopen(path, "wb");
    require(fp != nullptr, "cannot create " + path.string());
    bool ok = bytes.empty() || std::fwrite(bytes.data(), 1, bytes.size(), fp) == bytes.size();
    if (std::fclose(fp) != 0) ok = false;
    require(ok, "cannot write " + path.string());
}

void write_text(const fs::path& path, const std::string& text) {
    write_file(path, std::vector<uint8_t>(text.begin(), text.end()));
}

uint64_t size_of_file(const fs::path& path) {
    std::error_code ec;
    const auto size = fs::file_size(path, ec);
    require(!ec, "cannot size " + path.string() + ": " + ec.message());
    return static_cast<uint64_t>(size);
}

// Flip one byte without relying on POSIX file APIs, so this also works with MSVC.
void flip_byte(const fs::path& path, uint64_t offset) {
    require(offset <= static_cast<uint64_t>(std::numeric_limits<long>::max()),
            "test file offset is too large");
    std::FILE* fp = ncx_spill_fopen(path, "r+b");
    require(fp != nullptr, "cannot open " + path.string() + " for corruption");
    bool ok = std::fseek(fp, static_cast<long>(offset), SEEK_SET) == 0;
    int value = 0;
    if (ok) {
        value = std::fgetc(fp);
        ok = value != EOF;
    }
    if (ok) {
        value ^= 0x01;
        ok = std::fseek(fp, static_cast<long>(offset), SEEK_SET) == 0 &&
             std::fputc(value, fp) != EOF;
    }
    if (std::fclose(fp) != 0) ok = false;
    require(ok, "cannot flip a byte in " + path.string());
}

bool same_imgs(const std::vector<NcxImgSig>& a, const std::vector<NcxImgSig>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].hash != b[i].hash || a[i].bytes != b[i].bytes ||
            a[i].n_tokens != b[i].n_tokens) return false;
    }
    return true;
}

bool same_conv(const NcxParkedConv& a, const NcxParkedConv& b) {
    if (a.toks != b.toks || !same_imgs(a.imgs, b.imgs) || a.ckpts.size() != b.ckpts.size() ||
        a.dsa_kv != b.dsa_kv || a.mtp_ring != b.mtp_ring || a.saved_len != b.saved_len ||
        a.prompt_len != b.prompt_len || a.mtp_mpos != b.mtp_mpos ||
        a.mtp_mpos_lo != b.mtp_mpos_lo || a.mtp_ring_max != b.mtp_ring_max ||
        a.mtp_w != b.mtp_w) return false;
    for (size_t i = 0; i < a.ckpts.size(); ++i) {
        const auto& ca = a.ckpts[i];
        const auto& cb = b.ckpts[i];
        if (ca.toks != cb.toks || !same_imgs(ca.imgs, cb.imgs) || ca.mtp_ok != cb.mtp_ok ||
            ca.blob != cb.blob || ca.hprev != cb.hprev || ca.used != cb.used) return false;
    }
    // NcxParkedConv::used is live cache bookkeeping, not part of the disk payload.
    return true;
}

NcxParkedConv make_rich_conv() {
    NcxParkedConv p;
    p.toks = {11, 22, 33, 44, 55, 66, 77};
    p.imgs = {
        {0x1111222233334444ull, 4096, 2},
        {0x5555666677778888ull, 8192, 3},
    };
    p.ckpts.resize(2);
    p.ckpts[0].toks = {11, 22, 33};
    p.ckpts[0].blob = {0, 1, 2, 3, 255};
    p.ckpts[0].hprev = {10, 20, 30};
    p.ckpts[0].mtp_ok = true;
    p.ckpts[1].toks = {11, 22, 33, 44, 55};
    p.ckpts[1].imgs = {p.imgs[0]};
    p.ckpts[1].blob = {9, 8, 7, 6, 5, 4, 3, 2, 1};
    p.ckpts[1].hprev = {11, 22, 33, 44, 55};
    p.ckpts[1].mtp_ok = false;
    p.dsa_kv = {1, 2, 3, 4, 5, 6, 7, 8};
    p.mtp_ring = {9, 8, 7, 6, 5, 4};
    p.saved_len = 7;
    p.prompt_len = 5;
    p.mtp_mpos = 4;
    p.mtp_mpos_lo = 2;
    p.mtp_ring_max = 11;
    p.mtp_w = 3;
    return p;
}

NcxParkedConv make_cap_conv(int tag) {
    NcxParkedConv p;
    p.toks = {tag, tag + 1, tag + 2, tag + 3};
    p.saved_len = 4;
    p.prompt_len = 0;
    p.dsa_kv.resize(2 * 1024 * 1024, static_cast<uint8_t>(tag));
    p.mtp_ring = {1, 2, 3, 4};
    return p;
}

void test_fingerprint(const fs::path& root) {
    const fs::path dir = make_subdir(root, "fingerprint");
    const fs::path path = dir / "multi-section.bin";
    const size_t size = 256 * 1024 + 137;  // >200 KiB, with three distinct sections.
    std::vector<uint8_t> bytes(size);
    for (size_t i = 0; i < size; ++i) {
        if (i < size / 3) bytes[i] = static_cast<uint8_t>(0x11 + (i & 7));
        else if (i < 2 * size / 3) bytes[i] = static_cast<uint8_t>(0x42 + (i & 15));
        else bytes[i] = static_cast<uint8_t>(0x80 + (i & 31));
    }
    write_file(path, bytes);
    require(size_of_file(path) > 200 * 1024, "fingerprint fixture is not large enough");

    uint64_t original = 0, again = 0;
    std::string err;
    require_ok(ncx_spill_fingerprint_file(path.string(), original, err), err,
               "initial fingerprint failed");
    require_ok(ncx_spill_fingerprint_file(path.string(), again, err), err,
               "repeated fingerprint failed");
    require(original == again, "fingerprint is not deterministic");

    const uint64_t offsets[] = {0, static_cast<uint64_t>(size / 2), static_cast<uint64_t>(size - 1)};
    for (uint64_t offset : offsets) {
        flip_byte(path, offset);
        uint64_t changed = 0;
        require_ok(ncx_spill_fingerprint_file(path.string(), changed, err), err,
                   "changed fingerprint failed");
        require(changed != original, "fingerprint did not detect a byte change");
        flip_byte(path, offset);  // Restore the original byte.
        uint64_t restored = 0;
        require_ok(ncx_spill_fingerprint_file(path.string(), restored, err), err,
                   "restored fingerprint failed");
        require(restored == original, "restoring a byte did not restore the fingerprint");
    }
}

void test_namespace_nonpersistent(const fs::path& root) {
    const fs::path dir = make_subdir(root, "namespace-nonpersistent");
    const fs::path dead = dir / "ncx-999999-0123456789abcdef";
    const fs::path foreign = dir / "fp-1234567890abcdef";
    const fs::path plain = dir / "plain.txt";
    require(fs::create_directory(dead), "cannot create dead namespace fixture");
    require(fs::create_directory(foreign), "cannot create foreign namespace fixture");
    write_text(foreign / "keep.txt", "foreign data");
    write_text(plain, "plain data");

    NcxSpillNamespace ns;
    std::string err;
    size_t cleaned = 0;
    require_ok(ns.open(dir, err, &cleaned), err, "non-persistent namespace open failed");
    require(ns.is_open() && !ns.persistent(), "namespace is not non-persistent");
    require(cleaned == 1, "dead namespace cleanup count is wrong");
    require(!fs::exists(dead), "dead Ncx namespace was not removed");
    require(fs::is_directory(foreign) && fs::exists(foreign / "keep.txt"),
            "foreign Qwen4 namespace was touched");
    require(fs::is_regular_file(plain), "plain file was touched");

    const fs::path opened = ns.dir();
    const std::string name = opened.filename().string();
    const std::string prefix = "ncx-" + std::to_string(ncx_spill_detail::own_pid()) + "-";
    require(name.rfind(prefix, 0) == 0 && ncx_spill_detail::is_process_name(name),
            "namespace name is not ncx-<pid>-<hex>");
    ns.close();
    require(!fs::exists(opened), "close did not remove the non-persistent folder");
    require(fs::is_directory(foreign) && fs::is_regular_file(plain),
            "close touched foreign entries");
}

void test_namespace_persistent_lock(const fs::path& root) {
    const fs::path dir = make_subdir(root, "namespace-persistent-lock");
    const uint64_t fp = 0x0123456789abcdefull;
    NcxSpillNamespace first, second;
    std::string err;
    require_ok(first.open(dir, err, nullptr, &fp), err, "persistent namespace open failed");
    require(first.persistent(), "first namespace is not persistent");
    require(first.dir().filename().string() == ncx_spill_detail::persist_name(fp),
            "persistent namespace has the wrong name");
    const fs::path persistent_dir = first.dir();

    require_ok(second.open(dir, err, nullptr, &fp), err, "contending namespace open failed");
    require(!second.persistent(), "lock contention did not fall back to a process folder");
    require(second.dir() != persistent_dir, "contending namespace reused the locked folder");
    require(ncx_spill_detail::is_process_name(second.dir().filename().string()),
            "fallback folder is not a process namespace");
    const fs::path fallback_dir = second.dir();
    second.close();
    require(!fs::exists(fallback_dir), "fallback folder was not removed on close");
    require(fs::is_directory(persistent_dir) && first.is_open() && first.persistent(),
            "lock contention damaged the persistent folder");

    first.close();
    require(fs::is_directory(persistent_dir), "persistent close removed the persistent folder");
}

void test_round_trip(const fs::path& root) {
    const fs::path dir = make_subdir(root, "round-trip");
    const NcxSpillIdentity id{0x1111111111111111ull, 0x2222222222222222ull};
    NcxConvSpill spill;
    std::string err;
    require_ok(spill.open(dir, uint64_t(8) << 20, id, false, err), err, "spill open failed");
    require(!spill.persistent(), "round-trip spill unexpectedly persistent");
    const NcxParkedConv parked = make_rich_conv();
    uint64_t serial = 0;
    require_ok(spill.put(parked, err, &serial), err, "spill put failed");
    require(serial != 0, "spill put returned a zero serial");
    const fs::path conv = spill.dir() / ("conv-" + std::to_string(serial) + ".ncxconv");
    const fs::path meta = spill.dir() / ("conv-" + std::to_string(serial) + ".ncxmeta");
    const uint64_t conv_size = size_of_file(conv);

    const std::vector<uint64_t> req_h{parked.imgs[0].hash};
    const std::vector<uint64_t> req_b{parked.imgs[0].bytes};
    const auto match = spill.best(parked.toks, req_h, req_b);
    require(match.serial == serial && match.ckpt_index == 1 && match.tokens == 5,
            "best did not select the longest matching checkpoint");

    NcxParkedConv loaded;
    uint64_t bytes_read = 0;
    require_ok(spill.load_serial(serial, loaded, bytes_read, err), err, "load_serial failed");
    require(bytes_read == conv_size, "load_serial reported the wrong byte count");
    require(same_conv(parked, loaded), "round-trip changed a parked conversation field");
    require(spill.size() == 0, "non-persistent load did not consume the entry");
    require(!fs::exists(conv) && !fs::exists(meta), "non-persistent load left files behind");
    spill.close();
}

void test_restart_adoption(const fs::path& root) {
    const fs::path dir = make_subdir(root, "restart-adoption");
    const NcxSpillIdentity id{0x3333333333333333ull, 0x4444444444444444ull};
    const NcxParkedConv parked = make_rich_conv();
    uint64_t serial = 0, conv_size = 0, meta_size = 0;
    fs::path conv, meta;
    {
        NcxConvSpill spill;
        std::string err;
        require_ok(spill.open(dir, uint64_t(8) << 20, id, true, err), err,
                   "persistent spill open failed");
        require(spill.persistent(), "spill did not acquire the persistent namespace");
        require_ok(spill.put(parked, err, &serial), err, "persistent put failed");
        conv = spill.dir() / ("conv-" + std::to_string(serial) + ".ncxconv");
        meta = spill.dir() / ("conv-" + std::to_string(serial) + ".ncxmeta");
        conv_size = size_of_file(conv);
        meta_size = size_of_file(meta);
        spill.close();
    }
    require(fs::exists(conv) && fs::exists(meta), "persistent close removed entry files");

    size_t adopted = 0, size_calls = 0;
    uint64_t observed_disk_bytes = 0;
    auto size_fn = [&](uint64_t disk_bytes) {
        observed_disk_bytes = disk_bytes;
        ++size_calls;
        return kNcxSpillMinCap + disk_bytes;
    };
    NcxConvSpill reopened;
    std::string err;
    require_ok(reopened.open(dir, uint64_t(8) << 20, id, true, err, nullptr, &adopted, size_fn),
               err, "persistent restart open failed");
    require(adopted == 1 && reopened.size() == 1 && reopened.has_serial(serial),
            "restart did not adopt the entry");
    require(size_calls == 1 && observed_disk_bytes == conv_size + meta_size,
            "size_fn did not receive adopted conv+meta bytes");
    require(reopened.bytes() == conv_size && reopened.cap() == kNcxSpillMinCap + observed_disk_bytes,
            "adopted bytes were not credited against the cap");
    const std::vector<uint64_t> req_h{parked.imgs[0].hash};
    const std::vector<uint64_t> req_b{parked.imgs[0].bytes};
    require(reopened.best(parked.toks, req_h, req_b).serial == serial,
            "adopted entry is not searchable");
    NcxParkedConv loaded;
    uint64_t bytes_read = 0;
    require_ok(reopened.load_serial(serial, loaded, bytes_read, err), err,
               "adopted load_serial failed");
    require(bytes_read == conv_size && same_conv(parked, loaded),
            "adopted entry did not round-trip");
    require(reopened.size() == 1, "persistent load consumed the adopted entry");
    reopened.close();

    NcxSpillIdentity incompatible_id = id;
    incompatible_id.config_fp += 1;
    NcxConvSpill incompatible;
    size_t incompatible_adopted = 99;
    require_ok(incompatible.open(dir, uint64_t(8) << 20, incompatible_id, true, err,
                                nullptr, &incompatible_adopted),
               err, "incompatible restart open failed");
    require(incompatible_adopted == 0 && incompatible.size() == 0 &&
                !incompatible.has_serial(serial),
            "incompatible config adopted an entry");
    require(!fs::exists(conv) && !fs::exists(meta),
            "incompatible config left the old entry files behind");
}

void test_lazy_corruption(const fs::path& root) {
    const fs::path dir = make_subdir(root, "lazy-corruption");
    const NcxSpillIdentity id{0x5555555555555555ull, 0x6666666666666666ull};
    const NcxParkedConv parked = make_rich_conv();
    uint64_t serial = 0, conv_size = 0;
    fs::path conv, meta;
    {
        NcxConvSpill spill;
        std::string err;
        require_ok(spill.open(dir, uint64_t(8) << 20, id, true, err), err, "spill open failed");
        require_ok(spill.put(parked, err, &serial), err, "put failed");
        conv = spill.dir() / ("conv-" + std::to_string(serial) + ".ncxconv");
        meta = spill.dir() / ("conv-" + std::to_string(serial) + ".ncxmeta");
        conv_size = size_of_file(conv);
        spill.close();
    }
    require(conv_size > sizeof(uint64_t) + 1, "corruption fixture is too small");
    // The final payload byte belongs to mtp_ring; changing it preserves the format
    // but invalidates the trailing integrity hash.
    flip_byte(conv, conv_size - sizeof(uint64_t) - 1);

    NcxConvSpill reopened;
    size_t adopted = 0;
    std::string err;
    require_ok(reopened.open(dir, uint64_t(8) << 20, id, true, err, nullptr, &adopted),
               err, "reopen after corruption failed");
    require(adopted == 1 && reopened.has_serial(serial),
            "metadata did not adopt the corrupted entry");
    NcxParkedConv loaded;
    uint64_t bytes_read = 0;
    require(!reopened.load_serial(serial, loaded, bytes_read, err),
            "corrupt conversation loaded successfully");
    require(err.find("integrity") != std::string::npos,
            "corruption was not detected by the integrity hash: " + err);
    require(!reopened.has_serial(serial) && reopened.size() == 0,
            "corrupt entry remained indexed");
    require(!fs::exists(conv) && !fs::exists(meta),
            "corrupt conv/meta pair was not deleted");
    reopened.close();
}

void test_superseded_cleanup(const fs::path& root) {
    const NcxSpillIdentity id{0x7777777777777777ull, 0x8888888888888888ull};
    std::string err;
    {
        const fs::path dir = make_subdir(root, "supersede-full-prefix");
        NcxConvSpill spill;
        require_ok(spill.open(dir, uint64_t(8) << 20, id, true, err), err, "open failed");
        NcxParkedConv old_conv;
        old_conv.toks = {1, 2, 3};
        old_conv.saved_len = 3;
        old_conv.prompt_len = 0;
        NcxParkedConv new_conv;
        new_conv.toks = {1, 2, 3, 4, 5};
        new_conv.saved_len = 5;
        new_conv.prompt_len = 5;
        uint64_t old_serial = 0, new_serial = 0;
        require_ok(spill.put(old_conv, err, &old_serial), err, "old put failed");
        require_ok(spill.put(new_conv, err, &new_serial), err, "new put failed");
        require(!spill.has_serial(old_serial) && spill.has_serial(new_serial) && spill.size() == 1,
                "strict full-prefix snapshot was not superseded");
    }
    {
        const fs::path dir = make_subdir(root, "supersede-prompt-prefix");
        NcxConvSpill spill;
        require_ok(spill.open(dir, uint64_t(8) << 20, id, true, err), err, "open failed");
        NcxParkedConv old_conv;
        old_conv.toks = {1, 2, 3, 8, 9};  // Not a full prefix of the new turn.
        old_conv.saved_len = 5;
        old_conv.prompt_len = 3;          // Its thinking-stripped prompt prefix matches.
        NcxParkedConv new_conv;
        new_conv.toks = {1, 2, 3, 4, 5, 6};
        new_conv.saved_len = 6;
        new_conv.prompt_len = 6;
        uint64_t old_serial = 0, new_serial = 0;
        require_ok(spill.put(old_conv, err, &old_serial), err, "old put failed");
        require_ok(spill.put(new_conv, err, &new_serial), err, "new put failed");
        require(!spill.has_serial(old_serial) && spill.has_serial(new_serial) && spill.size() == 1,
                "thinking-stripped prompt-prefix snapshot was not superseded (#10551)");
    }
    {
        const fs::path dir = make_subdir(root, "supersede-exact-persistent");
        NcxConvSpill spill;
        require_ok(spill.open(dir, uint64_t(8) << 20, id, true, err), err, "open failed");
        NcxParkedConv same;
        same.toks = {7, 8, 9};
        same.imgs = {{0x9999aaaabbbbccccull, 123, 1}};
        same.saved_len = 3;
        same.prompt_len = 2;  // Without the persistent exact-snapshot guard this is superseded.
        uint64_t first_serial = 0, second_serial = 0;
        require_ok(spill.put(same, err, &first_serial), err, "first exact put failed");
        require_ok(spill.put(same, err, &second_serial), err, "second exact put failed");
        require(spill.size() == 2 && spill.has_serial(first_serial) && spill.has_serial(second_serial),
                "persistent exact snapshot was deleted");
    }
}

void test_cap_and_lru(const fs::path& root) {
    const fs::path dir = make_subdir(root, "cap-lru");
    const NcxSpillIdentity id{0x9999999999999999ull, 0xaaaaaaaaaaaaaaaaull};
    const uint64_t cap = uint64_t(8) << 20;
    NcxConvSpill spill;
    std::string err;
    require_ok(spill.open(dir, cap, id, true, err), err, "cap/LRU open failed");
    auto put_tag = [&](int tag) {
        const NcxParkedConv p = make_cap_conv(tag);
        uint64_t serial = 0;
        require_ok(spill.put(p, err, &serial), err, "cap/LRU put failed for tag " + std::to_string(tag));
        require(spill.bytes() <= spill.cap(), "spill exceeded its cap");
        return serial;
    };

    const uint64_t serial1 = put_tag(1);
    const uint64_t serial2 = put_tag(2);
    const uint64_t serial3 = put_tag(3);
    require(spill.size() == 3, "unexpected entry count before eviction");
    const uint64_t serial4 = put_tag(4);
    require(!spill.has_serial(serial1) && spill.has_serial(serial2) &&
                spill.has_serial(serial3) && spill.has_serial(serial4) && spill.size() == 3,
            "oldest entry was not evicted first");

    NcxParkedConv restored;
    uint64_t bytes_read = 0;
    require_ok(spill.load_serial(serial2, restored, bytes_read, err), err,
               "LRU refresh load failed");
    require(bytes_read > 0 && restored.toks == std::vector<int>({2, 3, 4, 5}),
            "LRU refresh loaded the wrong entry");
    const uint64_t serial5 = put_tag(5);
    require(!spill.has_serial(serial3) && spill.has_serial(serial2) &&
                spill.has_serial(serial4) && spill.has_serial(serial5) && spill.size() == 3,
            "load_serial did not refresh LRU recency");
    require(spill.bytes() <= cap, "final spill usage exceeds cap");
    spill.close();
}

void test_writer(const fs::path& root) {
    (void)root;
    std::atomic<size_t> writes{0};
    {
        NcxSpillWriter writer([&](const NcxParkedConv& p) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            writes.fetch_add(1, std::memory_order_relaxed);
            return static_cast<uint64_t>(p.total_bytes());
        });
        for (int i = 0; i < 8; ++i) {
            auto p = std::make_unique<NcxParkedConv>();
            p->toks = {i, i + 1};
            p->saved_len = 2;
            writer.push(std::move(p));
        }
        require(writer.wait_idle_until(std::chrono::steady_clock::now() + std::chrono::seconds(10)),
                "async writer did not become idle");
        require(writer.pending() == 0 && writes.load() == 8,
                "async writer did not process every snapshot");
    }  // Destruction must stop and join the writer cleanly.
    require(writes.load() == 8, "writer destruction changed the completed write count");
}

void test_cost(const fs::path& root) {
    (void)root;
    NcxSpillCost cost;
    cost.reread_tokens_per_ms = 1.0;
    cost.write_bytes_per_ms = 1.0;
    cost.read_bytes_per_ms = 1.0;
    require(!cost.worth(16, 1024), "tiny conversation was considered worth spilling");
    require(cost.worth(4096, 1024), "long conversation was not considered worth spilling");
}

class TestHarness {
public:
    template <class F>
    void run(const char* name, F&& fn) {
        try {
            fn();
            ++passed_;
            std::cout << "[PASS] " << name << '\n';
        } catch (const std::exception& e) {
            ++failed_;
            std::cerr << "[FAIL] " << name << ": " << e.what() << '\n';
        } catch (...) {
            ++failed_;
            std::cerr << "[FAIL] " << name << ": unknown exception\n";
        }
    }

    size_t failed() const { return failed_; }

private:
    size_t passed_ = 0;
    size_t failed_ = 0;
};

}  // namespace

int main() {
    try {
        const fs::path root = make_temp_root();
        TempRootGuard guard(root);
        TestHarness harness;
        harness.run("ncx_spill_fingerprint_file", [&] { test_fingerprint(root); });
        harness.run("NcxSpillNamespace non-persistent cleanup", [&] { test_namespace_nonpersistent(root); });
        harness.run("NcxSpillNamespace persistent lock contention", [&] { test_namespace_persistent_lock(root); });
        harness.run("NcxConvSpill full round-trip", [&] { test_round_trip(root); });
        harness.run("persistent restart adoption", [&] { test_restart_adoption(root); });
        harness.run("lazy corruption detection", [&] { test_lazy_corruption(root); });
        harness.run("superseded turn cleanup", [&] { test_superseded_cleanup(root); });
        harness.run("cap enforcement and LRU eviction", [&] { test_cap_and_lru(root); });
        harness.run("NcxSpillWriter", [&] { test_writer(root); });
        harness.run("NcxSpillCost", [&] { test_cost(root); });
        std::cout << "ncx_conv_spill_test: " << harness.failed() << " failed test group(s)\n";
        return harness.failed() == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] test setup: " << e.what() << '\n';
        return 1;
    } catch (...) {
        std::cerr << "[FAIL] test setup: unknown exception\n";
        return 1;
    }
}
