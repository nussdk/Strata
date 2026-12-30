#pragma once

#include "ncx_conv_types.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

/// SSD storage for NemoChonk parked conversations.  The entry list and budget are locked; file I/O is not.
class NcxConvSpill {
public:
    struct CkptStub {
        std::vector<int> toks;
        std::vector<NcxImgSig> imgs;
        bool mtp_ok = false;
    };
    struct Entry {
        uint64_t serial = 0;
        std::filesystem::path file;
        uint64_t bytes = 0;
        uint64_t used = 0;
        int saved_len = 0;
        int prompt_len = 0;
        std::vector<int> toks;
        std::vector<NcxImgSig> imgs;
        std::vector<CkptStub> ckpts;
    };
    struct Match {
        uint64_t serial = 0;
        size_t ckpt_index = 0;
        size_t tokens = 0;
        std::vector<NcxImgSig> imgs;
    };

    NcxConvSpill() = default;
    NcxConvSpill(const NcxConvSpill&) = delete;
    NcxConvSpill& operator=(const NcxConvSpill&) = delete;
    ~NcxConvSpill() { close(); }

    bool open(const std::filesystem::path& root, uint64_t cap, const NcxSpillIdentity& id, bool persist,
              std::string& err, size_t* cleaned = nullptr, size_t* adopted = nullptr,
              const std::function<uint64_t(uint64_t)>& size_fn = {}) {
        std::lock_guard<std::mutex> lk(mu_);
        entries_.clear();
        budget_ = NcxSpillBudget{cap, 0, 0};
        next_serial_ = 1;
        tick_ = 0;
        id_ = id;
        if (adopted) *adopted = 0;
        if (!ns_.open(root, err, cleaned, persist ? &id.model_fp : nullptr)) return false;
        if (persist && ns_.persistent()) {
            try {
                adopt_locked(id, adopted, size_fn ? &size_fn : nullptr);
            } catch (const std::bad_alloc&) {
                err = "not enough RAM to adopt the SSD conversation tier";
                ns_.close();
                entries_.clear();
                budget_ = NcxSpillBudget{};
                return false;
            } catch (const std::exception& e) {
                err = std::string("cannot adopt the SSD conversation tier: ") + e.what();
                ns_.close();
                entries_.clear();
                budget_ = NcxSpillBudget{};
                return false;
            } catch (...) {
                err = "cannot adopt the SSD conversation tier";
                ns_.close();
                entries_.clear();
                budget_ = NcxSpillBudget{};
                return false;
            }
        }
        return true;
    }

    bool put(const NcxParkedConv& p, std::string& err, uint64_t* serial_out = nullptr) {
        if (serial_out) *serial_out = 0;
        err.clear();
        const uint64_t payload = static_cast<uint64_t>(p.total_bytes());
        if (payload > std::numeric_limits<uint64_t>::max() - (uint64_t(1) << 20)) {
            err = "the conversation is too large for the SSD tier";
            return false;
        }
        const uint64_t need = payload + (uint64_t(1) << 20);
        uint64_t serial = 0;
        std::filesystem::path file, meta;
        NcxSpillIdentity id;
        bool keep = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!enabled_locked()) {
                err = "the SSD tier is off";
                return false;
            }
            if (need > budget_.cap) {
                err = "larger than the whole SSD tier";
                return false;
            }
            if (next_serial_ == 0 || index_locked(next_serial_) != entries_.size()) {
                err = "the SSD serial space is exhausted";
                return false;
            }
            while (!budget_.reserve(need)) {
                size_t victim = entries_.size();
                for (size_t i = 0; i < entries_.size(); ++i) {
                    if (superseded_by(entries_[i], p, ns_.persistent())) {
                        victim = i;
                        break;
                    }
                }
                if (victim == entries_.size()) victim = lru_locked();
                if (victim == entries_.size()) {
                    err = "no room in the SSD tier";
                    return false;
                }
                drop_locked(victim);
            }
            serial = next_serial_;
            next_serial_ = next_serial_ == std::numeric_limits<uint64_t>::max() ? 0 : next_serial_ + 1;
            file = ns_.file_for(serial);
            keep = ns_.persistent();
            if (keep) meta = ns_.meta_for(serial);
            id = id_;
        }

        std::vector<uint8_t> meta_buf;
        Entry e;
        uint64_t written = 0;
        bool ok = false;
        try {
            e.toks = p.toks;
            e.imgs = p.imgs;
            e.saved_len = p.saved_len;
            e.prompt_len = p.prompt_len;
            e.ckpts.reserve(p.ckpts.size());
            for (const auto& c : p.ckpts) {
                CkptStub s;
                s.toks = c.toks;
                s.imgs = c.imgs;
                s.mtp_ok = c.mtp_ok;
                e.ckpts.push_back(std::move(s));
            }
            if (!write_conv_atomic(file, p, id, written, err)) {
                ok = false;
            } else {
                if (keep) {
                    meta_buf = make_meta_buffer(e, id, written);
                    if (!write_atomic(meta, meta_buf, err)) {
                        remove_file(file);
                        remove_file(meta);
                        written = 0;
                    } else {
                        ok = true;
                    }
                } else {
                    ok = true;
                }
            }
        } catch (const std::bad_alloc&) {
            err = "not enough RAM to write the SSD conversation";
            ok = false;
        } catch (const std::exception& e) {
            err = std::string("cannot write the SSD conversation: ") + e.what();
            ok = false;
        } catch (...) {
            err = "cannot write the SSD conversation";
            ok = false;
        }
        if (!ok) {
            remove_file(file);
            if (keep) {
                remove_file(meta);
                remove_file(tmp_path(meta));
            }
            remove_file(tmp_path(file));
            written = 0;
        }

        std::lock_guard<std::mutex> lk(mu_);
        budget_.finish(need, ok ? static_cast<uint64_t>(written) : 0);
        if (!ok) return false;
        e.serial = serial;
        e.file = file;
        e.bytes = written;
        e.used = ++tick_;
        // A growing turn replaces earlier snapshots.  An exact persistent snapshot is retained.
        for (size_t i = entries_.size(); i-- > 0;) {
            if (superseded_by(entries_[i], p, keep)) drop_locked(i);
        }
        entries_.push_back(std::move(e));
        while (budget_.over() && entries_.size() > 1) drop_locked(lru_locked());
        if (budget_.over()) {
            const size_t i = index_locked(serial);
            if (i != entries_.size()) drop_locked(i);
            err = "the written conversation exceeds the SSD tier cap";
            return false;
        }
        if (serial_out) *serial_out = serial;
        return true;
    }

    Match best(const std::vector<int>& ids, const std::vector<uint64_t>& req_img_h,
               const std::vector<uint64_t>& req_img_b) const {
        std::lock_guard<std::mutex> lk(mu_);
        Match m;
        uint64_t best_used = 0;
        if (req_img_h.size() != req_img_b.size()) return m;
        for (const auto& e : entries_) {
            for (size_t k = 0; k < e.ckpts.size(); ++k) {
                const CkptStub& c = e.ckpts[k];
                const size_t pc = c.toks.size();
                if (pc == 0 || pc >= ids.size()) continue;
                if (ncx_lcp(c.toks, ids, pc) != pc) continue;
                if (!ncx_imgs_prefix_match(c.imgs, req_img_h, req_img_b)) continue;
                if (pc > m.tokens || (pc == m.tokens && e.used > best_used)) {
                    m = Match{e.serial, k, pc, c.imgs};
                    best_used = e.used;
                }
            }
        }
        return m;
    }

    bool load_serial(uint64_t serial, NcxParkedConv& out, uint64_t& bytes_read_out, std::string& err) {
        bytes_read_out = 0;
        err.clear();
        std::filesystem::path file, meta;
        NcxSpillIdentity id;
        bool keep = false;
        uint64_t used = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            const size_t i = index_locked(serial);
            if (i == entries_.size()) {
                err = "no such SSD entry";
                return false;
            }
            file = entries_[i].file;
            meta = ns_.meta_for(serial);
            keep = ns_.persistent();
            id = id_;
            used = entries_[i].used;
            if (keep) {
                used = entries_[i].used = ++tick_;
                std::error_code ec;
                const auto now = std::filesystem::file_time_type::clock::now();
                std::filesystem::last_write_time(meta, now, ec);
                std::filesystem::last_write_time(file, now, ec);
            } else {
                budget_.drop(entries_[i].bytes);
                entries_.erase(entries_.begin() + static_cast<std::ptrdiff_t>(i));
            }
        }

        NcxParkedConv loaded;
        uint64_t got = 0;
        bool ok = false;
        try {
            ok = read_conv_path(file, id, loaded, got, err);
        } catch (const std::bad_alloc&) {
            err = "not enough RAM to read the SSD conversation";
            ok = false;
        } catch (const std::exception& e) {
            err = std::string("cannot read the SSD conversation: ") + e.what();
            ok = false;
        } catch (...) {
            err = "cannot read the SSD conversation";
            ok = false;
        }
        bytes_read_out = got;
        if (ok) {
            loaded.used = used;
            out = std::move(loaded);
        }
        if (!keep) {
            remove_file(file);
            remove_file(meta);
            remove_file(tmp_path(file));
            remove_file(tmp_path(meta));
        } else if (!ok) {
            std::lock_guard<std::mutex> lk(mu_);
            const size_t i = index_locked(serial);
            if (i != entries_.size()) drop_locked(i);
        }
        return ok;
    }

    bool has_serial(uint64_t serial) const {
        std::lock_guard<std::mutex> lk(mu_);
        return index_locked(serial) != entries_.size();
    }
    bool enabled() const {
        std::lock_guard<std::mutex> lk(mu_);
        return enabled_locked();
    }
    bool persistent() const {
        std::lock_guard<std::mutex> lk(mu_);
        return ns_.persistent();
    }
    size_t size() const {
        std::lock_guard<std::mutex> lk(mu_);
        return entries_.size();
    }
    uint64_t bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return budget_.used;
    }
    uint64_t cap() const {
        std::lock_guard<std::mutex> lk(mu_);
        return budget_.cap;
    }
    std::filesystem::path dir() const {
        std::lock_guard<std::mutex> lk(mu_);
        return ns_.dir();
    }
    bool drop_serial(uint64_t serial) {
        std::lock_guard<std::mutex> lk(mu_);
        const size_t i = index_locked(serial);
        if (i == entries_.size()) return false;
        drop_locked(i);
        return true;
    }
    size_t clear() {
        std::lock_guard<std::mutex> lk(mu_);
        const size_t n = entries_.size();
        while (!entries_.empty()) drop_locked(entries_.size() - 1);
        return n;
    }
    void close() {
        std::lock_guard<std::mutex> lk(mu_);
        if (!ns_.persistent()) {
            while (!entries_.empty()) drop_locked(entries_.size() - 1);
        }
        entries_.clear();
        budget_.used = 0;
        budget_.reserved = 0;
        ns_.close();
    }

private:
    enum class FileKind { none, conv, meta };

    struct Reader {
        const uint8_t* data = nullptr;
        size_t size = 0, at = 0;
        bool bad = false;
        size_t remaining() const { return size - at; }
        template <class T> T pod() {
            T v{};
            if (bad || sizeof(T) > size - at) {
                bad = true;
                return v;
            }
            std::memcpy(&v, data + at, sizeof(T));
            at += sizeof(T);
            return v;
        }
        bool get(void* dst, size_t n) {
            if (bad || n > size - at) {
                bad = true;
                return false;
            }
            if (n) std::memcpy(dst, data + at, n);
            at += n;
            return true;
        }
    };

    struct StreamHash64 {
        uint64_t h;
        uint8_t tail[8]{};
        size_t tail_size = 0;

        // The on-disk hash includes the total payload length in its initial state.
        explicit StreamHash64(uint64_t payload_size)
            : h(0x9E3779B97F4A7C15ull ^ (payload_size * 0xC2B2AE3D27D4EB4Full)) {}

        static void mix_word(uint64_t& state, uint64_t word) {
            state ^= word * 0x9E3779B185EBCA87ull;
            state = (state << 31) | (state >> 33);
            state *= 0xC2B2AE3D27D4EB4Full;
        }

        void update(const void* data, size_t n) {
            const uint8_t* p = static_cast<const uint8_t*>(data);
            size_t at = 0;
            if (tail_size) {
                const size_t take = std::min<size_t>(8 - tail_size, n);
                if (take) std::memcpy(tail + tail_size, p + at, take);
                tail_size += take;
                at += take;
                if (tail_size == 8) {
                    uint64_t word = 0;
                    std::memcpy(&word, tail, sizeof word);
                    mix_word(h, word);
                    tail_size = 0;
                }
            }
            while (n - at >= 8) {
                uint64_t word = 0;
                std::memcpy(&word, p + at, sizeof word);
                mix_word(h, word);
                at += 8;
            }
            if (at < n) {
                tail_size = n - at;
                std::memcpy(tail, p + at, tail_size);
            }
        }

        uint64_t finish() const {
            uint64_t state = h;
            uint64_t word = 0;
            for (size_t k = 0; k < tail_size; ++k)
                word |= static_cast<uint64_t>(tail[k]) << (8 * k);
            state ^= word * 0x165667B19E3779F9ull;
            state ^= state >> 29;
            state *= 0xBF58476D1CE4E5B9ull;
            state ^= state >> 32;
            return state;
        }
    };

    struct StreamWriter {
        std::FILE* fp;
        StreamHash64 hash;
        uint64_t written = 0;

        StreamWriter(std::FILE* f, uint64_t payload_size) : fp(f), hash(payload_size) {}

        bool write(const void* data, size_t n) {
            const uint64_t len = static_cast<uint64_t>(n);
            if (len != n || len > std::numeric_limits<uint64_t>::max() - written) return false;
            if (n && std::fwrite(data, 1, n, fp) != n) return false;
            hash.update(data, n);
            written += len;
            return true;
        }
        template <class T> bool pod(const T& v) {
            static_assert(std::is_trivially_copyable<T>::value, "disk fields must be trivially copyable");
            return write(&v, sizeof v);
        }
        bool write_bytes(const std::vector<uint8_t>& v) {
            const uint64_t n = static_cast<uint64_t>(v.size());
            return n == v.size() && pod(n) && write(v.data(), v.size());
        }
        bool write_tokens(const std::vector<int>& v) {
            const uint64_t n = static_cast<uint64_t>(v.size());
            if (n != v.size() || !pod(n)) return false;
            for (int t : v) if (!pod(static_cast<int32_t>(t))) return false;
            return true;
        }
        bool write_imgs(const std::vector<NcxImgSig>& v) {
            const uint64_t n = static_cast<uint64_t>(v.size());
            if (n != v.size() || !pod(n)) return false;
            for (const auto& im : v) {
                if (!pod(im.hash) || !pod(im.bytes) || !pod(static_cast<int32_t>(im.n_tokens))) return false;
            }
            return true;
        }
        bool write_hprev(const std::vector<uint16_t>& v) {
            const uint64_t n = static_cast<uint64_t>(v.size());
            if (n != v.size() || !pod(n)) return false;
            for (uint16_t hprev : v) if (!pod(hprev)) return false;
            return true;
        }
        bool write_conv(const NcxParkedConv& p, const NcxSpillIdentity& id) {
            if (!write("NXC1", 4) || !pod(uint32_t(1)) || !pod(id.model_fp) || !pod(id.config_fp) ||
                !pod(static_cast<int32_t>(p.saved_len)) || !pod(static_cast<int32_t>(p.prompt_len)) ||
                !pod(static_cast<int32_t>(p.mtp_mpos)) || !pod(static_cast<int32_t>(p.mtp_mpos_lo)) ||
                !pod(static_cast<int32_t>(p.mtp_ring_max)) || !pod(static_cast<int32_t>(p.mtp_w)) ||
                !write_tokens(p.toks) || !write_imgs(p.imgs)) return false;
            const uint64_t ckpts = static_cast<uint64_t>(p.ckpts.size());
            if (ckpts != p.ckpts.size() || !pod(ckpts)) return false;
            for (const auto& c : p.ckpts) {
                if (!write_tokens(c.toks) || !write_imgs(c.imgs) || !pod(uint8_t(c.mtp_ok ? 1 : 0)) ||
                    !write_hprev(c.hprev) || !write_bytes(c.blob)) return false;
            }
            return write_bytes(p.dsa_kv) && write_bytes(p.mtp_ring);
        }
    };

    struct StreamReader {
        std::FILE* fp;
        uint64_t payload_size;
        uint64_t bytes_read = 0;
        bool bad = false;
        StreamHash64 hash;

        StreamReader(std::FILE* f, uint64_t payload_size) : fp(f), payload_size(payload_size), hash(payload_size) {}
        uint64_t remaining() const { return bytes_read <= payload_size ? payload_size - bytes_read : 0; }
        template <class T> T pod() {
            T v{};
            if (bad || sizeof(T) > remaining()) {
                bad = true;
                return v;
            }
            if (!get(&v, sizeof v)) return v;
            return v;
        }
        bool get(void* dst, size_t n) {
            const uint64_t len = static_cast<uint64_t>(n);
            if (bad || len != n || len > remaining()) {
                bad = true;
                return false;
            }
            if (n && std::fread(dst, 1, n, fp) != n) {
                bad = true;
                return false;
            }
            hash.update(dst, n);
            bytes_read += len;
            return true;
        }
    };

    static bool regular_no_link(const std::filesystem::path& p) {
        std::error_code ec;
        if (std::filesystem::is_symlink(p, ec) || ec) return false;
        const bool regular = std::filesystem::is_regular_file(p, ec);
        return regular && !ec;
    }
    static void remove_file(const std::filesystem::path& p) {
        if (!regular_no_link(p)) return;
        std::error_code ec;
        std::filesystem::remove(p, ec);
    }
    static bool file_name(const std::filesystem::path& p, uint64_t& serial, FileKind& kind, bool& tmp) {
        std::string n = p.filename().string();
        tmp = n.size() >= 4 && n.compare(n.size() - 4, 4, ".tmp") == 0;
        if (tmp) n.erase(n.size() - 4);
        const char* ext = nullptr;
        if (n.size() >= 8 && n.compare(n.size() - 8, 8, ".ncxconv") == 0) {
            kind = FileKind::conv;
            ext = ".ncxconv";
        } else if (n.size() >= 8 && n.compare(n.size() - 8, 8, ".ncxmeta") == 0) {
            kind = FileKind::meta;
            ext = ".ncxmeta";
        } else {
            kind = FileKind::none;
            return false;
        }
        const std::string base = n.substr(0, n.size() - std::strlen(ext));
        if (base.size() <= 5 || base.compare(0, 5, "conv-") != 0) return false;
        uint64_t s = 0;
        for (size_t i = 5; i < base.size(); ++i) {
            if (base[i] < '0' || base[i] > '9') return false;
            const uint64_t d = static_cast<uint64_t>(base[i] - '0');
            if (s > (std::numeric_limits<uint64_t>::max() - d) / 10) return false;
            s = s * 10 + d;
        }
        if (s == 0) return false;
        serial = s;
        return true;
    }

    template <class T> static void append_pod(std::vector<uint8_t>& b, const T& v) {
        static_assert(std::is_trivially_copyable<T>::value, "disk fields must be trivially copyable");
        if (sizeof(T) > b.max_size() - b.size()) throw std::length_error("spill buffer too large");
        const size_t at = b.size();
        b.resize(at + sizeof(T));
        std::memcpy(b.data() + at, &v, sizeof(T));
    }
    static void append_bytes(std::vector<uint8_t>& b, const void* data, size_t n) {
        if (n > b.max_size() - b.size()) throw std::length_error("spill buffer too large");
        const size_t at = b.size();
        b.resize(at + n);
        if (n) std::memcpy(b.data() + at, data, n);
    }
    static void append_tokens(std::vector<uint8_t>& b, const std::vector<int>& toks) {
        append_pod(b, static_cast<uint64_t>(toks.size()));
        for (int t : toks) append_pod(b, static_cast<int32_t>(t));
    }
    static void append_imgs(std::vector<uint8_t>& b, const std::vector<NcxImgSig>& imgs) {
        append_pod(b, static_cast<uint64_t>(imgs.size()));
        for (const auto& im : imgs) {
            append_pod(b, im.hash);
            append_pod(b, im.bytes);
            append_pod(b, static_cast<int32_t>(im.n_tokens));
        }
    }
    static bool add_size(uint64_t& total, uint64_t n) {
        if (n > std::numeric_limits<uint64_t>::max() - total) return false;
        total += n;
        return true;
    }
    template <class T>
    static bool add_vector_size(uint64_t& total, const std::vector<T>& v, uint64_t width) {
        const uint64_t n = static_cast<uint64_t>(v.size());
        if (n != v.size() || width == 0 || n > (std::numeric_limits<uint64_t>::max() - sizeof(uint64_t)) / width)
            return false;
        return add_size(total, sizeof(uint64_t) + n * width);
    }
    static bool conv_payload_size(const NcxParkedConv& p, uint64_t& out) {
        uint64_t n = 0;
        constexpr uint64_t image_size = sizeof(uint64_t) + sizeof(uint64_t) + sizeof(int32_t);
        if (!add_size(n, 4) || !add_size(n, 4) || !add_size(n, sizeof(uint64_t)) ||
            !add_size(n, sizeof(uint64_t)) || !add_size(n, 6 * sizeof(int32_t)) ||
            !add_vector_size(n, p.toks, sizeof(int32_t)) || !add_vector_size(n, p.imgs, image_size) ||
            !add_size(n, sizeof(uint64_t))) return false;
        const uint64_t ckpts = static_cast<uint64_t>(p.ckpts.size());
        if (ckpts != p.ckpts.size()) return false;
        for (const auto& c : p.ckpts) {
            if (!add_vector_size(n, c.toks, sizeof(int32_t)) || !add_vector_size(n, c.imgs, image_size) ||
                !add_size(n, sizeof(uint8_t)) || !add_vector_size(n, c.hprev, sizeof(uint16_t)) ||
                !add_vector_size(n, c.blob, sizeof(uint8_t))) return false;
        }
        if (!add_vector_size(n, p.dsa_kv, sizeof(uint8_t)) ||
            !add_vector_size(n, p.mtp_ring, sizeof(uint8_t))) return false;
        out = n;
        return true;
    }
    static std::vector<uint8_t> make_meta_buffer(const Entry& e, const NcxSpillIdentity& id, uint64_t data_bytes) {
        std::vector<uint8_t> b;
        append_bytes(b, "NXM1", 4);
        append_pod(b, uint32_t(1));
        append_pod(b, id.model_fp);
        append_pod(b, id.config_fp);
        append_pod(b, data_bytes);
        append_pod(b, static_cast<int32_t>(e.saved_len));
        append_pod(b, static_cast<int32_t>(e.prompt_len));
        append_tokens(b, e.toks);
        append_imgs(b, e.imgs);
        append_pod(b, static_cast<uint64_t>(e.ckpts.size()));
        for (const auto& c : e.ckpts) {
            append_tokens(b, c.toks);
            append_imgs(b, c.imgs);
            append_pod(b, uint8_t(c.mtp_ok ? 1 : 0));
        }
        return b;
    }

    static std::filesystem::path tmp_path(const std::filesystem::path& path) {
        std::filesystem::path tmp = path;
        tmp += ".tmp";
        return tmp;
    }
    static bool write_atomic(const std::filesystem::path& path, const std::vector<uint8_t>& b, std::string& err) {
        const std::filesystem::path tmp = tmp_path(path);
        std::FILE* fp = ncx_spill_fopen(tmp, "wb");
        if (!fp) {
            err = "cannot write " + tmp.string();
            return false;
        }
        bool ok = b.empty() || std::fwrite(b.data(), 1, b.size(), fp) == b.size();
        if (std::fclose(fp) != 0) ok = false;
        if (!ok) {
            remove_file(tmp);
            err = "write failed (disk full?) " + tmp.string();
            return false;
        }
        if (!ncx_spill_atomic_replace(tmp, path)) {
            remove_file(tmp);
            err = "cannot rename the SSD conversation file " + path.string();
            return false;
        }
        return true;
    }

    static bool write_conv_atomic(const std::filesystem::path& path, const NcxParkedConv& p,
                                  const NcxSpillIdentity& id, uint64_t& written_out, std::string& err) {
        written_out = 0;
        err.clear();
        uint64_t payload_size = 0;
        if (!conv_payload_size(p, payload_size) ||
            payload_size > std::numeric_limits<uint64_t>::max() - sizeof(uint64_t)) {
            err = "the conversation is too large for the SSD tier";
            return false;
        }
        const std::filesystem::path tmp = tmp_path(path);
        std::vector<char> io_buf;
        std::FILE* fp = ncx_spill_fopen(tmp, "wb");
        if (!fp) {
            err = "cannot write " + tmp.string();
            return false;
        }
        struct Closer {
            std::FILE* f;
            ~Closer() { if (f) std::fclose(f); }
        } closer{fp};
        io_buf.resize(256 * 1024);
        bool ok = std::setvbuf(fp, io_buf.data(), _IOFBF, io_buf.size()) == 0;
        if (!ok) err = "cannot buffer SSD conversation file " + tmp.string();
        if (ok) {
            StreamWriter writer(fp, payload_size);
            ok = writer.write_conv(p, id) && writer.written == payload_size;
            if (ok) {
                const uint64_t digest = writer.hash.finish();
                ok = std::fwrite(&digest, sizeof digest, 1, fp) == 1;
                if (ok) written_out = payload_size + sizeof digest;
            }
        }
        if (!ok && err.empty()) err = "write failed (disk full?) " + tmp.string();
        if (std::fclose(fp) != 0) {
            ok = false;
            if (err.empty()) err = "write failed (disk full?) " + tmp.string();
        }
        closer.f = nullptr;
        if (!ok) {
            remove_file(tmp);
            written_out = 0;
            if (err.empty()) err = "write failed (disk full?) " + tmp.string();
            return false;
        }
        if (!ncx_spill_atomic_replace(tmp, path)) {
            remove_file(tmp);
            written_out = 0;
            err = "cannot rename the SSD conversation file " + path.string();
            return false;
        }
        return true;
    }

    static bool read_whole_file(const std::filesystem::path& path, std::vector<uint8_t>& b, uint64_t& bytes_out,
                                std::string& err) {
        bytes_out = 0;
        err.clear();
        if (!regular_no_link(path)) {
            err = "not a regular SSD file " + path.string();
            return false;
        }
        std::error_code ec;
        const uint64_t sz = static_cast<uint64_t>(std::filesystem::file_size(path, ec));
        if (ec || sz > std::numeric_limits<size_t>::max()) {
            err = "cannot size SSD file " + path.string();
            return false;
        }
        std::FILE* fp = ncx_spill_fopen(path, "rb");
        if (!fp) {
            err = "cannot read SSD file " + path.string();
            return false;
        }
        struct Closer {
            std::FILE* f;
            ~Closer() { if (f) std::fclose(f); }
        } closer{fp};
        b.resize(static_cast<size_t>(sz));
        if (sz && std::fread(b.data(), 1, static_cast<size_t>(sz), fp) != static_cast<size_t>(sz)) {
            err = "short read of SSD file " + path.string();
            return false;
        }
        if (std::fgetc(fp) != EOF || std::ferror(fp)) {
            err = "SSD file changed while reading " + path.string();
            return false;
        }
        bytes_out = sz;
        return true;
    }

    template <class R> static bool get_bytes(R& r, std::vector<uint8_t>& out) {
        const uint64_t n = r.template pod<uint64_t>();
        if (r.bad || n > r.remaining() || n > std::numeric_limits<size_t>::max()) {
            r.bad = true;
            return false;
        }
        out.resize(static_cast<size_t>(n));
        if (n && !r.get(out.data(), static_cast<size_t>(n))) return false;
        return true;
    }
    template <class R> static bool get_tokens(R& r, std::vector<int>& out) {
        const uint64_t n = r.template pod<uint64_t>();
        if (r.bad || n > r.remaining() / sizeof(int32_t) || n > std::numeric_limits<size_t>::max()) {
            r.bad = true;
            return false;
        }
        out.resize(static_cast<size_t>(n));
        for (size_t i = 0; i < out.size(); ++i) out[i] = static_cast<int>(r.template pod<int32_t>());
        return !r.bad;
    }
    template <class R> static bool get_imgs(R& r, std::vector<NcxImgSig>& out) {
        const uint64_t n = r.template pod<uint64_t>();
        constexpr uint64_t kImageBytes = sizeof(uint64_t) + sizeof(uint64_t) + sizeof(int32_t);
        if (r.bad || n > r.remaining() / kImageBytes || n > std::numeric_limits<size_t>::max()) {
            r.bad = true;
            return false;
        }
        out.resize(static_cast<size_t>(n));
        for (auto& im : out) {
            im.hash = r.template pod<uint64_t>();
            im.bytes = r.template pod<uint64_t>();
            im.n_tokens = static_cast<int>(r.template pod<int32_t>());
        }
        return !r.bad;
    }
    template <class R> static bool get_hprev(R& r, std::vector<uint16_t>& out) {
        const uint64_t n = r.template pod<uint64_t>();
        if (r.bad || n > r.remaining() / sizeof(uint16_t) || n > std::numeric_limits<size_t>::max()) {
            r.bad = true;
            return false;
        }
        out.resize(static_cast<size_t>(n));
        for (auto& h : out) h = r.template pod<uint16_t>();
        return !r.bad;
    }
    template <class R> static bool get_ckpt(R& r, NcxCkpt& c) {
        if (!get_tokens(r, c.toks) || !get_imgs(r, c.imgs)) return false;
        const uint8_t ok = r.template pod<uint8_t>();
        if (r.bad || ok > 1) {
            r.bad = true;
            return false;
        }
        c.mtp_ok = ok != 0;
        if (!get_hprev(r, c.hprev)) return false;
        return get_bytes(r, c.blob);
    }
    template <class R> static bool get_ckpts(R& r, std::vector<NcxCkpt>& out) {
        const uint64_t n = r.template pod<uint64_t>();
        constexpr uint64_t kMinCkptBytes = 8 + 8 + 1 + 8 + 8;
        if (r.bad || n > r.remaining() / kMinCkptBytes || n > std::numeric_limits<size_t>::max()) {
            r.bad = true;
            return false;
        }
        out.resize(static_cast<size_t>(n));
        for (auto& c : out) if (!get_ckpt(r, c)) return false;
        return true;
    }
    template <class R> static bool get_stubs(R& r, std::vector<CkptStub>& out) {
        const uint64_t n = r.template pod<uint64_t>();
        constexpr uint64_t kMinStubBytes = 8 + 8 + 1;
        if (r.bad || n > r.remaining() / kMinStubBytes || n > std::numeric_limits<size_t>::max()) {
            r.bad = true;
            return false;
        }
        out.resize(static_cast<size_t>(n));
        for (auto& c : out) {
            if (!get_tokens(r, c.toks) || !get_imgs(r, c.imgs)) return false;
            const uint8_t ok = r.template pod<uint8_t>();
            if (r.bad || ok > 1) {
                r.bad = true;
                return false;
            }
            c.mtp_ok = ok != 0;
        }
        return true;
    }

    static bool parse_conv_stream(StreamReader& r, const NcxSpillIdentity& id, NcxParkedConv& out,
                                  std::string& err) {
        err.clear();
        char magic[4]{};
        if (!r.get(magic, 4) || std::memcmp(magic, "NXC1", 4) != 0) {
            err = "bad SSD conversation magic";
            return false;
        }
        const uint32_t version = r.pod<uint32_t>();
        const uint64_t model = r.pod<uint64_t>(), config = r.pod<uint64_t>();
        if (r.bad || version != 1 || model != id.model_fp || config != id.config_fp) {
            err = "SSD conversation identity or version mismatch";
            return false;
        }
        NcxParkedConv tmp;
        tmp.saved_len = static_cast<int>(r.pod<int32_t>());
        tmp.prompt_len = static_cast<int>(r.pod<int32_t>());
        tmp.mtp_mpos = static_cast<int>(r.pod<int32_t>());
        tmp.mtp_mpos_lo = static_cast<int>(r.pod<int32_t>());
        tmp.mtp_ring_max = static_cast<int>(r.pod<int32_t>());
        tmp.mtp_w = static_cast<int>(r.pod<int32_t>());
        if (r.bad || !get_tokens(r, tmp.toks) || !get_imgs(r, tmp.imgs) || !get_ckpts(r, tmp.ckpts) ||
            !get_bytes(r, tmp.dsa_kv) || !get_bytes(r, tmp.mtp_ring) || r.bad ||
            r.bytes_read != r.payload_size) {
            err = "malformed SSD conversation";
            return false;
        }
        if (tmp.saved_len < 0 || tmp.prompt_len < 0 || static_cast<size_t>(tmp.saved_len) > tmp.toks.size() ||
            static_cast<size_t>(tmp.prompt_len) > tmp.toks.size()) {
            err = "out-of-bounds SSD conversation lengths";
            return false;
        }
        out = std::move(tmp);
        return true;
    }

    static bool parse_meta_buffer(const std::vector<uint8_t>& file, const NcxSpillIdentity& id, uint64_t data_bytes,
                                  Entry& out, std::string& err) {
        err.clear();
        if (file.size() < 4) {
            err = "truncated SSD metadata";
            return false;
        }
        Reader r{file.data(), file.size(), 0, false};
        char magic[4]{};
        if (!r.get(magic, 4) || std::memcmp(magic, "NXM1", 4) != 0) {
            err = "bad SSD metadata magic";
            return false;
        }
        const uint32_t version = r.pod<uint32_t>();
        const uint64_t model = r.pod<uint64_t>(), config = r.pod<uint64_t>();
        const uint64_t stored_bytes = r.pod<uint64_t>();
        if (r.bad || version != 1 || model != id.model_fp || config != id.config_fp || stored_bytes != data_bytes) {
            err = "SSD metadata identity or size mismatch";
            return false;
        }
        Entry tmp;
        tmp.saved_len = static_cast<int>(r.pod<int32_t>());
        tmp.prompt_len = static_cast<int>(r.pod<int32_t>());
        if (r.bad || !get_tokens(r, tmp.toks) || !get_imgs(r, tmp.imgs) || !get_stubs(r, tmp.ckpts) ||
            r.bad || r.at != file.size()) {
            err = "malformed SSD metadata";
            return false;
        }
        if (tmp.saved_len < 0 || tmp.prompt_len < 0 || static_cast<size_t>(tmp.saved_len) > tmp.toks.size() ||
            static_cast<size_t>(tmp.prompt_len) > tmp.toks.size()) {
            err = "out-of-bounds SSD metadata lengths";
            return false;
        }
        out = std::move(tmp);
        return true;
    }

    static bool imgs_equal(const std::vector<NcxImgSig>& a, const std::vector<NcxImgSig>& b) {
        if (a.size() != b.size()) return false;
        for (size_t i = 0; i < a.size(); ++i)
            if (a[i].hash != b[i].hash || a[i].bytes != b[i].bytes || a[i].n_tokens != b[i].n_tokens) return false;
        return true;
    }
    static bool read_conv_path(const std::filesystem::path& path, const NcxSpillIdentity& id, NcxParkedConv& out,
                               uint64_t& bytes_out, std::string& err) {
        bytes_out = 0;
        err.clear();
        if (!regular_no_link(path)) {
            err = "not a regular SSD file " + path.string();
            return false;
        }
        std::error_code ec;
        const auto sz = std::filesystem::file_size(path, ec);
        if (ec || sz < sizeof(uint64_t) || sz > std::numeric_limits<uint64_t>::max()) {
            err = "cannot size SSD file " + path.string();
            return false;
        }
        const uint64_t file_size = static_cast<uint64_t>(sz);
        const uint64_t payload_size = file_size - sizeof(uint64_t);
        std::vector<char> io_buf;
        std::FILE* fp = ncx_spill_fopen(path, "rb");
        if (!fp) {
            err = "cannot read SSD file " + path.string();
            return false;
        }
        struct Closer {
            std::FILE* f;
            ~Closer() { if (f) std::fclose(f); }
        } closer{fp};
        io_buf.resize(256 * 1024);
        if (std::setvbuf(fp, io_buf.data(), _IOFBF, io_buf.size()) != 0) {
            err = "cannot buffer SSD conversation file " + path.string();
            return false;
        }
        StreamReader reader(fp, payload_size);
        NcxParkedConv tmp;
        if (!parse_conv_stream(reader, id, tmp, err)) return false;
        if (reader.bytes_read != payload_size) {
            err = "malformed SSD conversation";
            return false;
        }
        uint64_t expected = 0;
        if (std::fread(&expected, sizeof expected, 1, fp) != 1) {
            err = "truncated SSD conversation";
            return false;
        }
        if (reader.hash.finish() != expected) {
            err = "SSD conversation integrity hash mismatch";
            return false;
        }
        if (std::fgetc(fp) != EOF || std::ferror(fp)) {
            err = "SSD file changed while reading " + path.string();
            return false;
        }
        out = std::move(tmp);
        bytes_out = file_size;
        return true;
    }

    static uint64_t add_sat(uint64_t a, uint64_t b) {
        return b > std::numeric_limits<uint64_t>::max() - a ? std::numeric_limits<uint64_t>::max() : a + b;
    }
    static bool superseded_by(const Entry& e, const NcxParkedConv& p, bool persistent) {
        if (persistent && e.toks == p.toks && imgs_equal(e.imgs, p.imgs)) return false;
        const size_t len = p.toks.size();
        const bool strict_full = e.toks.size() < len && ncx_lcp(e.toks, p.toks, e.toks.size()) == e.toks.size();
        const size_t plen = e.prompt_len > 0 ? static_cast<size_t>(e.prompt_len) : 0;
        const bool strict_prompt = plen > 0 && plen < len && plen <= e.toks.size() &&
                                   ncx_lcp(e.toks, p.toks, plen) == plen;
        return (strict_full || strict_prompt) && ncx_imgs_match_live(e.imgs, p.imgs);
    }

    size_t index_locked(uint64_t serial) const {
        for (size_t i = 0; i < entries_.size(); ++i) if (entries_[i].serial == serial) return i;
        return entries_.size();
    }
    bool enabled_locked() const { return ns_.is_open() && budget_.cap > 0; }
    size_t lru_locked() const {
        size_t best = entries_.size();
        for (size_t i = 0; i < entries_.size(); ++i)
            if (best == entries_.size() || entries_[i].used < entries_[best].used) best = i;
        return best;
    }
    void drop_locked(size_t i) {
        const Entry& e = entries_[i];
        remove_file(ns_.meta_for(e.serial));
        remove_file(e.file);
        remove_file(tmp_path(ns_.meta_for(e.serial)));
        remove_file(tmp_path(e.file));
        budget_.drop(e.bytes);
        entries_.erase(entries_.begin() + static_cast<std::ptrdiff_t>(i));
    }

    size_t adopt_locked(const NcxSpillIdentity& id, size_t* adopted,
                        const std::function<uint64_t(uint64_t)>* size_fn) {
        namespace fs = std::filesystem;
        struct Found {
            Entry e;
            fs::file_time_type time;
            uint64_t meta_bytes = 0;
        };
        const fs::path dir = ns_.dir();
        std::vector<fs::path> all;
        std::error_code ec;
        for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) all.push_back(it->path());

        // Only recognized Ncx temporary names are removed; unrelated files stay untouched.
        for (const auto& p : all) {
            uint64_t serial = 0;
            FileKind kind = FileKind::none;
            bool tmp = false;
            if (file_name(p, serial, kind, tmp) && tmp && kind != FileKind::none) remove_file(p);
        }

        std::vector<Found> found;
        std::vector<uint64_t> seen;
        for (const auto& p : all) {
            uint64_t serial = 0;
            FileKind kind = FileKind::none;
            bool tmp = false;
            if (!file_name(p, serial, kind, tmp) || tmp || kind != FileKind::meta) continue;
            const fs::path conv = ns_.file_for(serial);
            bool good = regular_no_link(conv);
            std::vector<uint8_t> meta_buf;
            Entry meta_state;
            uint64_t conv_size = 0, meta_size = 0;
            std::string why;
            if (good) {
                ec.clear();
                const auto size = fs::file_size(conv, ec);
                if (ec || size > std::numeric_limits<uint64_t>::max()) good = false;
                else conv_size = static_cast<uint64_t>(size);
            }
            if (good) good = read_whole_file(p, meta_buf, meta_size, why);
            if (good) good = parse_meta_buffer(meta_buf, id, conv_size, meta_state, why);
            if (good) {
                std::error_code e2;
                const auto t = fs::last_write_time(p, e2);
                if (e2) good = false;
                else {
                    meta_state.serial = serial;
                    meta_state.file = conv;
                    meta_state.bytes = conv_size;
                    found.push_back(Found{std::move(meta_state), t, meta_size});
                    seen.push_back(serial);
                }
            }
            if (!good) {
                remove_file(p);
                remove_file(conv);
            }
        }
        for (const auto& p : all) {
            uint64_t serial = 0;
            FileKind kind = FileKind::none;
            bool tmp = false;
            if (!file_name(p, serial, kind, tmp) || tmp || kind != FileKind::conv) continue;
            if (std::find(seen.begin(), seen.end(), serial) == seen.end()) remove_file(p);
        }

        std::sort(found.begin(), found.end(), [](const Found& a, const Found& b) {
            return a.time != b.time ? a.time < b.time : a.e.serial < b.e.serial;
        });
        uint64_t disk_bytes = 0;
        for (auto& f : found) {
            if (f.e.serial >= next_serial_)
                next_serial_ = f.e.serial == std::numeric_limits<uint64_t>::max() ? 0 : f.e.serial + 1;
            f.e.used = ++tick_;
            disk_bytes = add_sat(disk_bytes, f.e.bytes);
            disk_bytes = add_sat(disk_bytes, f.meta_bytes);
            budget_.used = add_sat(budget_.used, f.e.bytes);
            entries_.push_back(std::move(f.e));
        }
        if (size_fn) {
            budget_.cap = (*size_fn)(disk_bytes);
            if (budget_.cap < kNcxSpillMinCap) {
                budget_.cap = 0;  // keep every adopted file when the tier is disabled
                if (adopted) *adopted = entries_.size();
                return entries_.size();
            }
        }
        while (budget_.over() && !entries_.empty()) drop_locked(lru_locked());
        if (adopted) *adopted = entries_.size();
        return entries_.size();
    }

    mutable std::mutex mu_;
    NcxSpillNamespace ns_;
    NcxSpillIdentity id_{};
    NcxSpillBudget budget_{};
    std::vector<Entry> entries_;
    uint64_t next_serial_ = 1, tick_ = 0;
};

/// A single background writer.  stop() discards queued items and joins after an in-flight write finishes.
class NcxSpillWriter {
public:
    explicit NcxSpillWriter(std::function<uint64_t(const NcxParkedConv&)> write_fn)
        : write_(std::move(write_fn)), th_([this] {
              ncx_spill_lower_thread_priority();
              run();
          }) {}
    NcxSpillWriter(const NcxSpillWriter&) = delete;
    NcxSpillWriter& operator=(const NcxSpillWriter&) = delete;
    ~NcxSpillWriter() { stop(); }

    void push(std::unique_ptr<NcxParkedConv> item) {
        if (!item) return;
        std::lock_guard<std::mutex> lk(mu_);
        if (stop_) return;
        queue_.push_back(std::move(item));
        cv_.notify_all();
    }
    void wait_idle() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return (queue_.empty() && !busy_) || stop_; });
    }
    bool wait_idle_until(std::chrono::steady_clock::time_point deadline) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait_until(lk, deadline, [&] { return (queue_.empty() && !busy_) || stop_; });
        return queue_.empty() && !busy_;
    }
    size_t pending() const {
        std::lock_guard<std::mutex> lk(mu_);
        return queue_.size() + (busy_ ? 1 : 0);
    }
    void stop() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            queue_.clear();
        }
        cv_.notify_all();
        if (th_.joinable()) th_.join();
    }

private:
    void run() {
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            cv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
            if (stop_) return;
            inflight_ = std::move(queue_.front());
            queue_.pop_front();
            busy_ = true;
            cv_.notify_all();
            lk.unlock();
            try {
                (void) write_(*inflight_);
            } catch (...) {
                // A failed write is simply not retained by the cache.
            }
            lk.lock();
            inflight_.reset();
            busy_ = false;
            cv_.notify_all();
        }
    }

    std::function<uint64_t(const NcxParkedConv&)> write_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::unique_ptr<NcxParkedConv>> queue_;
    std::unique_ptr<NcxParkedConv> inflight_;
    bool busy_ = false, stop_ = false;
    std::thread th_;
};
