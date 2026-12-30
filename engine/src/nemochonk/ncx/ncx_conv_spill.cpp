// ncx_conv_spill.cpp - Pure C++20 implementation of NemoChonk (ncx) SSD conversation-cache offloading & persistence.
#include "ncx_conv_spill.hpp"

#include <algorithm>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <mutex>
#include <new>
#include <optional>
#include <random>
#include <system_error>
#include <thread>
#include <utility>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <process.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/resource.h>
#include <sys/syscall.h>
#endif
#endif

namespace fs = std::filesystem;

namespace ncx_spill {

namespace {

constexpr char kConvMagic[8] = {'N', 'C', 'X', 'C', 'O', 'N', 'V', '1'};
constexpr char kMetaMagic[8] = {'N', 'C', 'X', 'M', 'E', 'T', 'A', '1'};
constexpr size_t kIoBufBytes = 1024 * 1024;       // 1 MiB stdio buffer / streaming chunk
constexpr uint64_t kMaxMetaBytes = 64ull << 20;   // 64 MiB safety cap for .ncxmeta reads
constexpr uint64_t kMaxImgs = 16384;
constexpr uint64_t kMaxCkpts = 4096;
constexpr uint64_t kMaxTokens = uint64_t(1) << 26;  // 64M tokens

#if defined(_WIN32)
using LockHandle = HANDLE;
inline LockHandle no_lock() { return INVALID_HANDLE_VALUE; }
inline LockHandle try_lock(const fs::path& p) {
    return CreateFileW(p.wstring().c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_ALWAYS,
                       FILE_ATTRIBUTE_NORMAL, nullptr);
}
inline void unlock(LockHandle h) {
    if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
}
inline unsigned long own_pid() { return static_cast<unsigned long>(_getpid()); }
inline std::FILE* open_file(const fs::path& p, const char* mode) {
    std::wstring wmode;
    for (const char* s = mode; *s; ++s) wmode.push_back(static_cast<wchar_t>(*s));
    return _wfopen(p.wstring().c_str(), wmode.c_str());
}
inline bool atomic_replace(const fs::path& tmp, const fs::path& dst, std::string& err) {
    if (!MoveFileExW(tmp.wstring().c_str(), dst.wstring().c_str(), MOVEFILE_REPLACE_EXISTING)) {
        const DWORD code = GetLastError();
        err = "MoveFileExW failed (winerr " + std::to_string(code) + ")";
        return false;
    }
    return true;
}
#else
using LockHandle = int;
inline LockHandle no_lock() { return -1; }
inline LockHandle try_lock(const fs::path& p) {
    const int fd = ::open(p.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0) return -1;
    if (::flock(fd, LOCK_EX | LOCK_NB) != 0) {
        ::close(fd);
        return -1;
    }
    return fd;
}
inline void unlock(LockHandle fd) {
    if (fd >= 0) ::close(fd);
}
inline unsigned long own_pid() { return static_cast<unsigned long>(::getpid()); }
inline std::FILE* open_file(const fs::path& p, const char* mode) {
    return std::fopen(p.c_str(), mode);
}
inline bool atomic_replace(const fs::path& tmp, const fs::path& dst, std::string& err) {
    if (::rename(tmp.c_str(), dst.c_str()) != 0) {
        err = "rename failed: " + std::string(std::strerror(errno));
        return false;
    }
    return true;
}
#endif

inline bool is_lower_hex(const std::string& s, size_t start, size_t len) {
    if (start + len > s.size()) return false;
    for (size_t i = start; i < start + len; ++i) {
        const char c = s[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
}

// Persistent folder: `ncx-fp-<16hex>`
inline std::string persist_name(uint64_t fp) {
    char buf[40];
    std::snprintf(buf, sizeof buf, "ncx-fp-%016llx", static_cast<unsigned long long>(fp));
    return buf;
}

inline bool is_ncx_persist_name(const std::string& n) {
    return n.size() == 23 && n.compare(0, 7, "ncx-fp-") == 0 && is_lower_hex(n, 7, 16);
}

// Per-process folder: `ncx-<pid>-<16hex>`
inline bool is_ncx_namespace_name(const std::string& n) {
    if (n.size() < 22 || n.compare(0, 4, "ncx-") != 0) return false;
    const size_t dash = n.find('-', 4);
    if (dash == std::string::npos || dash == 4 || n.size() != dash + 17) return false;
    for (size_t i = 4; i < dash; ++i) {
        if (n[i] < '0' || n[i] > '9') return false;
    }
    return is_lower_hex(n, dash + 1, 16);
}

// Parse `conv-<serial>.ncxconv` or `conv-<serial>.ncxmeta`.
inline bool serial_of(const fs::path& p, uint64_t& out) {
    const std::string stem = p.stem().string();
    if (stem.size() < 6 || stem.compare(0, 5, "conv-") != 0) return false;
    uint64_t v = 0;
    for (size_t i = 5; i < stem.size(); ++i) {
        if (stem[i] < '0' || stem[i] > '9') return false;
        const uint64_t d = static_cast<uint64_t>(stem[i] - '0');
        if (v > (UINT64_MAX - d) / 10) return false;
        v = v * 10 + d;
    }
    if (v == 0) return false;
    out = v;
    return true;
}

inline fs::path meta_path_for(const fs::path& conv_path) {
    fs::path p = conv_path;
    p.replace_extension(".ncxmeta");
    return p;
}

inline bool imgs_prefix_match(const std::vector<NcxImgSig>& c_imgs,
                              const std::vector<uint64_t>& req_h,
                              const std::vector<uint64_t>& req_b) {
    if (c_imgs.size() > req_h.size() || c_imgs.size() > req_b.size()) return false;
    for (size_t i = 0; i < c_imgs.size(); ++i) {
        if (c_imgs[i].hash != req_h[i] || c_imgs[i].bytes != req_b[i]) return false;
    }
    return true;
}

inline bool imgs_match_prefix(const std::vector<NcxImgSig>& old_imgs,
                              const std::vector<NcxImgSig>& new_imgs) {
    if (old_imgs.size() > new_imgs.size()) return false;
    for (size_t i = 0; i < old_imgs.size(); ++i) {
        if (old_imgs[i].hash != new_imgs[i].hash ||
            old_imgs[i].bytes != new_imgs[i].bytes ||
            old_imgs[i].n_tokens != new_imgs[i].n_tokens) return false;
    }
    return true;
}

inline bool imgs_equal(const std::vector<NcxImgSig>& a, const std::vector<NcxImgSig>& b) {
    return a.size() == b.size() && imgs_match_prefix(a, b);
}

struct FileGuard {
    std::FILE* fp = nullptr;
    ~FileGuard() {
        if (fp) std::fclose(fp);
    }
    int close() {
        if (!fp) return 0;
        const int rc = std::fclose(fp);
        fp = nullptr;
        return rc;
    }
};

struct StreamWriter {
    std::FILE* fp = nullptr;
    Hash64 hasher;
    uint64_t bytes = 0;
    bool ok = true;

    bool write(const void* data, size_t n) {
        if (!ok) return false;
        if (n == 0) return true;
        const uint8_t* p = static_cast<const uint8_t*>(data);
        size_t left = n;
        while (left > 0) {
            const size_t chunk = std::min(left, kIoBufBytes);
            if (std::fwrite(p, 1, chunk, fp) != chunk) {
                ok = false;
                return false;
            }
            hasher.update(p, chunk);
            bytes += chunk;
            p += chunk;
            left -= chunk;
        }
        return true;
    }
    template <class T>
    bool pod(const T& v) {
        return write(&v, sizeof v);
    }
    bool raw_nohash(const void* data, size_t n) {
        if (!ok) return false;
        if (std::fwrite(data, 1, n, fp) != n) {
            ok = false;
            return false;
        }
        bytes += n;
        return true;
    }
};

struct StreamReader {
    std::FILE* fp = nullptr;
    Hash64 hasher;
    uint64_t bytes = 0;
    bool ok = true;

    bool read(void* data, size_t n) {
        if (!ok) return false;
        if (n == 0) return true;
        uint8_t* p = static_cast<uint8_t*>(data);
        size_t left = n;
        while (left > 0) {
            const size_t chunk = std::min(left, kIoBufBytes);
            if (std::fread(p, 1, chunk, fp) != chunk) {
                ok = false;
                return false;
            }
            hasher.update(p, chunk);
            bytes += chunk;
            p += chunk;
            left -= chunk;
        }
        return true;
    }
    template <class T>
    bool pod(T& v) {
        return read(&v, sizeof v);
    }
    bool raw_nohash(void* data, size_t n) {
        if (!ok) return false;
        if (std::fread(data, 1, n, fp) != n) {
            ok = false;
            return false;
        }
        bytes += n;
        return true;
    }
};

inline bool write_img(StreamWriter& w, const NcxImgSig& im) {
    const int32_t pad = 0;
    return w.pod(im.hash) && w.pod(im.bytes) && w.pod(im.n_tokens) && w.pod(pad);
}

inline bool read_img(StreamReader& r, NcxImgSig& im) {
    int32_t pad = 0;
    return r.pod(im.hash) && r.pod(im.bytes) && r.pod(im.n_tokens) && r.pod(pad);
}

inline bool write_conv_file(const fs::path& final_path, const NcxParkedConv& conv, const Identity& id,
                            uint64_t& written_bytes_out, std::string& err) {
    fs::path tmp_path = final_path;
    tmp_path += ".tmp";

    std::vector<char> io_buf;
    try {
        io_buf.resize(kIoBufBytes);
    } catch (const std::bad_alloc&) {}

    FileGuard fg;
    fg.fp = open_file(tmp_path, "wb");
    if (!fg.fp) {
        err = "cannot open temp file for write: " + tmp_path.string();
        return false;
    }
    if (!io_buf.empty()) (void)std::setvbuf(fg.fp, io_buf.data(), _IOFBF, io_buf.size());

    StreamWriter w;
    w.fp = fg.fp;
    w.hasher.reset();

    const uint32_t ver = kFormatVersion;
    const uint32_t reserved = 0;
    const int32_t saved_len = conv.saved_len;
    const int32_t prompt_len = conv.prompt_len;
    const int32_t mtp_mpos = conv.mtp_mpos;
    const int32_t mtp_mpos_lo = conv.mtp_mpos_lo;
    const int32_t mtp_ring_max = conv.mtp_ring_max;
    const int32_t mtp_w = conv.mtp_w;
    const uint64_t n_toks = conv.toks.size();
    const uint64_t n_imgs = conv.imgs.size();
    const uint64_t n_ckpts = conv.ckpts.size();
    const uint64_t dsa_kv_bytes = conv.dsa_kv.size();
    const uint64_t mtp_ring_bytes = conv.mtp_ring.size();

    bool ok = w.write(kConvMagic, 8) && w.pod(ver) && w.pod(reserved) &&
              w.pod(id.model) && w.pod(id.config) &&
              w.pod(saved_len) && w.pod(prompt_len) &&
              w.pod(mtp_mpos) && w.pod(mtp_mpos_lo) && w.pod(mtp_ring_max) && w.pod(mtp_w) &&
              w.pod(n_toks) && w.pod(n_imgs) && w.pod(n_ckpts) &&
              w.pod(dsa_kv_bytes) && w.pod(mtp_ring_bytes);

    if (ok && n_toks > 0) ok = w.write(conv.toks.data(), static_cast<size_t>(n_toks) * sizeof(int32_t));
    for (uint64_t i = 0; ok && i < n_imgs; ++i) ok = write_img(w, conv.imgs[static_cast<size_t>(i)]);
    for (uint64_t i = 0; ok && i < n_ckpts; ++i) {
        const NcxCkpt& ck = conv.ckpts[static_cast<size_t>(i)];
        const uint64_t ck_nt = ck.toks.size();
        const uint64_t ck_ni = ck.imgs.size();
        const uint64_t ck_bb = ck.blob.size();
        const uint64_t ck_hp = ck.hprev.size();
        const uint8_t ck_mtp = ck.mtp_ok ? 1 : 0;
        const uint8_t ck_pad[7] = {};
        ok = w.pod(ck_nt) && w.pod(ck_ni) && w.pod(ck_bb) && w.pod(ck_hp) &&
             w.pod(ck_mtp) && w.write(ck_pad, sizeof ck_pad);
        if (ok && ck_nt > 0) ok = w.write(ck.toks.data(), static_cast<size_t>(ck_nt) * sizeof(int32_t));
        for (uint64_t j = 0; ok && j < ck_ni; ++j) ok = write_img(w, ck.imgs[static_cast<size_t>(j)]);
        if (ok && ck_bb > 0) ok = w.write(ck.blob.data(), static_cast<size_t>(ck_bb));
        if (ok && ck_hp > 0) ok = w.write(ck.hprev.data(), static_cast<size_t>(ck_hp) * sizeof(uint16_t));
    }
    if (ok && dsa_kv_bytes > 0) ok = w.write(conv.dsa_kv.data(), static_cast<size_t>(dsa_kv_bytes));
    if (ok && mtp_ring_bytes > 0) ok = w.write(conv.mtp_ring.data(), static_cast<size_t>(mtp_ring_bytes));

    const uint64_t payload_hash = w.hasher.finish();
    const uint64_t total_size = w.bytes + 16;
    if (ok) ok = w.raw_nohash(&payload_hash, sizeof payload_hash) && w.raw_nohash(&total_size, sizeof total_size);

    if (ok && std::fflush(fg.fp) != 0) ok = false;
    if (fg.close() != 0) ok = false;

    if (!ok) {
        std::error_code ec;
        fs::remove(tmp_path, ec);
        err = "write failed (disk full?)";
        return false;
    }
    if (!atomic_replace(tmp_path, final_path, err)) {
        std::error_code ec;
        fs::remove(tmp_path, ec);
        return false;
    }
    written_bytes_out = total_size;
    return true;
}

inline bool read_conv_file(const fs::path& path, const Identity& id, NcxParkedConv& out,
                           uint64_t& read_bytes_out, bool& ram_short, std::string& err) {
    ram_short = false;
    std::error_code ec;
    const uint64_t file_sz = fs::file_size(path, ec);
    if (ec || file_sz < 8 + 4 + 4 + 16 + 24 + 40 + 16) {
        err = "missing or truncated spill file";
        return false;
    }

    std::vector<char> io_buf;
    try {
        io_buf.resize(kIoBufBytes);
    } catch (const std::bad_alloc&) {}

    FileGuard fg;
    fg.fp = open_file(path, "rb");
    if (!fg.fp) {
        err = "cannot open spill file for read";
        return false;
    }
    if (!io_buf.empty()) (void)std::setvbuf(fg.fp, io_buf.data(), _IOFBF, io_buf.size());

    StreamReader r;
    r.fp = fg.fp;
    r.hasher.reset();

    char magic[8] = {};
    uint32_t ver = 0, reserved = 0;
    uint64_t model_fp = 0, config_fp = 0;
    int32_t saved_len = 0, prompt_len = 0, mtp_mpos = 0, mtp_mpos_lo = 0, mtp_ring_max = 0, mtp_w = 0;
    uint64_t n_toks = 0, n_imgs = 0, n_ckpts = 0, dsa_kv_bytes = 0, mtp_ring_bytes = 0;

    if (!r.read(magic, 8) || std::memcmp(magic, kConvMagic, 8) != 0 ||
        !r.pod(ver) || ver != kFormatVersion || !r.pod(reserved) ||
        !r.pod(model_fp) || !r.pod(config_fp) ||
        !r.pod(saved_len) || !r.pod(prompt_len) ||
        !r.pod(mtp_mpos) || !r.pod(mtp_mpos_lo) || !r.pod(mtp_ring_max) || !r.pod(mtp_w) ||
        !r.pod(n_toks) || !r.pod(n_imgs) || !r.pod(n_ckpts) ||
        !r.pod(dsa_kv_bytes) || !r.pod(mtp_ring_bytes)) {
        err = "corrupt spill file header";
        return false;
    }
    if (model_fp != id.model || config_fp != id.config) {
        err = "spill file identity mismatch";
        return false;
    }
    if (n_toks > kMaxTokens || n_imgs > kMaxImgs || n_ckpts > kMaxCkpts) {
        err = "spill file header counts out of range";
        return false;
    }
    if (dsa_kv_bytes > file_sz || mtp_ring_bytes > file_sz || n_toks > file_sz / sizeof(int32_t)) {
        err = "spill file payload exceeds file size";
        return false;
    }

    NcxParkedConv tmp;
    tmp.saved_len = saved_len;
    tmp.prompt_len = prompt_len;
    tmp.mtp_mpos = mtp_mpos;
    tmp.mtp_mpos_lo = mtp_mpos_lo;
    tmp.mtp_ring_max = mtp_ring_max;
    tmp.mtp_w = mtp_w;

    try {
        tmp.toks.resize(static_cast<size_t>(n_toks));
        if (n_toks > 0 && !r.read(tmp.toks.data(), static_cast<size_t>(n_toks) * sizeof(int32_t))) {
            err = "truncated tokens in spill file";
            return false;
        }
        tmp.imgs.resize(static_cast<size_t>(n_imgs));
        for (uint64_t i = 0; i < n_imgs; ++i) {
            if (!read_img(r, tmp.imgs[static_cast<size_t>(i)])) {
                err = "truncated images in spill file";
                return false;
            }
        }
        tmp.ckpts.resize(static_cast<size_t>(n_ckpts));
        for (uint64_t i = 0; i < n_ckpts; ++i) {
            NcxCkpt& ck = tmp.ckpts[static_cast<size_t>(i)];
            uint64_t ck_nt = 0, ck_ni = 0, ck_bb = 0, ck_hp = 0;
            uint8_t ck_mtp = 0, ck_pad[7] = {};
            if (!r.pod(ck_nt) || !r.pod(ck_ni) || !r.pod(ck_bb) || !r.pod(ck_hp) ||
                !r.pod(ck_mtp) || !r.read(ck_pad, sizeof ck_pad)) {
                err = "truncated checkpoint header in spill file";
                return false;
            }
            if (ck_nt > kMaxTokens || ck_ni > kMaxImgs || ck_nt > file_sz / sizeof(int32_t) ||
                ck_bb > file_sz || ck_hp > file_sz / sizeof(uint16_t)) {
                err = "checkpoint size exceeds file size";
                return false;
            }
            ck.mtp_ok = ck_mtp != 0;
            ck.toks.resize(static_cast<size_t>(ck_nt));
            if (ck_nt > 0 && !r.read(ck.toks.data(), static_cast<size_t>(ck_nt) * sizeof(int32_t))) {
                err = "truncated checkpoint tokens in spill file";
                return false;
            }
            ck.imgs.resize(static_cast<size_t>(ck_ni));
            for (uint64_t j = 0; j < ck_ni; ++j) {
                if (!read_img(r, ck.imgs[static_cast<size_t>(j)])) {
                    err = "truncated checkpoint images in spill file";
                    return false;
                }
            }
            ck.blob.resize(static_cast<size_t>(ck_bb));
            if (ck_bb > 0 && !r.read(ck.blob.data(), static_cast<size_t>(ck_bb))) {
                err = "truncated checkpoint blob in spill file";
                return false;
            }
            ck.hprev.resize(static_cast<size_t>(ck_hp));
            if (ck_hp > 0 && !r.read(ck.hprev.data(), static_cast<size_t>(ck_hp) * sizeof(uint16_t))) {
                err = "truncated checkpoint hprev in spill file";
                return false;
            }
        }
        tmp.dsa_kv.resize(static_cast<size_t>(dsa_kv_bytes));
        if (dsa_kv_bytes > 0 && !r.read(tmp.dsa_kv.data(), static_cast<size_t>(dsa_kv_bytes))) {
            err = "truncated dsa_kv in spill file";
            return false;
        }
        tmp.mtp_ring.resize(static_cast<size_t>(mtp_ring_bytes));
        if (mtp_ring_bytes > 0 && !r.read(tmp.mtp_ring.data(), static_cast<size_t>(mtp_ring_bytes))) {
            err = "truncated mtp_ring in spill file";
            return false;
        }
    } catch (const std::bad_alloc&) {
        ram_short = true;
        err = "out of RAM reading spill file";
        return false;
    }

    const uint64_t expected_hash = r.hasher.finish();
    uint64_t stored_hash = 0, stored_size = 0;
    if (!r.raw_nohash(&stored_hash, sizeof stored_hash) || !r.raw_nohash(&stored_size, sizeof stored_size)) {
        err = "truncated spill file trailer";
        return false;
    }
    if (r.bytes != file_sz || stored_size != file_sz) {
        err = "spill file size mismatch";
        return false;
    }
    if (stored_hash != expected_hash) {
        err = "spill file integrity hash mismatch";
        return false;
    }

    read_bytes_out = r.bytes;
    out = std::move(tmp);
    return true;
}

struct MetaData {
    Identity id;
    uint64_t conv_bytes = 0;
    int32_t saved_len = 0;
    int32_t prompt_len = 0;
    std::vector<NcxImgSig> imgs;
    std::vector<int> toks;
    std::vector<CkptStub> ckpts;
};

inline bool write_meta_file(const fs::path& conv_path, const MetaData& m, uint64_t& meta_bytes_out, std::string& err) {
    const fs::path final_path = meta_path_for(conv_path);
    fs::path tmp_path = final_path;
    tmp_path += ".tmp";

    FileGuard fg;
    fg.fp = open_file(tmp_path, "wb");
    if (!fg.fp) {
        err = "cannot open meta temp file";
        return false;
    }

    StreamWriter w;
    w.fp = fg.fp;
    w.hasher.reset();

    const uint32_t ver = kFormatVersion;
    const uint32_t reserved = 0;
    const uint64_t n_imgs = m.imgs.size();
    const uint64_t n_toks = m.toks.size();
    const uint64_t n_ckpts = m.ckpts.size();

    bool ok = w.write(kMetaMagic, 8) && w.pod(ver) && w.pod(reserved) &&
              w.pod(m.id.model) && w.pod(m.id.config) && w.pod(m.conv_bytes) &&
              w.pod(m.saved_len) && w.pod(m.prompt_len) &&
              w.pod(n_imgs);
    for (uint64_t i = 0; ok && i < n_imgs; ++i) ok = write_img(w, m.imgs[static_cast<size_t>(i)]);
    ok = ok && w.pod(n_toks);
    if (ok && n_toks > 0) ok = w.write(m.toks.data(), static_cast<size_t>(n_toks) * sizeof(int32_t));
    ok = ok && w.pod(n_ckpts);
    for (uint64_t i = 0; ok && i < n_ckpts; ++i) {
        const CkptStub& c = m.ckpts[static_cast<size_t>(i)];
        const uint64_t cn = c.n_toks;
        const uint64_t ci = c.imgs.size();
        const uint8_t cm = c.mtp_ok ? 1 : 0;
        const uint8_t is_prefix = c.own_toks.empty() ? 1 : 0;
        const uint8_t pad[6] = {};
        ok = w.pod(cn) && w.pod(ci) && w.pod(cm) && w.pod(is_prefix) && w.write(pad, sizeof pad);
        for (uint64_t j = 0; ok && j < ci; ++j) ok = write_img(w, c.imgs[static_cast<size_t>(j)]);
        if (ok && !is_prefix && cn > 0) ok = w.write(c.own_toks.data(), static_cast<size_t>(cn) * sizeof(int32_t));
    }

    const uint64_t h = w.hasher.finish();
    if (ok) ok = w.raw_nohash(&h, sizeof h);
    if (ok && std::fflush(fg.fp) != 0) ok = false;
    if (fg.close() != 0) ok = false;

    if (!ok) {
        std::error_code ec;
        fs::remove(tmp_path, ec);
        err = "meta write failed";
        return false;
    }
    if (!atomic_replace(tmp_path, final_path, err)) {
        std::error_code ec;
        fs::remove(tmp_path, ec);
        return false;
    }
    meta_bytes_out = w.bytes;
    return true;
}

inline bool read_meta_file(const fs::path& meta_path, MetaData& out, uint64_t& meta_bytes_out) {
    std::error_code ec;
    const uint64_t file_sz = fs::file_size(meta_path, ec);
    if (ec || file_sz == 0 || file_sz > kMaxMetaBytes) return false;

    FileGuard fg;
    fg.fp = open_file(meta_path, "rb");
    if (!fg.fp) return false;

    StreamReader r;
    r.fp = fg.fp;
    r.hasher.reset();

    char magic[8] = {};
    uint32_t ver = 0, reserved = 0;
    uint64_t n_imgs = 0, n_toks = 0, n_ckpts = 0;
    MetaData m;
    if (!r.read(magic, 8) || std::memcmp(magic, kMetaMagic, 8) != 0 ||
        !r.pod(ver) || ver != kFormatVersion || !r.pod(reserved) ||
        !r.pod(m.id.model) || !r.pod(m.id.config) || !r.pod(m.conv_bytes) ||
        !r.pod(m.saved_len) || !r.pod(m.prompt_len) ||
        !r.pod(n_imgs) || n_imgs > kMaxImgs) {
        return false;
    }
    m.imgs.resize(static_cast<size_t>(n_imgs));
    for (uint64_t i = 0; i < n_imgs; ++i) {
        if (!read_img(r, m.imgs[static_cast<size_t>(i)])) return false;
    }
    if (!r.pod(n_toks) || n_toks > kMaxTokens || n_toks > file_sz / sizeof(int32_t)) return false;
    m.toks.resize(static_cast<size_t>(n_toks));
    if (n_toks > 0 && !r.read(m.toks.data(), static_cast<size_t>(n_toks) * sizeof(int32_t))) return false;
    if (!r.pod(n_ckpts) || n_ckpts > kMaxCkpts) return false;
    m.ckpts.resize(static_cast<size_t>(n_ckpts));
    for (uint64_t i = 0; i < n_ckpts; ++i) {
        CkptStub& c = m.ckpts[static_cast<size_t>(i)];
        uint64_t cn = 0, ci = 0;
        uint8_t cm = 0, is_prefix = 0, pad[6] = {};
        if (!r.pod(cn) || !r.pod(ci) || !r.pod(cm) || !r.pod(is_prefix) || !r.read(pad, sizeof pad)) return false;
        if (cn > kMaxTokens || ci > kMaxImgs) return false;
        c.n_toks = static_cast<size_t>(cn);
        c.mtp_ok = cm != 0;
        c.imgs.resize(static_cast<size_t>(ci));
        for (uint64_t j = 0; j < ci; ++j) {
            if (!read_img(r, c.imgs[static_cast<size_t>(j)])) return false;
        }
        if (is_prefix) {
            if (cn > n_toks) return false;
        } else {
            if (cn > file_sz / sizeof(int32_t)) return false;
            c.own_toks.resize(static_cast<size_t>(cn));
            if (cn > 0 && !r.read(c.own_toks.data(), static_cast<size_t>(cn) * sizeof(int32_t))) return false;
        }
    }
    const uint64_t expected_hash = r.hasher.finish();
    uint64_t stored_hash = 0;
    if (!r.raw_nohash(&stored_hash, sizeof stored_hash)) return false;
    if (r.bytes != file_sz || stored_hash != expected_hash) return false;

    meta_bytes_out = file_sz;
    out = std::move(m);
    return true;
}

inline std::vector<CkptStub> make_ckpt_stubs(const NcxParkedConv& conv) {
    std::vector<CkptStub> stubs;
    stubs.reserve(conv.ckpts.size());
    for (const auto& ck : conv.ckpts) {
        CkptStub s;
        s.n_toks = ck.toks.size();
        s.imgs = ck.imgs;
        s.mtp_ok = ck.mtp_ok;
        const bool is_prefix = ck.toks.size() <= conv.toks.size() &&
                               std::equal(ck.toks.begin(), ck.toks.end(), conv.toks.begin());
        if (!is_prefix) s.own_toks = ck.toks;
        stubs.push_back(std::move(s));
    }
    return stubs;
}

}  // namespace

// ---- public helpers ----

uint64_t default_budget(uint64_t free_bytes, uint64_t floor_bytes) {
    if (free_bytes <= floor_bytes) return 0;
    uint64_t b = free_bytes / 4;
    if (b > kMaxAutoCapBytes) b = kMaxAutoCapBytes;
    if (b > free_bytes - floor_bytes) b = free_bytes - floor_bytes;
    return b;
}

uint64_t start_cap(uint64_t free_bytes, int64_t flag_mib, uint64_t floor_bytes) {
    if (flag_mib == 0) return 0;
    if (flag_mib > 0) {
        const uint64_t avail_above_floor = free_bytes > floor_bytes ? free_bytes - floor_bytes : 0;
        return std::min<uint64_t>(static_cast<uint64_t>(flag_mib) << 20, avail_above_floor);
    }
    return default_budget(free_bytes, floor_bytes);
}

bool free_disk_bytes(const std::string& dir, uint64_t& avail_out, std::string& err) {
    std::error_code ec;
    fs::create_directories(dir, ec);
    if (ec || !fs::is_directory(dir, ec) || fs::is_symlink(dir, ec)) {
        err = "cannot create/access spill dir " + dir + (ec ? ": " + ec.message() : "");
        return false;
    }
    const fs::space_info sp = fs::space(dir, ec);
    if (ec) {
        err = "cannot query free space for " + dir + ": " + ec.message();
        return false;
    }
    avail_out = static_cast<uint64_t>(sp.available);
    return true;
}

void Hash64::reset(uint64_t seed) {
    h = seed;
    total = 0;
    tail_len = 0;
    std::memset(tail, 0, sizeof tail);
}

void Hash64::update(const void* data, size_t n) {
    if (n == 0) return;
    const uint8_t* p = static_cast<const uint8_t*>(data);
    total += n;
    auto mix_word = [&](uint64_t w) {
        h ^= w * 0x9E3779B185EBCA87ull;
        h = (h << 31) | (h >> 33);
        h *= 0xC2B2AE3D27D4EB4Full;
    };
    if (tail_len > 0) {
        const size_t take = std::min(8 - tail_len, n);
        std::memcpy(tail + tail_len, p, take);
        tail_len += take;
        p += take;
        n -= take;
        if (tail_len == 8) {
            uint64_t w = 0;
            std::memcpy(&w, tail, 8);
            mix_word(w);
            tail_len = 0;
        }
    }
    while (n >= 8) {
        uint64_t w = 0;
        std::memcpy(&w, p, 8);
        mix_word(w);
        p += 8;
        n -= 8;
    }
    if (n > 0) {
        std::memcpy(tail, p, n);
        tail_len = n;
    }
}

uint64_t Hash64::finish() const {
    uint64_t r = h ^ (total * 0xC2B2AE3D27D4EB4Full);
    uint64_t t = 0;
    for (size_t k = 0; k < tail_len; ++k) {
        t |= static_cast<uint64_t>(tail[k]) << (8 * k);
    }
    r ^= t * 0x165667B19E3779F9ull;
    r ^= r >> 29;
    r *= 0xBF58476D1CE4E5B9ull;
    r ^= r >> 32;
    return r;
}

bool fingerprint_file(const std::string& path, bool is_gguf, uint64_t& fp_out, std::string& err) {
    const fs::path p(path);
    std::error_code ec;
    const uint64_t sz = fs::file_size(p, ec);
    if (ec) {
        err = "cannot stat model file " + path + ": " + ec.message();
        return false;
    }
    FileGuard fg;
    fg.fp = open_file(p, "rb");
    if (!fg.fp) {
        err = "cannot open model file " + path;
        return false;
    }

    Hash64 hasher;
    hasher.reset(0x517CC1B727220A95ull);
    hasher.update(&sz, sizeof sz);
    const uint8_t gguf_flag = is_gguf ? 1 : 0;
    hasher.update(&gguf_flag, 1);

    constexpr uint64_t kSample = 65536;
    std::vector<uint8_t> buf(static_cast<size_t>(std::min<uint64_t>(sz, kSample)));
    auto read_at = [&](uint64_t off, uint64_t len) -> bool {
        if (len == 0) return true;
        hasher.update(&off, sizeof off);
#if defined(_WIN32)
        if (_fseeki64(fg.fp, static_cast<__int64>(off), SEEK_SET) != 0) return false;
#else
        if (::fseeko(fg.fp, static_cast<off_t>(off), SEEK_SET) != 0) return false;
#endif
        if (std::fread(buf.data(), 1, static_cast<size_t>(len), fg.fp) != static_cast<size_t>(len)) return false;
        hasher.update(buf.data(), static_cast<size_t>(len));
        return true;
    };

    if (sz > 0) {
        const uint64_t n = std::min<uint64_t>(sz, kSample);
        if (!read_at(0, n)) {
            err = "cannot read start of model file " + path;
            return false;
        }
        if (sz > kSample) {
            const uint64_t mid = (sz - n) / 2;
            if (!read_at(mid, n)) {
                err = "cannot read middle of model file " + path;
                return false;
            }
            const uint64_t end = sz - n;
            if (!read_at(end, n)) {
                err = "cannot read end of model file " + path;
                return false;
            }
        }
    }

    fp_out = hasher.finish();
    return true;
}

uint64_t fingerprint_config(const ConfigParams& cfg) {
    Hash64 hasher;
    hasher.reset(0xD6E8FEB86659FD93ull);
    const uint32_t v = cfg.format_version;
    const int32_t fields[] = {
        cfg.kv_type, cfg.att_hd, cfg.idx_hd,
        cfg.gdp_heads, cfg.gdp_v, cfg.gdp_qk,
        cfg.dq, cfg.dk, cfg.dv, cfg.hidden,
        cfg.n_dsa_layers, cfg.n_gdp_layers,
        cfg.mtp_loaded ? 1 : 0,
        cfg.mtp_loaded ? cfg.mtp_window : 0
    };
    hasher.update(&v, sizeof v);
    hasher.update(fields, sizeof fields);
    return hasher.finish();
}

uint64_t snapshot_key(const std::vector<int>& toks, const std::vector<NcxImgSig>& imgs) {
    Hash64 hasher;
    hasher.reset(0xA0761D6478BD642Full);
    const uint64_t nt = toks.size();
    hasher.update(&nt, sizeof nt);
    if (nt > 0) hasher.update(toks.data(), static_cast<size_t>(nt) * sizeof(int));
    const uint64_t ni = imgs.size();
    hasher.update(&ni, sizeof ni);
    for (const auto& im : imgs) {
        hasher.update(&im.hash, sizeof im.hash);
        hasher.update(&im.bytes, sizeof im.bytes);
        hasher.update(&im.n_tokens, sizeof im.n_tokens);
    }
    return hasher.finish();
}

void lower_thread_priority() {
#if defined(_WIN32)
    (void)SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#elif defined(__linux__)
    const long tid = ::syscall(SYS_gettid);
    (void)::setpriority(PRIO_PROCESS, static_cast<id_t>(tid), 10);
    constexpr int kWhoProcess = 1, kClassBestEffort = 2, kLowest = 7, kClassShift = 13;
    (void)::syscall(SYS_ioprio_set, kWhoProcess, static_cast<int>(tid), (kClassBestEffort << kClassShift) | kLowest);
#endif
}

// ---- ConvSpill::Impl ----

struct ConvSpill::Impl {
    struct Entry {
        uint64_t serial = 0;
        fs::path file;
        uint64_t bytes = 0;       // .ncxconv bytes
        uint64_t meta_bytes = 0;  // .ncxmeta bytes (0 in non-persistent mode)
        int32_t saved_len = 0;
        int32_t prompt_len = 0;
        uint64_t used = 0;
        std::vector<int> toks;
        std::vector<NcxImgSig> imgs;
        std::vector<CkptStub> ckpts;
    };

    mutable std::mutex mu;
    fs::path root;
    fs::path dir;
    LockHandle lock = no_lock();
    bool persistent = false;
    Budget budget;
    std::vector<Entry> entries;
    uint64_t next_serial = 1;
    uint64_t tick = 0;

    bool enabled_locked() const { return !dir.empty() && budget.cap > 0; }

    size_t index_locked(uint64_t serial) const {
        for (size_t i = 0; i < entries.size(); ++i) {
            if (entries[i].serial == serial) return i;
        }
        return SIZE_MAX;
    }

    bool reserve_locked(uint64_t n) {
        if (n > budget.cap || budget.used + budget.reserved > budget.cap - n) return false;
        budget.reserved += n;
        return true;
    }

    void finish_reserve_locked(uint64_t reserved_n, uint64_t written) {
        budget.reserved -= reserved_n < budget.reserved ? reserved_n : budget.reserved;
        budget.used += written;
    }

    bool over_locked() const { return budget.used + budget.reserved > budget.cap; }

    size_t lru_locked() const {
        size_t victim = SIZE_MAX;
        for (size_t i = 0; i < entries.size(); ++i) {
            if (victim == SIZE_MAX || entries[i].used < entries[victim].used) victim = i;
        }
        return victim;
    }

    static bool is_superseded(const Entry& e, const std::vector<int>& new_toks,
                              const std::vector<NcxImgSig>& new_imgs) {
        const size_t new_len = new_toks.size();
        const size_t old_len = e.toks.size();
        if (old_len == 0 || new_len == 0) return false;
        const bool strict_full = old_len < new_len &&
                                 std::equal(e.toks.begin(), e.toks.end(), new_toks.begin());
        const size_t plen = e.prompt_len > 0 ? static_cast<size_t>(e.prompt_len) : 0;
        const bool strict_prompt = plen > 0 && plen < new_len && plen <= old_len &&
                                   std::equal(e.toks.begin(), e.toks.begin() + static_cast<std::ptrdiff_t>(plen),
                                              new_toks.begin());
        return (strict_full || strict_prompt) && imgs_match_prefix(e.imgs, new_imgs);
    }

    static bool same_live(const Entry& e, const std::vector<int>& toks, const std::vector<NcxImgSig>& imgs) {
        return e.toks == toks && imgs_equal(e.imgs, imgs);
    }

    void drop_locked(size_t i) {
        std::error_code ec;
        if (persistent) fs::remove(meta_path_for(entries[i].file), ec);
        fs::remove(entries[i].file, ec);
        const uint64_t b = entries[i].bytes;
        budget.used -= b < budget.used ? b : budget.used;
        entries.erase(entries.begin() + static_cast<std::ptrdiff_t>(i));
    }

    void close_ns_locked() {
        if (dir.empty()) return;
        unlock(lock);
        lock = no_lock();
        if (!persistent) {
            std::error_code ec;
            fs::remove_all(dir, ec);
        }
        persistent = false;
        dir.clear();
        root.clear();
    }

    bool open_ns_locked(const fs::path& root_p, const uint64_t* persist_fp, std::string& err, size_t* cleaned_out) {
        close_ns_locked();
        std::error_code ec;
        fs::create_directories(root_p, ec);
        if (ec || !fs::is_directory(root_p, ec) || fs::is_symlink(root_p, ec)) {
            err = "spill folder " + root_p.string() + " cannot be used" + (ec ? ": " + ec.message() : "");
            return false;
        }
        const size_t n = ConvSpill::clean_dead(root_p.string(), persist_fp != nullptr, persist_fp ? *persist_fp : 0);
        if (cleaned_out) *cleaned_out = n;

        if (persist_fp) {
            const fs::path pdir = root_p / persist_name(*persist_fp);
            std::error_code e2;
            if (!fs::is_symlink(pdir, e2) && (fs::is_directory(pdir, e2) || fs::create_directory(pdir, e2))) {
                const LockHandle h = try_lock(pdir / ".lock");
                if (h != no_lock()) {
                    lock = h;
                    root = root_p;
                    dir = pdir;
                    persistent = true;
                    return true;
                }
            }
        }

        std::random_device rd;
        char name[64];
        std::snprintf(name, sizeof name, "ncx-%lu-%08x%08x", own_pid(),
                      static_cast<unsigned>(rd()), static_cast<unsigned>(rd()));
        const fs::path pdir = root_p / name;
        if (!fs::create_directory(pdir, ec) || ec) {
            err = "spill folder " + pdir.string() + " cannot be created" + (ec ? ": " + ec.message() : "");
            return false;
        }
        lock = try_lock(pdir / ".lock");
        if (lock == no_lock()) {
            fs::remove_all(pdir, ec);
            err = "spill folder " + pdir.string() + ": lock cannot be acquired";
            return false;
        }
        root = root_p;
        dir = pdir;
        persistent = false;
        return true;
    }

    uint64_t disk_bytes_locked() const {
        uint64_t total = 0;
        for (const auto& e : entries) total += e.bytes + e.meta_bytes;
        return total;
    }

    size_t adopt_locked(const Identity& id, const fs::path& scan_dir, bool readonly_probe,
                        const std::function<uint64_t(uint64_t)>* size_fn) {
        struct Found {
            Entry entry;
            fs::file_time_type mtime;
        };
        std::vector<Found> found;
        std::vector<uint64_t> seen;
        std::error_code ec;
        std::vector<fs::path> all;
        for (fs::directory_iterator it(scan_dir, ec), end; !ec && it != end; it.increment(ec)) {
            all.push_back(it->path());
        }
        for (const auto& p : all) {
            if (p.extension() != ".ncxmeta") continue;
            uint64_t serial = 0;
            std::error_code e2;
            const fs::path conv_p = fs::path(p).replace_extension(".ncxconv");
            bool good = serial_of(p, serial) && fs::is_regular_file(p, e2) && !e2 &&
                        fs::is_regular_file(conv_p, e2) && !e2;
            Found f;
            if (good) {
                MetaData m;
                uint64_t meta_sz = 0;
                good = read_meta_file(p, m, meta_sz);
                if (good) {
                    const uint64_t conv_sz = fs::file_size(conv_p, e2);
                    good = !e2 && m.id.model == id.model && m.id.config == id.config && conv_sz == m.conv_bytes;
                }
                if (good) {
                    f.mtime = fs::last_write_time(p, e2);
                    good = !e2;
                }
                if (good) {
                    f.entry.serial = serial;
                    f.entry.file = conv_p;
                    f.entry.bytes = m.conv_bytes;
                    f.entry.meta_bytes = meta_sz;
                    f.entry.saved_len = m.saved_len;
                    f.entry.prompt_len = m.prompt_len;
                    f.entry.toks = std::move(m.toks);
                    f.entry.imgs = std::move(m.imgs);
                    f.entry.ckpts = std::move(m.ckpts);
                }
            }
            if (good) {
                seen.push_back(serial);
                found.push_back(std::move(f));
            } else if (!readonly_probe) {
                fs::remove(p, e2);
                fs::remove(conv_p, e2);
            }
        }
        if (!readonly_probe) {
            for (const auto& p : all) {
                if (p.filename() == ".lock") continue;
                uint64_t serial = 0;
                const bool is_ours = (p.extension() == ".ncxmeta" || p.extension() == ".ncxconv") &&
                                     serial_of(p, serial) &&
                                     std::find(seen.begin(), seen.end(), serial) != seen.end();
                if (!is_ours) {
                    std::error_code e2;
                    fs::remove_all(p, e2);
                }
            }
        }
        std::sort(found.begin(), found.end(), [](const Found& a, const Found& b) {
            return a.mtime != b.mtime ? a.mtime < b.mtime : a.entry.serial < b.entry.serial;
        });
        for (auto& f : found) {
            f.entry.used = ++tick;
            if (f.entry.serial >= next_serial) next_serial = f.entry.serial + 1;
            budget.used += f.entry.bytes;
            entries.push_back(std::move(f.entry));
        }
        if (readonly_probe) return entries.size();
        if (size_fn) {
            budget.cap = (*size_fn)(disk_bytes_locked());
            if (budget.cap < kMinCapBytes) {
                budget.cap = 0;
                return entries.size();
            }
        }
        while (over_locked() && !entries.empty()) {
            const size_t victim = lru_locked();
            if (victim == SIZE_MAX) break;
            drop_locked(victim);
        }
        return entries.size();
    }
};

// ---- ConvSpill ----

ConvSpill::ConvSpill() : impl_(std::make_unique<Impl>()) {}
ConvSpill::~ConvSpill() { close(); }

uint64_t ConvSpill::open(const std::string& root, uint64_t avail_bytes, int64_t flag_mib, uint64_t floor_bytes,
                         const Identity* persist_id, std::string& why, size_t* cleaned_out, size_t* adopted_out) {
    if (cleaned_out) *cleaned_out = 0;
    if (adopted_out) *adopted_out = 0;
    if (flag_mib == 0) {
        why = "disabled (--conversation-spill-mib 0)";
        return 0;
    }
    const uint64_t retained = persist_id ? retained_bytes(root, *persist_id) : 0;
    const uint64_t cap_est = start_cap(avail_bytes + retained, flag_mib, floor_bytes);
    if (cap_est < kMinCapBytes) {
        why = retained ? "disk space below minimum (also counting " + std::to_string(retained >> 20) + " MiB retained)"
                       : "disk space below minimum";
        return 0;
    }

    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->entries.clear();
    impl_->budget = Budget{start_cap(avail_bytes, flag_mib, floor_bytes), 0, 0};
    impl_->tick = 0;
    impl_->next_serial = 1;

    if (!impl_->open_ns_locked(fs::path(root), persist_id ? &persist_id->model : nullptr, why, cleaned_out)) {
        return 0;
    }
    if (impl_->persistent && persist_id) {
        const std::function<uint64_t(uint64_t)> size_fn = [&](uint64_t disk_bytes) {
            return start_cap(avail_bytes + disk_bytes, flag_mib, floor_bytes);
        };
        const size_t n = impl_->adopt_locked(*persist_id, impl_->dir, false, &size_fn);
        if (adopted_out) *adopted_out = n;
    }
    if (impl_->budget.cap < kMinCapBytes) {
        impl_->entries.clear();  // keep files intact if cap fell below minimum
        impl_->close_ns_locked();
        why = "disk space below minimum";
        return 0;
    }
    return impl_->budget.cap;
}

bool ConvSpill::open_with_cap(const std::string& root, uint64_t cap_bytes, const Identity* persist_id,
                              std::string& error, size_t* cleaned_out, size_t* adopted_out) {
    if (cleaned_out) *cleaned_out = 0;
    if (adopted_out) *adopted_out = 0;
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->entries.clear();
    impl_->budget = Budget{cap_bytes, 0, 0};
    impl_->tick = 0;
    impl_->next_serial = 1;
    if (!impl_->open_ns_locked(fs::path(root), persist_id ? &persist_id->model : nullptr, error, cleaned_out)) {
        return false;
    }
    if (impl_->persistent && persist_id) {
        const size_t n = impl_->adopt_locked(*persist_id, impl_->dir, false, nullptr);
        if (adopted_out) *adopted_out = n;
    }
    return true;
}

void ConvSpill::close() {
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->persistent) {
        while (!impl_->entries.empty()) impl_->drop_locked(impl_->entries.size() - 1);
    }
    impl_->entries.clear();
    impl_->close_ns_locked();
    impl_->budget = Budget{};
}

bool ConvSpill::enabled() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->enabled_locked();
}

bool ConvSpill::persistent() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->persistent;
}

std::string ConvSpill::dir() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->dir.string();
}

size_t ConvSpill::size() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->entries.size();
}

uint64_t ConvSpill::bytes() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->budget.used;
}

uint64_t ConvSpill::cap() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->budget.cap;
}

Budget ConvSpill::budget() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->budget;
}

bool ConvSpill::has_serial(uint64_t serial) const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->index_locked(serial) != SIZE_MAX;
}

bool ConvSpill::put(const NcxParkedConv& conv, const Identity& id, std::string& error,
                    uint64_t* serial_out, uint64_t* written_bytes_out) {
    if (serial_out) *serial_out = 0;
    if (written_bytes_out) *written_bytes_out = 0;

    // Exact upper-bound estimate for header + payload + trailer.
    uint64_t need = 256 + conv.total_bytes() + conv.imgs.size() * 24 + conv.ckpts.size() * 64;
    for (const auto& ck : conv.ckpts) need += ck.imgs.size() * 24;

    uint64_t serial = 0;
    fs::path conv_path;
    bool is_persist = false;
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        if (!impl_->enabled_locked()) {
            error = "SSD tier is off";
            return false;
        }
        is_persist = impl_->persistent;
        for (auto& e : impl_->entries) {
            if (Impl::same_live(e, conv.toks, conv.imgs) && e.prompt_len == conv.prompt_len &&
                e.saved_len == conv.saved_len && e.ckpts.size() == conv.ckpts.size()) {
                e.used = ++impl_->tick;
                if (is_persist) {
                    std::error_code ec;
                    const auto now_ft = fs::file_time_type::clock::now();
                    fs::last_write_time(meta_path_for(e.file), now_ft, ec);
                    fs::last_write_time(e.file, now_ft, ec);
                }
                if (serial_out) *serial_out = e.serial;
                if (written_bytes_out) *written_bytes_out = e.bytes;
                return true;
            }
        }
        if (need > impl_->budget.cap) {
            error = "conversation exceeds SSD tier cap";
            return false;
        }
        while (!impl_->reserve_locked(need)) {
            size_t victim = SIZE_MAX;
            for (size_t i = 0; i < impl_->entries.size(); ++i) {
                if (Impl::is_superseded(impl_->entries[i], conv.toks, conv.imgs)) {
                    victim = i;
                    break;
                }
            }
            if (victim == SIZE_MAX) victim = impl_->lru_locked();
            if (victim == SIZE_MAX) {
                error = "no room in SSD tier";
                return false;
            }
            impl_->drop_locked(victim);
        }
        serial = impl_->next_serial++;
        conv_path = impl_->dir / ("conv-" + std::to_string(serial) + ".ncxconv");
    }

    uint64_t conv_written = 0;
    const bool ok = write_conv_file(conv_path, conv, id, conv_written, error);

    uint64_t meta_written = 0;
    bool meta_ok = true;
    std::vector<CkptStub> stubs;
    if (ok) {
        stubs = make_ckpt_stubs(conv);
        if (is_persist) {
            MetaData m;
            m.id = id;
            m.conv_bytes = conv_written;
            m.saved_len = conv.saved_len;
            m.prompt_len = conv.prompt_len;
            m.imgs = conv.imgs;
            m.toks = conv.toks;
            m.ckpts = stubs;
            meta_ok = write_meta_file(conv_path, m, meta_written, error);
        }
    }

    if (!ok || !meta_ok) {
        std::error_code ec;
        fs::remove(conv_path, ec);
        if (is_persist) fs::remove(meta_path_for(conv_path), ec);
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->finish_reserve_locked(need, 0);
        return false;
    }

    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->finish_reserve_locked(need, conv_written);
    if (conv_written > impl_->budget.cap) {
        std::error_code ec;
        fs::remove(conv_path, ec);
        if (impl_->persistent) fs::remove(meta_path_for(conv_path), ec);
        impl_->budget.used -= conv_written < impl_->budget.used ? conv_written : impl_->budget.used;
        error = "written conversation exceeds SSD tier cap";
        return false;
    }
    // Remove superseded entries (strict full prefix OR thinking-stripped prompt_len prefix with matching images).
    for (size_t i = impl_->entries.size(); i-- > 0;) {
        if (Impl::is_superseded(impl_->entries[i], conv.toks, conv.imgs)) {
            impl_->drop_locked(i);
        }
    }
    Impl::Entry e;
    e.serial = serial;
    e.file = conv_path;
    e.bytes = conv_written;
    e.meta_bytes = meta_written;
    e.saved_len = conv.saved_len;
    e.prompt_len = conv.prompt_len;
    e.used = ++impl_->tick;
    e.toks = conv.toks;
    e.imgs = conv.imgs;
    e.ckpts = std::move(stubs);
    impl_->entries.push_back(std::move(e));

    while (impl_->over_locked() && impl_->entries.size() > 1) {
        const size_t victim = impl_->lru_locked();
        if (victim == SIZE_MAX) break;
        impl_->drop_locked(victim);
    }

    if (serial_out) *serial_out = serial;
    if (written_bytes_out) *written_bytes_out = conv_written;
    return true;
}

Match ConvSpill::best(const std::vector<int>& prompt, const std::vector<uint64_t>& req_img_h,
                      const std::vector<uint64_t>& req_img_b) const {
    Match best_m;
    std::lock_guard<std::mutex> lk(impl_->mu);
    for (size_t i = impl_->entries.size(); i-- > 0;) {
        const Impl::Entry& e = impl_->entries[i];
        for (size_t ci = 0; ci < e.ckpts.size(); ++ci) {
            const CkptStub& c = e.ckpts[ci];
            const size_t pc = c.n_toks;
            if (pc == 0 || pc >= prompt.size() || pc <= best_m.prefix_tokens) continue;
            const int* c_toks = c.own_toks.empty() ? e.toks.data() : c.own_toks.data();
            if (c.own_toks.empty() && pc > e.toks.size()) continue;
            bool match = true;
            for (size_t k = 0; k < pc; ++k) {
                if (c_toks[k] != prompt[k]) {
                    match = false;
                    break;
                }
            }
            if (!match) continue;
            if (!imgs_prefix_match(c.imgs, req_img_h, req_img_b)) continue;
            best_m.serial = e.serial;
            best_m.prefix_tokens = pc;
            best_m.ckpt_index = ci;
            best_m.mtp_ok = c.mtp_ok;
            best_m.img_count = c.imgs.size();
        }
    }
    return best_m;
}

bool ConvSpill::load_serial(uint64_t serial, const Identity& id, NcxParkedConv& out, std::string& error,
                            bool* ram_short, uint64_t* read_bytes_out) {
    if (ram_short) *ram_short = false;
    if (read_bytes_out) *read_bytes_out = 0;

    fs::path conv_path;
    bool keep = false;
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        const size_t i = impl_->index_locked(serial);
        if (i == SIZE_MAX) {
            error = "no such SSD entry";
            return false;
        }
        conv_path = impl_->entries[i].file;
        keep = impl_->persistent;
        impl_->entries[i].used = ++impl_->tick;
        if (keep) {
            std::error_code ec;
            const auto now_ft = fs::file_time_type::clock::now();
            fs::last_write_time(meta_path_for(conv_path), now_ft, ec);
            fs::last_write_time(conv_path, now_ft, ec);
        } else {
            const uint64_t b = impl_->entries[i].bytes;
            impl_->budget.used -= b < impl_->budget.used ? b : impl_->budget.used;
            impl_->entries.erase(impl_->entries.begin() + static_cast<std::ptrdiff_t>(i));
        }
    }

    NcxParkedConv loaded;
    uint64_t read_bytes = 0;
    bool short_ram = false;
    const bool ok = read_conv_file(conv_path, id, loaded, read_bytes, short_ram, error);
    if (ram_short) *ram_short = short_ram;
    if (read_bytes_out) *read_bytes_out = read_bytes;

    if (!keep) {
        std::error_code ec;
        fs::remove(conv_path, ec);
    } else if (!ok && !short_ram) {
        // Lazy corruption detection & cleanup: remove damaged persistent files so they are never retried.
        std::lock_guard<std::mutex> lk(impl_->mu);
        const size_t i = impl_->index_locked(serial);
        if (i != SIZE_MAX) {
            impl_->drop_locked(i);
        } else {
            std::error_code ec;
            fs::remove(meta_path_for(conv_path), ec);
            fs::remove(conv_path, ec);
        }
    }

    if (ok) out = std::move(loaded);
    return ok;
}

bool ConvSpill::drop_serial(uint64_t serial) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    const size_t i = impl_->index_locked(serial);
    if (i == SIZE_MAX) return false;
    impl_->drop_locked(i);
    return true;
}

size_t ConvSpill::drop_superseded(const std::vector<int>& toks, const std::vector<NcxImgSig>& imgs) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    size_t dropped = 0;
    for (size_t i = impl_->entries.size(); i-- > 0;) {
        if (impl_->persistent && Impl::same_live(impl_->entries[i], toks, imgs)) continue;
        if (Impl::is_superseded(impl_->entries[i], toks, imgs)) {
            impl_->drop_locked(i);
            ++dropped;
        }
    }
    return dropped;
}

uint64_t ConvSpill::retained_bytes(const std::string& root, const Identity& persist_id) {
    const fs::path pdir = fs::path(root) / persist_name(persist_id.model);
    std::error_code ec;
    if (fs::is_symlink(pdir, ec) || !fs::is_directory(pdir, ec)) return 0;
    const LockHandle h = try_lock(pdir / ".lock");
    if (h == no_lock()) return 0;
    ConvSpill probe;
    uint64_t total = 0;
    {
        std::lock_guard<std::mutex> lk(probe.impl_->mu);
        probe.impl_->adopt_locked(persist_id, pdir, true, nullptr);
        total = probe.impl_->disk_bytes_locked();
        probe.impl_->entries.clear();
    }
    unlock(h);
    return total;
}

size_t ConvSpill::clean_dead(const std::string& root, bool persist, uint64_t keep_model_fp) {
    const std::string keep = persist ? persist_name(keep_model_fp) : std::string();
    size_t n = 0;
    std::error_code ec;
    for (fs::directory_iterator it(fs::path(root), ec), end; !ec && it != end; it.increment(ec)) {
        const fs::path p = it->path();
        std::error_code e2;
        if (it->is_symlink(e2) || !it->is_directory(e2)) continue;
        const std::string fname = p.filename().string();
        const bool match = is_ncx_namespace_name(fname) ||
                           (persist && is_ncx_persist_name(fname) && fname != keep);
        if (!match) continue;
        const LockHandle h = try_lock(p / ".lock");
        if (h == no_lock()) continue;  // live engine holds it
        unlock(h);
        fs::remove_all(p, e2);
        if (!e2) ++n;
    }
    return n;
}

// ---- BackgroundWriter ----

struct BackgroundWriter::Impl {
    struct Slot {
        std::unique_ptr<NcxParkedConv> item;
        uint64_t key = 0;
    };

    std::function<uint64_t(const NcxParkedConv&, uint64_t)> write_fn;
    std::function<void()> on_start;
    mutable std::mutex mu;
    std::condition_variable cv;
    std::deque<Slot> queue;
    std::optional<Slot> inflight;
    std::vector<Done> done;
    bool busy = false;
    bool stop = false;
    std::thread th;

    Impl(std::function<uint64_t(const NcxParkedConv&, uint64_t)> wf, std::function<void()> os)
        : write_fn(std::move(wf)), on_start(std::move(os)), th([this] {
              if (on_start) on_start();
              run();
          }) {}

    ~Impl() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
            queue.clear();
        }
        cv.notify_all();
        if (th.joinable()) th.join();
    }

    void run() {
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            cv.wait(lk, [&] { return stop || !queue.empty(); });
            if (stop) return;
            inflight.emplace(std::move(queue.front()));
            queue.pop_front();
            busy = true;
            cv.notify_all();
            lk.unlock();
            uint64_t serial = 0;
            try {
                serial = write_fn(*inflight->item, inflight->key);
            } catch (...) {
                serial = 0;
            }
            lk.lock();
            done.push_back(Done{std::move(inflight->item), serial, inflight->key});
            inflight.reset();
            busy = false;
            cv.notify_all();
        }
    }
};

BackgroundWriter::BackgroundWriter(std::function<uint64_t(const NcxParkedConv&, uint64_t key)> write_fn,
                                   std::function<void()> on_start)
    : impl_(std::make_unique<Impl>(std::move(write_fn), std::move(on_start))) {}

BackgroundWriter::~BackgroundWriter() = default;

void BackgroundWriter::push(std::unique_ptr<NcxParkedConv> item, uint64_t key) {
    if (!item) return;
    std::unique_lock<std::mutex> lk(impl_->mu);
    impl_->cv.wait(lk, [&] { return impl_->queue.empty() || impl_->stop; });
    if (impl_->stop) return;
    impl_->queue.push_back(Impl::Slot{std::move(item), key});
    impl_->cv.notify_all();
}

void BackgroundWriter::wait_idle() {
    std::unique_lock<std::mutex> lk(impl_->mu);
    impl_->cv.wait(lk, [&] { return (impl_->queue.empty() && !impl_->busy) || impl_->stop; });
}

bool BackgroundWriter::wait_idle_until(std::chrono::steady_clock::time_point deadline) {
    std::unique_lock<std::mutex> lk(impl_->mu);
    return impl_->cv.wait_until(lk, deadline, [&] { return (impl_->queue.empty() && !impl_->busy) || impl_->stop; }) &&
           impl_->queue.empty() && !impl_->busy;
}

bool BackgroundWriter::idle() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->queue.empty() && !impl_->busy;
}

std::vector<BackgroundWriter::Done> BackgroundWriter::take_done() {
    std::lock_guard<std::mutex> lk(impl_->mu);
    std::vector<Done> out;
    out.swap(impl_->done);
    return out;
}

void BackgroundWriter::for_each_held(const std::function<void(const NcxParkedConv&, uint64_t key)>& fn) const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    for (const auto& s : impl_->queue) {
        if (s.item) fn(*s.item, s.key);
    }
    if (impl_->inflight && impl_->inflight->item) fn(*impl_->inflight->item, impl_->inflight->key);
    for (const auto& d : impl_->done) {
        if (d.item) fn(*d.item, d.key);
    }
}

}  // namespace ncx_spill
