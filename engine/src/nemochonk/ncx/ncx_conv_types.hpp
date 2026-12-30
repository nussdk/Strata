#pragma once

#include "ncx_conv_pod.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <random>
#include <string>
#include <system_error>
#include <vector>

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

inline std::FILE* ncx_spill_fopen(const std::filesystem::path& p, const char* mode) {
#if defined(_WIN32)
    const char* m = mode ? mode : "rb";
    const std::wstring wm(m, m + std::strlen(m));
    return ::_wfopen(p.wstring().c_str(), wm.c_str());
#else
    return std::fopen(p.string().c_str(), mode ? mode : "rb");
#endif
}

inline bool ncx_spill_atomic_replace(const std::filesystem::path& tmp, const std::filesystem::path& dst) {
#if defined(_WIN32)
    return MoveFileExW(tmp.wstring().c_str(), dst.wstring().c_str(), MOVEFILE_REPLACE_EXISTING) != 0;
#else
    std::error_code ec;
    std::filesystem::rename(tmp, dst, ec);
    return !ec;
#endif
}

/// Give the background writer a lower scheduling priority; all failures are best-effort.
inline void ncx_spill_lower_thread_priority() {
#if defined(_WIN32)
    (void) SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#elif defined(__linux__)
    const long tid = ::syscall(SYS_gettid);
    (void) ::setpriority(PRIO_PROCESS, static_cast<id_t>(tid), 10);
    constexpr int kWhoProcess = 1, kClassBestEffort = 2, kLowest = 7, kClassShift = 13;
    (void) ::syscall(SYS_ioprio_set, kWhoProcess, static_cast<int>(tid), (kClassBestEffort << kClassShift) | kLowest);
#endif
}

/// Fingerprint a file by its size and sampled start/middle/end bytes (at most 64 KiB per sample).
inline bool ncx_spill_fingerprint_file(const std::string& path, uint64_t& fp_out, std::string& err) {
    fp_out = 0;
    err.clear();
    std::FILE* fp = ncx_spill_fopen(std::filesystem::path(path), "rb");
    if (!fp) {
        err = "cannot open fingerprint file " + path;
        return false;
    }
    struct Closer {
        std::FILE* f;
        ~Closer() { if (f) std::fclose(f); }
    } closer{fp};

    uint64_t sz = 0;
#if defined(_WIN32)
    if (_fseeki64(fp, 0, SEEK_END) != 0) {
        err = "cannot seek fingerprint file " + path;
        return false;
    }
    const __int64 end = _ftelli64(fp);
    if (end < 0) {
        err = "cannot size fingerprint file " + path;
        return false;
    }
    sz = static_cast<uint64_t>(end);
#else
    if (::fseeko(fp, 0, SEEK_END) != 0) {
        err = "cannot seek fingerprint file " + path;
        return false;
    }
    const off_t end = ::ftello(fp);
    if (end < 0) {
        err = "cannot size fingerprint file " + path;
        return false;
    }
    sz = static_cast<uint64_t>(end);
#endif

    uint64_t h = ncx_spill_hash64(&sz, sizeof sz);
    std::array<uint8_t, 65536> buf{};
    auto sample = [&](uint64_t off, uint64_t len) {
        if (len == 0) return true;
#if defined(_WIN32)
        if (_fseeki64(fp, static_cast<__int64>(off), SEEK_SET) != 0) {
            err = "cannot seek fingerprint file " + path;
            return false;
        }
#else
        if (::fseeko(fp, static_cast<off_t>(off), SEEK_SET) != 0) {
            err = "cannot seek fingerprint file " + path;
            return false;
        }
#endif
        const size_t n = static_cast<size_t>(len);
        if (std::fread(buf.data(), 1, n, fp) != n) {
            err = "cannot read fingerprint file " + path;
            return false;
        }
        h = ncx_spill_hash64(buf.data(), n, h ^ (off * 0x9E3779B185EBCA87ull));
        return true;
    };
    const uint64_t first = std::min<uint64_t>(sz, 65536);
    const uint64_t middle = sz / 2;
    const uint64_t last = sz > 65536 ? sz - 65536 : 0;
    if (!sample(0, first) || !sample(middle, std::min<uint64_t>(65536, sz - middle)) ||
        !sample(last, std::min<uint64_t>(65536, sz - last))) return false;
    fp_out = h;
    return true;
}

inline uint64_t ncx_spill_default_budget(uint64_t free_bytes, uint64_t floor_bytes) {
    if (free_bytes <= floor_bytes) return 0;
    uint64_t b = free_bytes / 4;
    if (b > (uint64_t(32) << 30)) b = uint64_t(32) << 30;
    if (b > free_bytes - floor_bytes) b = free_bytes - floor_bytes;
    return b;
}

inline uint64_t ncx_spill_start_cap(uint64_t free_bytes, int64_t flag_mib, uint64_t floor_bytes) {
    if (free_bytes <= floor_bytes) return 0;
    const uint64_t available = free_bytes - floor_bytes;
    if (flag_mib > 0) {
        const uint64_t requested = static_cast<uint64_t>(flag_mib) > (std::numeric_limits<uint64_t>::max() >> 20)
                                       ? std::numeric_limits<uint64_t>::max()
                                       : static_cast<uint64_t>(flag_mib) << 20;
        return std::min(requested, available);
    }
    return ncx_spill_default_budget(free_bytes, floor_bytes);
}

/// Written bytes plus promises for writes still in flight never exceed `cap`.
struct NcxSpillBudget {
    uint64_t cap = 0, used = 0, reserved = 0;
    bool reserve(uint64_t n) {
        if (n > cap || used > cap || reserved > cap - used || n > cap - used - reserved) return false;
        reserved += n;
        return true;
    }
    void finish(uint64_t reserved_n, uint64_t written) {
        reserved -= std::min(reserved_n, reserved);
        used = written > std::numeric_limits<uint64_t>::max() - used ? std::numeric_limits<uint64_t>::max() : used + written;
    }
    bool over() const { return used > cap || reserved > cap - used; }
    void drop(uint64_t n) { used -= std::min(n, used); }
};

namespace ncx_spill_detail {
inline bool is_hex16(const std::string& n, size_t at) {
    if (at + 16 != n.size()) return false;
    for (size_t i = at; i < n.size(); ++i)
        if (!((n[i] >= '0' && n[i] <= '9') || (n[i] >= 'a' && n[i] <= 'f'))) return false;
    return true;
}
inline std::string persist_name(uint64_t fp) {
    char b[32];
    std::snprintf(b, sizeof b, "ncx-fp-%016llx", static_cast<unsigned long long>(fp));
    return b;
}
inline bool is_persist_name(const std::string& n) { return n.size() == 23 && n.compare(0, 7, "ncx-fp-") == 0 && is_hex16(n, 7); }
inline bool is_process_name(const std::string& n) {
    if (n.compare(0, 4, "ncx-") != 0) return false;
    const size_t dash = n.find('-', 4);
    if (dash == std::string::npos || dash == 4) return false;
    for (size_t i = 4; i < dash; ++i) if (n[i] < '0' || n[i] > '9') return false;
    return is_hex16(n, dash + 1);
}
inline bool is_namespace_name(const std::string& n) { return is_process_name(n) || is_persist_name(n); }

#if defined(_WIN32)
using LockHandle = HANDLE;
inline LockHandle no_lock() { return INVALID_HANDLE_VALUE; }
inline LockHandle try_lock(const std::filesystem::path& p) {
    return CreateFileW(p.wstring().c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
}
inline void unlock(LockHandle h) { if (h != INVALID_HANDLE_VALUE) CloseHandle(h); }
inline unsigned long own_pid() { return static_cast<unsigned long>(_getpid()); }
#else
using LockHandle = int;
inline LockHandle no_lock() { return -1; }
inline LockHandle try_lock(const std::filesystem::path& p) {
    const int fd = ::open(p.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0) return -1;
    if (::flock(fd, LOCK_EX | LOCK_NB) != 0) {
        ::close(fd);
        return -1;
    }
    return fd;
}
inline void unlock(LockHandle fd) { if (fd >= 0) ::close(fd); }
inline unsigned long own_pid() { return static_cast<unsigned long>(::getpid()); }
#endif
}  // namespace ncx_spill_detail

/// This process's exclusive spill namespace.  Only NemoChonk's own names are cleaned.
class NcxSpillNamespace {
public:
    NcxSpillNamespace() = default;
    NcxSpillNamespace(const NcxSpillNamespace&) = delete;
    NcxSpillNamespace& operator=(const NcxSpillNamespace&) = delete;
    ~NcxSpillNamespace() { close(); }

    bool open(const std::filesystem::path& root, std::string& err, size_t* cleaned = nullptr,
              const uint64_t* persist_fp = nullptr) {
        namespace fs = std::filesystem;
        close();
        err.clear();
        if (cleaned) *cleaned = 0;
        std::error_code ec;
        fs::create_directories(root, ec);
        std::error_code ec_dir, ec_link;
        const bool directory = fs::is_directory(root, ec_dir);
        const bool link = fs::is_symlink(root, ec_link);
        if (ec || ec_dir || ec_link || !directory || link) {
            err = "spill folder " + root.string() + " cannot be used" + (ec ? ": " + ec.message() : std::string());
            return false;
        }
        const std::string keep = persist_fp ? ncx_spill_detail::persist_name(*persist_fp) : std::string();
        const size_t n = clean_dead(root, persist_fp != nullptr, keep);
        if (cleaned) *cleaned = n;

        if (persist_fp) {
            const fs::path pdir = root / keep;
            std::error_code e3, e4;
            const bool link = fs::is_symlink(pdir, e3);
            bool usable = false;
            if (!link) {
                e3.clear();  // ENOENT is expected for a folder that has not been created yet
                usable = fs::is_directory(pdir, e3);
                if (!usable) {
                    e3.clear();  // a missing directory is expected here
                    fs::create_directory(pdir, e4);
                    if (!e4) usable = fs::is_directory(pdir, e3);
                }
            }
            if (usable && !e3) {
                const ncx_spill_detail::LockHandle h = ncx_spill_detail::try_lock(pdir / ".lock");
                if (h != ncx_spill_detail::no_lock()) {
                    lock_ = h;
                    root_ = root;
                    dir_ = pdir;
                    persistent_ = true;
                    return true;
                }
            }
        }

        std::random_device rd;
        const uint64_t nonce = (static_cast<uint64_t>(static_cast<uint32_t>(rd())) << 32) |
                               static_cast<uint32_t>(rd());
        char name[96];
        std::snprintf(name, sizeof name, "ncx-%lu-%016llx", ncx_spill_detail::own_pid(),
                      static_cast<unsigned long long>(nonce));
        const fs::path dir = root / name;
        if (!fs::create_directory(dir, ec) || ec) {
            err = "spill folder " + dir.string() + " cannot be made" + (ec ? ": " + ec.message() : std::string());
            return false;
        }
        lock_ = ncx_spill_detail::try_lock(dir / ".lock");
        if (lock_ == ncx_spill_detail::no_lock()) {
            std::error_code e5;
            fs::remove_all(dir, e5);
            err = "spill folder " + dir.string() + ": its lock cannot be taken";
            return false;
        }
        root_ = root;
        dir_ = dir;
        persistent_ = false;
        return true;
    }

    void close() {
        if (dir_.empty()) return;
        ncx_spill_detail::unlock(lock_);
        lock_ = ncx_spill_detail::no_lock();
        if (!persistent_) {
            std::error_code ec;
            std::filesystem::remove_all(dir_, ec);
        }
        persistent_ = false;
        dir_.clear();
        root_.clear();
    }
    bool persistent() const { return persistent_; }
    bool is_open() const { return !dir_.empty(); }
    const std::filesystem::path& dir() const { return dir_; }
    std::filesystem::path file_for(uint64_t serial) const {
        return dir_ / ("conv-" + std::to_string(serial) + ".ncxconv");
    }
    std::filesystem::path meta_for(uint64_t serial) const {
        return dir_ / ("conv-" + std::to_string(serial) + ".ncxmeta");
    }

    /// Remove only unheld, real Ncx directories; foreign root entries and symlinks are left alone.
    static size_t clean_dead(const std::filesystem::path& root, bool persist = false, const std::string& keep = {}) {
        namespace fs = std::filesystem;
        size_t n = 0;
        std::error_code ec;
        for (fs::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
            const fs::path p = it->path();
            std::error_code e2;
            if (it->is_symlink(e2) || !it->is_directory(e2)) continue;
            const std::string name = p.filename().string();
            const bool process = ncx_spill_detail::is_process_name(name);
            const bool old_persistent = persist && name != keep && ncx_spill_detail::is_persist_name(name);
            if (!process && !old_persistent) continue;
            const ncx_spill_detail::LockHandle h = ncx_spill_detail::try_lock(p / ".lock");
            if (h == ncx_spill_detail::no_lock()) continue;
            ncx_spill_detail::unlock(h);
            std::filesystem::remove_all(p, e2);
            if (!e2) ++n;
        }
        return n;
    }

private:
    std::filesystem::path root_, dir_;
    ncx_spill_detail::LockHandle lock_ = ncx_spill_detail::no_lock();
    bool persistent_ = false;
};

