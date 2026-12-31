#include "ncx_conv_spill_bridge.hpp"
#include "ncx_conv_spill.hpp"

#include <chrono>
#include <filesystem>
#include <system_error>
#include <utility>

bool ncx_spill_fingerprint_model_file(const std::string& path, uint64_t& fp_out, std::string& err) {
    return ncx_spill_fingerprint_file(path, fp_out, err);
}

struct NcxSpillStore::Impl {
    NcxConvSpill spill;
    std::unique_ptr<NcxSpillWriter> writer;
};

NcxSpillStore::NcxSpillStore() : impl_(std::make_unique<Impl>()) {}
NcxSpillStore::~NcxSpillStore() { stop_and_close(); }

bool NcxSpillStore::open(const NcxConvSpillConfig& cfg, const NcxSpillIdentity& id, bool fp_ok,
                         std::string& err, size_t* cleaned_out, size_t* adopted_out) {
    stop_and_close();
    err.clear();
    if (cleaned_out) *cleaned_out = 0;
    if (adopted_out) *adopted_out = 0;

    namespace fs = std::filesystem;
    std::error_code ec;
    fs::create_directories(cfg.dir, ec);
    const fs::space_info sp = fs::space(cfg.dir, ec);
    if (ec) {
        err = "its disk cannot be read (" + ec.message() + ")";
        return false;
    }

    const uint64_t avail = static_cast<uint64_t>(sp.available);
    const uint64_t floor = uint64_t(2) << 30;
    const uint64_t cap = ncx_spill_start_cap(avail, cfg.mib, floor);
    const bool persistent = cfg.persist && fp_ok;
    bool opened = false;
    if (persistent) {
        const std::function<uint64_t(uint64_t)> size_fn = [&](uint64_t disk_b) {
            return ncx_spill_start_cap(avail + disk_b, cfg.mib, floor);
        };
        opened = impl_->spill.open(cfg.dir, cap, id, true, err, cleaned_out, adopted_out, size_fn);
    } else if (cap >= kNcxSpillMinCap) {
        opened = impl_->spill.open(cfg.dir, cap, id, false, err, cleaned_out, adopted_out);
    } else {
        err = "the disk is full";
    }

    if (opened && impl_->spill.cap() >= kNcxSpillMinCap && impl_->spill.enabled()) return true;
    if (opened) impl_->spill.close();
    if (err.empty()) err = "the disk is full";
    return false;
}

bool NcxSpillStore::enabled() const { return impl_->spill.enabled(); }
bool NcxSpillStore::persistent() const { return impl_->spill.persistent(); }
size_t NcxSpillStore::size() const { return impl_->spill.size(); }
uint64_t NcxSpillStore::bytes() const { return impl_->spill.bytes(); }
uint64_t NcxSpillStore::cap() const { return impl_->spill.cap(); }
std::string NcxSpillStore::dir() const { return impl_->spill.dir().string(); }
bool NcxSpillStore::has_serial(uint64_t serial) const { return impl_->spill.has_serial(serial); }

bool NcxSpillStore::put(const NcxParkedConv& p, std::string& err, uint64_t* serial_out) {
    return impl_->spill.put(p, err, serial_out);
}

NcxSpillMatch NcxSpillStore::best(const std::vector<int>& ids, const std::vector<uint64_t>& req_img_h,
                                  const std::vector<uint64_t>& req_img_b) const {
    const NcxConvSpill::Match m = impl_->spill.best(ids, req_img_h, req_img_b);
    return NcxSpillMatch{m.serial, m.ckpt_index, m.tokens, m.imgs};
}

bool NcxSpillStore::load_serial(uint64_t serial, NcxParkedConv& out, uint64_t& bytes_read_out, std::string& err) {
    return impl_->spill.load_serial(serial, out, bytes_read_out, err);
}

void NcxSpillStore::start_writer(std::function<uint64_t(const NcxParkedConv&)> write_fn) {
    if (impl_->writer) {
        impl_->writer->stop();
        impl_->writer.reset();
    }
    impl_->writer = std::make_unique<NcxSpillWriter>(std::move(write_fn));
}

void NcxSpillStore::push_async(std::unique_ptr<NcxParkedConv> p) {
    if (impl_->writer) impl_->writer->push(std::move(p));
}

size_t NcxSpillStore::pending_async() const {
    return impl_->writer ? impl_->writer->pending() : 0;
}

void NcxSpillStore::wait_idle() {
    if (impl_->writer) impl_->writer->wait_idle();
}

bool NcxSpillStore::wait_idle_for_seconds(double seconds) {
    if (!impl_->writer) return true;
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                              std::chrono::duration<double>(seconds));
    return impl_->writer->wait_idle_until(deadline);
}

void NcxSpillStore::stop_and_close() {
    if (impl_->writer) {
        impl_->writer->stop();
        impl_->writer.reset();
    }
    impl_->spill.close();
}
