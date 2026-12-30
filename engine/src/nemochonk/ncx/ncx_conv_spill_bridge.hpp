#pragma once

#include "ncx_conv_pod.hpp"

#include <functional>
#include <memory>
#include <string>
#include <vector>

bool ncx_spill_fingerprint_model_file(const std::string& path, uint64_t& fp_out, std::string& err);

struct NcxSpillMatch {
    uint64_t serial = 0;
    size_t ckpt_index = 0;
    size_t tokens = 0;
    std::vector<NcxImgSig> imgs;
};

class NcxSpillStore {
public:
    NcxSpillStore();
    ~NcxSpillStore();
    NcxSpillStore(const NcxSpillStore&) = delete;
    NcxSpillStore& operator=(const NcxSpillStore&) = delete;

    bool open(const NcxConvSpillConfig& cfg, const NcxSpillIdentity& id, bool fp_ok, std::string& err,
              size_t* cleaned_out, size_t* adopted_out);
    bool enabled() const;
    bool persistent() const;
    size_t size() const;
    uint64_t bytes() const;
    uint64_t cap() const;
    std::string dir() const;
    bool has_serial(uint64_t serial) const;
    bool put(const NcxParkedConv& p, std::string& err, uint64_t* serial_out);
    NcxSpillMatch best(const std::vector<int>& ids, const std::vector<uint64_t>& req_img_h,
                       const std::vector<uint64_t>& req_img_b) const;
    bool load_serial(uint64_t serial, NcxParkedConv& out, uint64_t& bytes_read_out, std::string& err);
    void start_writer(std::function<uint64_t(const NcxParkedConv&)> write_fn);
    void push_async(std::unique_ptr<NcxParkedConv> p);
    size_t pending_async() const;
    void wait_idle();
    bool wait_idle_for_seconds(double seconds);
    void stop_and_close();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
