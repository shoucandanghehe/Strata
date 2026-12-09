#pragma once

#include <cstdint>
#include <memory>
#include <string>

namespace strata::core {

class MtpDrafter;
class NativeHead;
class WeightTable;

/// Single-stream, text-only greedy reference for the public Qwen4 dMTP BF16 checkpoint.
class Qwen4DmtpDraft {
public:
    Qwen4DmtpDraft();
    ~Qwen4DmtpDraft();
    Qwen4DmtpDraft(const Qwen4DmtpDraft&) = delete;
    Qwen4DmtpDraft& operator=(const Qwen4DmtpDraft&) = delete;

    bool load(const std::string& pack, int device, std::string& err);
    /// If mtp is supplied, borrow its matching subset for the lifetime of the binding.
    bool bind(const WeightTable& weights, const NativeHead* head, std::string& err,
              const MtpDrafter* mtp = nullptr, const std::string& vocab_path = {});
    /// With STRATA_DMTP_GRAPH=1, preload graphs for proposals after prompt_cells is committed.
    /// Omit prompt_cells to keep eager proposals.
    bool begin_request(int64_t capacity, std::string& err, int64_t prompt_cells = -1);

    /// Already-ready device taps [n][5 * 2048], contiguous, oldest first, starting at pos0.
    /// Only committed rows enter the cache. With sync=false, keep the input intact
    /// until wait() or a successful synchronous context/propose drains the stream.
    bool context(const float* taps_dev, int n, int64_t pos0, std::string& err, bool sync = true);

    /// Drain previously enqueued work and report any device execution failure.
    bool wait(std::string& err);

    /// At the next uncommitted position, condition the T1 embedding on the already-ready
    /// device MTP head input [2048]. Returns six host tail tokens and their selector confidences.
    /// Optional top16 receives [6][16] full-vocabulary token IDs in tail-row order.
    /// Does not update the committed cache and no device input is used after return.
    bool propose(int64_t pos, int32_t anchor, int32_t t1, const float* mtp_hidden_dev,
                 int32_t* tail, float* prob, std::string& err, int32_t* top16 = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata::core
