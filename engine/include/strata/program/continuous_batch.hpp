#pragma once

#include "strata/core/conversation_cache.hpp"
#include "strata/core/serve_stop_bound.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace strata::program {

struct SlotVision {
    std::vector<float> embeddings;
    std::vector<const float*> rows;
    std::vector<int32_t> positions;
};

// Movable request state. No device pointer here identifies a physical execution lane.
// A parked request keeps its identity, sampler, pending token, draft and prompt cursor.
struct BSlot {
    using Clock = std::chrono::steady_clock;
    bool active = false, stop = false;
    uint64_t req_gen = 0;   // also invalidates the suffix lookup index on a reused lane
    int client = -1, priority = 0;
    int64_t dispatch_at = 0;
    int64_t pool_cells = 0;   // backed extent to reacquire on resume, not the output limit
    bool cvec = true, img = false, tainted = false;
#ifdef STRATA_WITH_LOOP
    uint64_t loop_key = 0;
#endif
    std::unique_ptr<SlotVision> vision;
    std::vector<core::ConversationImageKey> imgs;
    kernels::SamplerParams sampling;
    std::vector<float> bias;
    int logprobs = -1;
    std::vector<int32_t> allowed;
    core::SlotHold hold;
    std::vector<int32_t> ids;   // committed inputs; x is the next input and is not in ids yet
    int32_t x = 0;
    int64_t p = 0, produced = 0, max_new = 0;
    int64_t reply0 = 0;   // first token covered by the penalty window
    int pen_n = 0;
    Clock::time_point t0;
    Clock::time_point last_output{};

    std::array<int32_t, kernels::kVerifyMaxT> draft{};
    std::array<float, kernels::kVerifyMaxT> dprob{};
    bool draft_ready = false;
    int n_drafts = 1;
    int64_t drafts_off = 0, drafts_acc = 0;
    int64_t rounds = 0;
    Clock::time_point t_round;
    uint64_t caps = 0;   // exclude graph capture from the cost of a round

    // The next literal prompt rows after x start at rd_at. The last row goes to the verifier.
    std::vector<int32_t> rd;
    size_t rd_at = 0;
    bool rd_on = false;
    int64_t rd_n = 0, rd_w = 0;
    Clock::time_point rd_t0;
    double rd_ms = 0.0;
    int64_t reused = 0, prompt_read = 0;
    std::vector<int64_t> rd_cuts;   // latest first, consumed from the back
    std::vector<core::ConversationCheckpoint> checks;
    core::ConversationCache::Match cache_match, spill_match;
    std::shared_ptr<const core::SavedConversation> cache_donor;
    bool cache_continuation = false;
    int64_t pin = 0;
    bool checkpoint = false;

    int64_t next_rd_cut() const { return rd_cuts.empty() ? INT64_MAX : rd_cuts.back(); }
    void add_cut(int64_t at) {
        const auto i = std::lower_bound(rd_cuts.begin(), rd_cuts.end(), at, std::greater<>());
        if (i == rd_cuts.end() || *i != at) rd_cuts.insert(i, at);
    }
    int64_t body_rows() const {
        return rd_on ? std::min<int64_t>((int64_t) (rd.size() - rd_at), next_rd_cut() - p) : 0;
    }
    // Never coalesce the row that samples the first output. Both readers need
    // their own sampler and may also have different image rows at identical ids.
    int64_t common_body(const BSlot& other) const {
        if (!other.active || !other.rd_on || other.stop || other.tainted || !other.checkpoint ||
            other.priority < priority || other.cvec != cvec) return 0;
#ifdef STRATA_WITH_LOOP
        if (other.loop_key != loop_key) return 0;
#endif
        const size_t n = std::min(rd.size(), other.rd.size());
        if (n <= 1) return 0;
        int64_t end = std::mismatch(rd.begin(), rd.begin() + (n - 1), other.rd.begin()).first - rd.begin();
        size_t i = 0;
        while (i < imgs.size() && i < other.imgs.size() && imgs[i] == other.imgs[i]) ++i;
        if (i < imgs.size()) end = std::min(end, imgs[i].start);
        if (i < other.imgs.size()) end = std::min(end, other.imgs[i].start);
        if (pin > 0) end = std::min(end, pin);
        return end > other.p ? end : 0;
    }

    void plan_cuts(int64_t turn_token, int64_t tail_role, int64_t root_min, int capacity) {
        int64_t turn = -1, prior = -1, root = -1;
        if (turn_token >= 0) {
            for (int64_t i = rd_n - 1; i > 0; --i) {
                if (rd[(size_t) i] != turn_token) continue;
                if (turn < 0) turn = i;
                else { prior = i; break; }
            }
            if (prior > 0 && tail_role >= 0 && rd[(size_t) prior + 1] == tail_role) turn = prior;
            if (capacity > 1 && root_min > 0)
                for (int64_t i = 1; i < turn; ++i)
                    if (rd[(size_t) i] == turn_token) {
                        if (i >= root_min) root = i;
                        break;
                    }
        }
        if (turn < 0) turn = rd_n - 1;
        rd_cuts.push_back(turn);
        if (turn_token >= 0)
            for (int64_t i = turn - 1; i > std::max<int64_t>(0, root) &&
                 rd_cuts.size() + (root > 0) < (size_t) capacity; --i)
                if (rd[(size_t) i] == turn_token) rd_cuts.push_back(i);
        if (root > 0) rd_cuts.push_back(root);
        if (pin > 0) add_cut(pin);
    }

    // Fixed-slot and pipelined backends can leave an idle cache or co-read in a lane.
    std::unique_ptr<core::SavedConversation> paused;
    bool cached = false, pad_ready = false, pad_bias_free = false;
    bool co_pending = false;
    int64_t co_until_window = 0, used = 0;
    Clock::time_point co_until_time{};
    bool partial = false, partial_from0 = false;
    core::ConversationCheckpoint::PromptPlan partial_plan;
    int w_rd = 0, w_rd_x = 0, fly = 0;
    int64_t rd_ck = -1;
    bool rd_ck_due = false;
    int64_t lk_at = -1;
    int lk_n = 0, lk_m = 0;
    std::array<int32_t, kernels::kVerifyNarrowT> lk_tok{};
    int w_n = 0;
    bool w_lk = false;
};

// Keep enough backing for every write in the next operation, including rejected
// proposals. Round once so VMM growth checks stay off the per-token hot path.
inline int64_t backed_extent(int64_t end, int64_t chunk, int64_t context) {
    return std::min(context, ((end + chunk - 1) / chunk) * chunk);
}

enum class PrefillPolicy { Adaptive, Full, Packed };

// Bulk prefill pays a fixed launch cost. Give the verifier time between useful
// slices instead of shrinking them to a verifier window when decode is fast.
class ContinuousBatch {
public:
    // Reserve one base row per ready request before offering space to the
    // drafter. Overflow rotates on the next window without moving any state.
    static int window_rows(int ready, int capacity, int speculative_budget) {
        return std::min(capacity, std::max(ready, speculative_budget));
    }
    bool bulk(const BSlot& request) const {
        return request.rd_on && request.rd_at < request.rd.size() &&
            (request.vision || (chunk_text && (int64_t) (request.rd.size() - request.rd_at) > short_read));
    }
    size_t reader(const std::vector<BSlot>& lanes) const {
        for (size_t i = 0; i < lanes.size(); ++i) {
            const size_t b = (cursor + i) % lanes.size();
            if (lanes[b].active && !lanes[b].stop && bulk(lanes[b])) return b;
        }
        return lanes.size();
    }
    // If the rest of the cohort can finish reading in this pass, collect
    // their final rows before sampling the first one. Never delay a decoder.
    bool finish_readers(const std::vector<BSlot>& lanes, int64_t chunk) const {
        if (!chunk_text) return false;
        bool pending = false;
        for (const auto& r : lanes) {
            if (!r.active) continue;
            if (r.stop || !r.rd_on || (int64_t) (r.rd.size() - r.rd_at) > chunk) return false;
            pending |= bulk(r);
        }
        return pending;
    }
    int64_t rows(const std::vector<BSlot>& lanes, size_t b, int64_t chunk) const {
        const int64_t available = std::min(chunk, lanes[b].body_rows());
        if (policy != PrefillPolicy::Adaptive) {
            // Let the verifier retire cancellations and sample ready tails before
            // the next large read. Otherwise the serial fallback also runs full.
            for (const auto& r : lanes)
                if (r.active && (r.stop || (r.rd_on && r.rd_at == r.rd.size()))) return 0;
            return available;
        }
        if (!chunk_text || finish_readers(lanes, chunk) || std::none_of(lanes.begin(), lanes.end(), [&](const auto& r) {
                return r.active && !bulk(r);
            })) return available;
        // Zero yields another verifier turn, keeping the same reader next in line.
        if (decode_due_ms > 0) return 0;
        int64_t slice = bulk_floor();
        if (ms_per_row > 0.0)
            while (slice <= chunk / 2 && slice * 2 * ms_per_row <= window_ms) slice *= 2;
        return std::min(slice, available);
    }
    // Equal-depth runs reuse the same captured graph instead of making a new
    // graph for each combination of proposal lengths. Learn the yield including
    // rejections and the cost at the current concurrency, not solo latency.
    int decode_depth(int active, int depth, double waited_ms) const {
        const int limit = std::min(depth, (int) kernels::kVerifyNarrowT);
        int best = 1;
        double rate = 0.0;
        for (int d = limit; d > 0; --d) {
            const auto& t = decode[active][d];
            if (!t.windows) {
                if (waited_ms < pack_ms) return d;
                continue;
            }
            if (d > 1 && waited_ms + t.ms / t.windows > pack_ms) continue;
            if (t.outputs > rate * t.ms) {
                rate = t.outputs / t.ms;
                best = d;
            }
        }
        return best;
    }
    void measured(int active, int depth, int outputs, double ms) {
        auto& t = decode[active][depth];
        ++t.windows;
        t.outputs += outputs;
        t.ms += ms;
    }

    struct Slice {
        size_t lane;
        int64_t rows;
    };
    struct Pack {
        std::vector<Slice> reads;
        std::vector<size_t> decode;
        int64_t prompt_rows = 0;
    };

    // Reserve the maximum prompt footprint before taking any session pointers.
    // Full-width policies trim it to the actual verifier width after drafting.
    Pack pack(const std::vector<BSlot>& lanes, int64_t chunk, int heads,
              BSlot::Clock::time_point now = {}) const {
        Pack plan;
        double left_ms = pack_ms;
        for (size_t i = 0; i < lanes.size(); ++i) {
            const size_t b = (cursor + i) % lanes.size();
            const auto& s = lanes[b];
            if (!s.active) continue;
            // First let the verifier retire cancellations and sample ready tails.
            if (s.stop || (s.rd_on && !s.body_rows())) return {};
            if (s.rd_on) plan.reads.push_back({b, 0});
            else {
                plan.decode.push_back(b);
                if (policy == PrefillPolicy::Adaptive && now > s.last_output &&
                    s.last_output != BSlot::Clock::time_point{})
                    left_ms = std::min(left_ms, pack_ms - std::chrono::duration<double, std::milli>(now - s.last_output).count());
            }
        }
        if (plan.reads.empty() || plan.reads.size() + plan.decode.size() < 2 ||
            (int) plan.decode.size() > heads) return {};
        int64_t budget = chunk - (int64_t) plan.decode.size();
        if (budget < (policy == PrefillPolicy::Packed ? 1 : (int64_t) plan.reads.size())) return {};
        if (policy == PrefillPolicy::Adaptive && !plan.decode.empty()) {
            if (decode_due_ms > 0) return {};
            // One launch, one latency budget, regardless of how many readers
            // are present. Round to useful tiles; the next pass uses its actual cost.
            const int64_t tile = bulk_floor();
            int64_t slice = tile * (int64_t) plan.reads.size();
            if (ms_per_row > 0) {
                const double rows = std::clamp(left_ms / ms_per_row, 0.0, (double) budget);
                slice = std::max<int64_t>(tile, (int64_t) rows / tile * tile);
            }
            budget = std::min(budget, std::max<int64_t>(slice, plan.reads.size()));
        }
        if (policy == PrefillPolicy::Packed) {
            // Fill readers in cursor order. consumed() rotates past the first
            // reader after a successful launch, even if its prompt is still long.
            size_t used = 0;
            for (auto& part : plan.reads) {
                if (plan.prompt_rows == budget) break;
                part.rows = std::min(lanes[part.lane].body_rows(), budget - plan.prompt_rows);
                plan.prompt_rows += part.rows;
                ++used;
            }
            plan.reads.resize(used);   // only positive segments may reach the backend
            return plan;
        }
        // Redistribute the shares returned by short segments and checkpoint cuts.
        size_t open = plan.reads.size();
        while (open && plan.prompt_rows < budget) {
            const int64_t share = std::max<int64_t>(1, (budget - plan.prompt_rows) / (int64_t) open);
            for (auto& part : plan.reads) {
                const int64_t available = lanes[part.lane].body_rows() - part.rows;
                if (available == 0) continue;
                const int64_t n = std::min({share, available, budget - plan.prompt_rows});
                part.rows += n;
                plan.prompt_rows += n;
                if (n == available) --open;
            }
        }
        return plan;
    }
    // A full window gives drafts priority over all but the minimum positive
    // prompt segments. Adaptive keeps the historical prompt-first budget.
    int verify_limit(const Pack& plan, int64_t capacity, int heads, int speculation) const {
        const int64_t minimum = policy == PrefillPolicy::Adaptive ? plan.prompt_rows :
                                policy == PrefillPolicy::Packed ? 1 : (int64_t) plan.reads.size();
        return window_rows((int) plan.decode.size(), (int) std::min<int64_t>(heads, capacity - minimum), speculation);
    }
    void fit_verifier(Pack& plan, int64_t capacity, int rows) const {
        // Only shrink already-backed slices, by at most one verifier window.
        // Remove packed spill first, or break equal-share ties in reverse order.
        while (plan.prompt_rows + rows > capacity) {
            auto& part = policy == PrefillPolicy::Packed ? plan.reads.back() :
                *std::max_element(plan.reads.rbegin(), plan.reads.rend(),
                                  [](const Slice& a, const Slice& b) { return a.rows < b.rows; });
            if (--part.rows == 0) plan.reads.pop_back();
            --plan.prompt_rows;
        }
    }
    void consumed(size_t lane, int64_t rows, double ms) {
        cursor = lane + 1;
        if (policy != PrefillPolicy::Adaptive) return;
        decode_due_ms = ms;
        // A checkpoint cut or a last partial slice is not a throughput sample.
        if (rows >= bulk_floor()) ms_per_row = ms / rows;
    }
    void verified(double ms, bool decoded) {
        window_ms = ms;
        decode_due_ms = decoded ? std::max(0.0, decode_due_ms - ms) : 0.0;
    }

    PrefillPolicy policy = PrefillPolicy::Adaptive;
    bool chunk_text = false;
    int64_t short_read = 0;
    int pack_ms = 200;
private:
    int64_t bulk_floor() const { return std::max<int64_t>(kernels::kVerifyNarrowT, short_read); }
    struct DecodeCost { int64_t windows = 0, outputs = 0; double ms = 0; };
    DecodeCost decode[kernels::kVerifyMaxT + 1][kernels::kVerifyNarrowT + 1]{};
    size_t cursor = 0;
    double ms_per_row = 0, window_ms = 0, decode_due_ms = 0;
};

} // namespace strata::program
