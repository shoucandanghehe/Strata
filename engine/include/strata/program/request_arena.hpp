#pragma once

#include "strata/core/vmm.hpp"
#include "strata/kernels/window_limits.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::program {

// Graphs can outlive a request. Keep its address range, not its physical pages.
// The launcher's initial sessions already own a carve; later sessions use states_.
class RequestArena {
public:
    bool reserve(int initial, uint64_t bytes, int64_t positions) {
        initial_ = initial;
        gran_ = core::vmm_granularity();
        if (!gran_) return false;
        state_pages_ = pages(bytes);
        const auto extra = kernels::kBatchMaxSlots - initial;
        if (extra > 0 && !states_.reserve(extra * state_pages_ * gran_)) return false;
        if (!positions) return true;
        // Three int32 coordinates per token. Align each request's start to a page.
        stride_ = pages(positions * sizeof(int32_t)) * gran_ / sizeof(int32_t);
        return positions_.reserve(kernels::kBatchMaxSlots * stride_ * 3 * sizeof(int32_t));
    }

    int32_t* positions() const { return reinterpret_cast<int32_t*>(positions_.base()); }
    int64_t stride() const { return stride_; }
    uint64_t state_bytes() const { return state_pages_ * gran_; }

    void* map_state(int id) {
        const int64_t first = (id - initial_) * state_pages_;
        if (!states_.map_range(first, first + state_pages_, [] { return core::VmmChunk{}; })) return nullptr;
        return states_.base() + first * gran_;
    }

    // Only map through the current write extent. An image request has its own
    // MRoPE coordinates; a text request reads the shared host identity sequence.
    bool extend_positions(int id, int64_t cells, const std::vector<int32_t>& coords, std::string& error) {
        if (!stride_) return true;
        const size_t end = std::min(coords.size(), (size_t) (cells + kernels::kVerifyMaxT) * 3);
        size_t& start = uploaded_[id];
        if (start >= end) return true;
        const int64_t first = id * position_pages();
        if (!positions_.map_range(first + pages(start * sizeof(int32_t)), first + pages(end * sizeof(int32_t)),
                                  [] { return core::VmmChunk{}; })) return false;
        auto* dst = positions() + id * stride_ * 3;
        auto rc = cudaMemcpy(dst + start, coords.data() + start, (end - start) * sizeof(int32_t), cudaMemcpyHostToDevice);
        if (rc == cudaSuccess) rc = cudaStreamSynchronize(nullptr);
        if (rc != cudaSuccess) { error = cudaGetErrorString(rc); return false; }
        start = end;
        return true;
    }

    // The caller has drained prefill, verify, commit and draft before retiring a request.
    bool release(int id) {
        uploaded_[id] = 0;
        if (stride_ && !discard(positions_, id * position_pages(), position_pages())) return false;
        return id < initial_ || discard(states_, (id - initial_) * state_pages_, state_pages_);
    }

private:
    int64_t pages(uint64_t bytes) const { return (int64_t) ((bytes + gran_ - 1) / gran_); }
    int64_t position_pages() const { return stride_ * 3 * sizeof(int32_t) / gran_; }
    static bool discard(core::VmmRange& range, int64_t first, int64_t count) {
        for (int64_t i = first; i < first + count; ++i) {
            if (!range.mapped(i)) continue;
            const auto page = range.unmap(i);
            if (!page) return false;
            core::vmm_chunk_free(page);
        }
        return true;
    }

    core::VmmRange states_, positions_;
    uint64_t gran_ = 0;
    int initial_ = 0;
    int64_t state_pages_ = 0, stride_ = 0;
    size_t uploaded_[kernels::kBatchMaxSlots]{};
};

} // namespace strata::program
