// include/strata/core/kv_pool.hpp - one pinned host KV pool shared by every session (--kv-pool-tokens).
//
// With KV streaming (--kv-resident) every QSA layer of every session keeps the authoritative K/V of all its cells
// in pinned host memory. Sized per session at the full context, N batch slots plus the main session pin
// (N + 1) x the context's K/V although the conversations together rarely fill it. The pool pins `tokens` cells per
// QSA layer once, and a session holds only the chunks its conversation has reached.
//
// A chunk is 1024 blocks (4096 cells). Chunk c of the pool is the same block range in every QSA layer's arrays,
// so one table per session (logical chunk -> pool chunk, kv_stream.hpp's KvHostPools::chunk) serves all its
// layers. Entries the session has not reserved point at a spare TRASH chunk: a write past the reservation lands
// there instead of in another session's cells, and nothing reads it back.
//
// The pool only hands out and takes back chunks. Who gives way when it runs out is the server loop's call
// (generate.cpp): an idle slot's cached conversation first, then the request that needs the room.
#pragma once

#include "strata/core/kv_chunks.hpp"
#include "strata/core/session.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace strata::core {

class KvPool {
public:
    static constexpr int kChunkShift = 10;   ///< 1024 blocks per chunk

    KvPool() = default;
    KvPool(const KvPool&) = delete;
    KvPool& operator=(const KvPool&) = delete;

    /// Detached ownership of pool chunks. Only the engine thread can change or destroy an owner.
    using Reservation = KvChunkMap::Reservation;

    /// Grow a detached reservation to cover [0, cells), rounded to chunks. No device upload.
    /// False leaves it unchanged; a nonempty reservation cannot be used with another pool.
    bool reserve(Reservation& reservation, int64_t cells);
    bool reserve(Reservation& reservation, int64_t cells, const KvChunkMap::Prefix& prefix, int64_t shared_cells);
    /// Transfer chunk ownership to an attached, empty table with sufficient chunk capacity.
    bool bind(Reservation& reservation, const SessionState& ss);
    /// Transfer chunk ownership out of an attached table and point that table at trash.
    /// For both transfers the caller must first finish all outstanding uses of the lane's table and KV.
    /// Only host KV chunk ownership moves, not the lane's resident cache or conversation state.
    bool park(const SessionState& ss, Reservation& reservation);
    void release(Reservation& reservation) noexcept;
    int64_t reserved_cells(const Reservation& reservation) const;
    /// Read-only chunk mapping for a host snapshot. Valid until the reservation changes ownership.
    std::span<const int32_t> host_chunks(const Reservation& r) const { return map_.chunks(r); }

    /// Pins the pool for the streamed QSA layers of `ref`: `tokens` per layer rounded up to whole chunks,
    /// plus the trash chunk. A budget smaller than that backing store is refused before pinning any of it.
    bool init(const ModelGeometry& g, const SessionState& ref, int64_t tokens, std::string& error,
              uint64_t budget_bytes = UINT64_MAX);
    bool active() const { return map_.active(); }
    /// Set before initialization; sharing is only supported with INT8 streamed KV.
    void set_share_prefix(bool enabled) { share_prefix_ = enabled; }
    bool sharing() const { return share_prefix_; }
    /// One fixed-size INT8 GPU window per layer, shared by the ordered CUDA target path.
    bool init_gpu(const ModelGeometry& g, const SessionState& ref, std::string& error);
    bool gpu_active() const { return gpu_ != nullptr; }
    uint64_t gpu_bytes() const;
    /// Map an idle lane immediately before bind. Only common physical host chunks can
    /// supply a completed index prefix; the writable suffix and spare are always private.
    bool map_request(SessionState& ss, const Reservation& r, int64_t cells, std::string& error, uint64_t* vram_needed);

    /// Gives the session's streamed QSA states the pool's arrays and the session's own chunk table, everything
    /// pointed at the trash chunk. Before any graph that reads the states is captured (they bake the pointers in).
    bool attach(SessionState& ss, std::string& error);

    /// Backs cells [0, cells) of the session with pool chunks. False, with nothing changed, when the free chunks
    /// do not cover it.
    bool reserve(const SessionState& ss, int64_t cells);
    bool reserve(const SessionState& ss, int64_t cells, const KvChunkMap::Prefix& prefix, int64_t shared_cells);
    bool can_reserve(const SessionState& ss, int64_t cells, const KvChunkMap::Prefix& prefix, int64_t shared_cells,
                     const std::vector<const KvChunkMap::Prefix*>& releasing) const;
    /// Every chunk of the session back to the pool.
    void release(const SessionState& ss) { shrink(ss, 0); }
    /// The session's chunks past the one holding cell `cells - 1` back to the pool.
    void shrink(const SessionState& ss, int64_t cells);

    bool compatible(const KvChunkMap::Prefix& prefix) const { return sharing() && map_.compatible(prefix); }
    std::shared_ptr<const KvChunkMap::Prefix> retain(const QsaState& st, int64_t cells);
    /// Rebind completed chunks without shortening an existing full-request reservation.
    bool restore(const QsaState& st, const KvChunkMap::Prefix& prefix, int64_t cells);
    /// Exclusively back every chunk intersecting [first, end), incl. speculative writes.
    /// No-op if prefix sharing is disabled: the normal owner must still reserve capacity.
    bool prepare_write(const SessionState& ss, int64_t first, int64_t end);
    bool prepare_write(const QsaState& st, int64_t first, int64_t end);

    int64_t reserved_cells(const SessionState& ss) const;
    /// Capacity immediately freed by releasing only this owner (or these owners together).
    int64_t reclaimable_cells(const SessionState& ss) const;
    int64_t reclaimable_cells(const Reservation& r) const;
    int64_t reclaimable_cells(const std::vector<const KvChunkMap::Prefix*>& prefixes) const {
        return map_.reclaimable({}, prefixes) * chunk_cells();
    }
    int64_t reclaimable_cells(const std::vector<const SessionState*>& sessions,
                              const std::vector<const Reservation*>& reservations) const;
    int64_t free_cells() const { return map_.free_chunks() * chunk_cells(); }
    int64_t shared_cells() const { return map_.shared_chunks() * chunk_cells(); }
    int64_t total_cells() const { return map_.n_chunks() * chunk_cells(); }
    int64_t chunk_cells() const { return page_size_ << kChunkShift; }
    uint64_t pinned_bytes() const { return pinned_bytes_; }
    /// Counts changes to allocation or ownership so the server can publish current pool use.
    uint64_t version() const { return map_.version(); }

private:
    struct Table {
        const SessionState* ss = nullptr;
        int32_t* dev = nullptr;          ///< the kernels' copy (fixed address)
        KvChunkMap::Lane lane = 0;
    };
    const Table* find(const SessionState& ss) const;
    const Table* find(const QsaState& st) const;
    int64_t chunks_for(int64_t cells) const;
    bool share(const Table& t, int64_t cells, const KvChunkMap::Prefix& prefix, int64_t shared_cells);
    bool prepare_write(const Table& t, int64_t first, int64_t end);
    void copy_chunks(const std::vector<KvChunkMap::Copy>& copies) const;
    bool upload(const Table& t);
    void publish(const Table& t);

    struct GpuStorage;
    std::shared_ptr<GpuStorage> gpu_;

    KvChunkMap map_;
    bool share_prefix_ = false;
    int64_t page_size_ = 0;
    uint64_t pinned_bytes_ = 0;
    size_t codes_per_chunk_ = 0;
    size_t scales_per_chunk_ = 0;
    std::vector<QsaHostAllocation> layers_;   ///< by QSA ordinal - qsa_ord0_
    int64_t qsa_ord0_ = 0;
    std::vector<std::unique_ptr<Table>> tables_;
};

}  // namespace strata::core
