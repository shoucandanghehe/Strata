// CPU-only ownership of the pinned KV pool. Tables keep their addresses for captured graphs.
#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace strata::core {

class KvChunkMap {
    struct Storage;
public:
    using Lane = int;
    // A cache image owns references. Refcount mutations (including destruction) run on the engine thread.
    class Prefix {
    public:
        Prefix() = default;
        Prefix(const Prefix&) = delete;
        Prefix& operator=(const Prefix&) = delete;
        ~Prefix();
        // Give a shorter view its own ownership before the full prefix is released.
        std::shared_ptr<const Prefix> first(size_t count) const;
        const std::vector<int32_t>& chunks() const { return chunks_; }
        size_t bytes() const { return sizeof(Prefix) + chunks_.capacity() * sizeof(int32_t); }
    private:
        friend class KvChunkMap;
        std::shared_ptr<Storage> storage_;
        std::vector<int32_t> chunks_;
    };
    // The same ownership as an attached lane, without a fixed mapping table.
    class Reservation {
    public:
        Reservation() = default;
        Reservation(Reservation&& other) noexcept;
        Reservation& operator=(Reservation&& other) noexcept;
        Reservation(const Reservation&) = delete;
        Reservation& operator=(const Reservation&) = delete;
        ~Reservation();
    private:
        friend class KvChunkMap;
        void clear() noexcept;
        std::shared_ptr<Storage> storage_;
        std::vector<int32_t> chunks_;
    };
    using Copy = std::pair<int32_t, int32_t>; // old physical chunk -> new physical chunk

    ~KvChunkMap();
    void init(int64_t n_chunks);
    bool active() const;
    Lane add_lane(int64_t logical_chunks);
    int64_t lanes() const { return (int64_t) lanes_.size(); }
    bool reserve(Lane lane, int64_t need, bool* changed = nullptr);
    bool shrink(Lane lane, int64_t keep);
    bool swap(Lane a, Lane b);
    bool reserve(Reservation& r, int64_t need);
    bool bind(Reservation& r, Lane lane);
    bool park(Lane lane, Reservation& r);
    void release(Reservation& r) noexcept;
    std::span<const int32_t> chunks(const Reservation& r) const;

    // Only completed chunks belong in a prefix. The caller stores a partial final chunk privately.
    std::shared_ptr<const Prefix> retain(Lane lane, int64_t whole_chunks);
    bool compatible(const Prefix& prefix) const;
    // Replace [0, whole_chunks) by shared references and privately back the rest through `need`.
    // Like prepare_write, exhaustion is transactional. Copies must land before publishing the device table.
    bool share(Lane lane, const Prefix& prefix, int64_t whole_chunks, int64_t need,
               std::vector<Copy>& copies, bool* changed = nullptr);
    bool share(Reservation& r, const Prefix& prefix, int64_t whole_chunks, int64_t need,
               std::vector<Copy>& copies);
    bool can_share(Lane lane, const Prefix& prefix, int64_t whole_chunks, int64_t need,
                    const std::vector<Lane>& releasing = {},
                    const std::vector<const Prefix*>& prefixes = {}) const;
    // Exclusively back every chunk in [first, end); includes reservation through end.
    bool prepare_write(Lane lane, int64_t first, int64_t end, std::vector<Copy>& copies,
                       bool* changed = nullptr);
    int64_t write_need(Lane lane, int64_t first, int64_t end, const std::vector<Lane>& releasing = {},
                        const std::vector<const Prefix*>& prefixes = {}) const;
    // Actual unique physical chunks released by the whole set, not the sum of each lane's held count.
    int64_t reclaimable(const std::vector<Lane>& lanes, const std::vector<const Prefix*>& prefixes = {},
                        const std::vector<const Reservation*>& reservations = {}) const;
    int64_t reclaimable(Lane lane) const;
    int64_t reclaimable(const Reservation& r) const;
    int64_t references() const;
    int64_t owners(int32_t physical) const;

    int64_t held(Lane lane) const { return lanes_[(size_t) lane]->held; }
    int64_t logical(Lane lane) const { return (int64_t) lanes_[(size_t) lane]->table.size(); }
    const int32_t* table(Lane lane) const { return lanes_[(size_t) lane]->table.data(); }
    int64_t free_chunks() const;
    // Count each physical chunk once, including references held by cache images and detached requests.
    int64_t shared_chunks() const;
    int64_t n_chunks() const;
    int32_t trash() const { return (int32_t) n_chunks(); }
    uint64_t version() const;
    // One entry per physical chunk plus the permanently unbacked trash chunk. Only a fresh
    // allocation changes its generation; sharing and transferring an owner preserve it.
    std::span<const uint64_t> generations() const { return storage_->generation; }

private:
    struct LaneData {
        std::vector<int32_t> table;
        int64_t held = 0;
    };
    struct Storage {
        std::vector<int64_t> refs;
        std::vector<uint64_t> generation;
        std::vector<int32_t> free;
        uint64_t version = 0;
        int32_t take();
        void drop(int32_t physical);
    };
    struct SharePlan {
        std::vector<int64_t> refs;
        std::vector<int32_t> free, table;
        std::vector<int32_t> allocated;
        std::vector<Copy> copies;
    };
    bool share_fits(const Prefix& prefix, int64_t count, int64_t need, int64_t logical) const;
    bool plan_share(std::span<const int32_t> held, const Prefix& prefix, int64_t count, int64_t need,
                    std::span<const int64_t> removed, SharePlan& plan) const;
    void commit_share(SharePlan& plan, std::vector<Copy>& copies);
    std::span<const int32_t> chunks(Lane lane) const { return {table(lane), (size_t) held(lane)}; }
    int64_t reclaimable(std::span<const int32_t> held) const;
    std::vector<int64_t> released_refs(const std::vector<Lane>& lanes, const std::vector<const Prefix*>& prefixes,
                                      Lane exclude = -1) const;
    std::shared_ptr<Storage> storage_;
    std::vector<std::unique_ptr<LaneData>> lanes_;
};

} // namespace strata::core
