#include "strata/core/kv_chunks.hpp"

#include <algorithm>
#include <numeric>

namespace strata::core {

KvChunkMap::~KvChunkMap() {
    for (Lane l = 0; l < (Lane) lanes_.size(); ++l) shrink(l, 0);
}
int32_t KvChunkMap::Storage::take() {
    const int32_t c = free.back();
    free.pop_back();
    ++refs[(size_t) c];
    ++generation[(size_t) c];
    return c;
}
void KvChunkMap::Storage::drop(int32_t c) {
    if (--refs[(size_t) c] == 0) free.push_back(c);
}
KvChunkMap::Prefix::~Prefix() {
    if (!storage_) return;
    for (auto c : chunks_) storage_->drop(c);
    if (!chunks_.empty()) ++storage_->version;
}
std::shared_ptr<const KvChunkMap::Prefix> KvChunkMap::Prefix::first(size_t count) const {
    if (!storage_ || count > chunks_.size()) return nullptr;
    auto out = std::make_shared<Prefix>();
    out->chunks_.assign(chunks_.begin(), chunks_.begin() + count);
    out->storage_ = storage_;
    for (auto c : out->chunks_) ++storage_->refs[(size_t) c];
    if (count) ++storage_->version;
    return out;
}
KvChunkMap::Reservation::Reservation(Reservation&& other) noexcept {
    *this = std::move(other);
}
KvChunkMap::Reservation& KvChunkMap::Reservation::operator=(Reservation&& other) noexcept {
    if (this != &other) {
        clear();
        chunks_.swap(other.chunks_);
        storage_ = std::move(other.storage_);
    }
    return *this;
}
KvChunkMap::Reservation::~Reservation() { clear(); }
void KvChunkMap::Reservation::clear() noexcept {
    if (!storage_) return;
    for (auto it = chunks_.rbegin(); it != chunks_.rend(); ++it) storage_->drop(*it);
    ++storage_->version;
    chunks_.clear();
    storage_.reset();
}
void KvChunkMap::init(int64_t n) {
    for (Lane l = 0; l < (Lane) lanes_.size(); ++l) shrink(l, 0);
    lanes_.clear();
    storage_ = std::make_shared<Storage>();
    storage_->refs.assign((size_t) std::max<int64_t>(n, 0), 0);
    storage_->generation.assign(storage_->refs.size() + 1, 0);
    storage_->free.reserve((size_t) n_chunks()); // drop() never allocates, including on destruction
    for (int64_t c = n_chunks() - 1; c >= 0; --c) storage_->free.push_back((int32_t) c);
}
bool KvChunkMap::active() const { return n_chunks() > 0; }
int64_t KvChunkMap::n_chunks() const { return storage_ ? (int64_t) storage_->refs.size() : 0; }
int64_t KvChunkMap::free_chunks() const { return storage_ ? (int64_t) storage_->free.size() : 0; }
int64_t KvChunkMap::shared_chunks() const {
    if (!storage_) return 0;
    return std::count_if(storage_->refs.begin(), storage_->refs.end(), [](int64_t refs) { return refs > 1; });
}
uint64_t KvChunkMap::version() const { return storage_ ? storage_->version : 0; }
int64_t KvChunkMap::references() const {
    return storage_ ? std::accumulate(storage_->refs.begin(), storage_->refs.end(), int64_t(0)) : 0;
}
int64_t KvChunkMap::owners(int32_t c) const { return storage_->refs[(size_t) c]; }

KvChunkMap::Lane KvChunkMap::add_lane(int64_t logical_chunks) {
    auto l = std::make_unique<LaneData>();
    l->table.assign((size_t) std::max<int64_t>(logical_chunks, 0), trash());
    lanes_.push_back(std::move(l));
    return (Lane) lanes_.size() - 1;
}
bool KvChunkMap::reserve(Lane lane, int64_t need, bool* changed) {
    if (changed) *changed = false;
    LaneData& l = *lanes_[(size_t) lane];
    need = std::clamp<int64_t>(need, 0, (int64_t) l.table.size());
    if (need <= l.held) return true;
    if (need - l.held > free_chunks()) return false;
    for (; l.held < need; ++l.held) l.table[(size_t) l.held] = storage_->take();
    ++storage_->version;
    if (changed) *changed = true;
    return true;
}
bool KvChunkMap::shrink(Lane lane, int64_t keep) {
    LaneData& l = *lanes_[(size_t) lane];
    keep = std::max<int64_t>(keep, 0);
    if (l.held <= keep) return false;
    for (int64_t c = l.held - 1; c >= keep; --c) {
        storage_->drop(l.table[(size_t) c]);
        l.table[(size_t) c] = trash();
    }
    l.held = keep;
    ++storage_->version;
    return true;
}
bool KvChunkMap::swap(Lane a, Lane b) {
    if (a == b) return false;
    LaneData& la = *lanes_[(size_t) a];
    LaneData& lb = *lanes_[(size_t) b];
    if (la.table.size() != lb.table.size()) return false;
    std::swap_ranges(la.table.begin(), la.table.end(), lb.table.begin());
    std::swap(la.held, lb.held);
    ++storage_->version;
    return true;
}

bool KvChunkMap::reserve(Reservation& r, int64_t need) {
    if (!active() || need < 0 || (r.storage_ && r.storage_ != storage_)) return false;
    const int64_t held = (int64_t) r.chunks_.size();
    if (need <= held) return true;
    if (need - held > free_chunks()) return false;
    r.chunks_.reserve((size_t) need);
    while ((int64_t) r.chunks_.size() < need) r.chunks_.push_back(storage_->take());
    r.storage_ = storage_;
    ++storage_->version;
    return true;
}
bool KvChunkMap::bind(Reservation& r, Lane lane) {
    LaneData& l = *lanes_[(size_t) lane];
    if (l.held || (r.storage_ && r.storage_ != storage_) || r.chunks_.size() > l.table.size()) return false;
    if (r.chunks_.empty()) return true;
    std::copy(r.chunks_.begin(), r.chunks_.end(), l.table.begin());
    l.held = (int64_t) r.chunks_.size();
    r.chunks_.clear(); // transfer, not release
    r.storage_.reset();
    ++storage_->version;
    return true;
}
bool KvChunkMap::park(Lane lane, Reservation& r) {
    LaneData& l = *lanes_[(size_t) lane];
    if (r.storage_) return false;
    if (!l.held) return true;
    r.chunks_.assign(l.table.begin(), l.table.begin() + l.held);
    r.storage_ = storage_;
    std::fill_n(l.table.begin(), l.held, trash());
    l.held = 0;
    ++storage_->version;
    return true;
}
void KvChunkMap::release(Reservation& r) noexcept {
    if (r.storage_ == storage_) r.clear();
}
std::span<const int32_t> KvChunkMap::chunks(const Reservation& r) const {
    return r.storage_ == storage_ ? std::span<const int32_t>(r.chunks_) : std::span<const int32_t>{};
}

std::shared_ptr<const KvChunkMap::Prefix> KvChunkMap::retain(Lane lane, int64_t count) {
    const LaneData& l = *lanes_[(size_t) lane];
    if (count < 0 || count > l.held) return {};
    auto out = std::make_shared<Prefix>();
    out->chunks_.assign(l.table.begin(), l.table.begin() + count);
    out->storage_ = storage_;
    for (auto c : out->chunks_) ++storage_->refs[(size_t) c];
    if (count) ++storage_->version;
    return out;
}
bool KvChunkMap::compatible(const Prefix& p) const { return storage_ && p.storage_ == storage_; }
int64_t KvChunkMap::write_need(Lane lane, int64_t first, int64_t end, const std::vector<Lane>& releasing,
                              const std::vector<const Prefix*>& prefixes) const {
    const LaneData& l = *lanes_[(size_t) lane];
    end = std::clamp<int64_t>(end, 0, (int64_t) l.table.size());
    first = std::clamp<int64_t>(first, 0, end);
    int64_t n = std::max<int64_t>(0, end - l.held);
    const auto removed = releasing.empty() && prefixes.empty() ? std::vector<int64_t>{}
                                                               : released_refs(releasing, prefixes, lane);
    for (int64_t c = first; c < std::min(end, l.held); ++c) {
        const int32_t physical = l.table[(size_t) c];
        int64_t refs = owners(physical);
        if (!removed.empty()) refs -= removed[(size_t) physical];
        n += refs > 1;
    }
    return n;
}
bool KvChunkMap::prepare_write(Lane lane, int64_t first, int64_t end, std::vector<Copy>& copies, bool* changed) {
    copies.clear();
    if (changed) *changed = false;
    LaneData& l = *lanes_[(size_t) lane];
    end = std::clamp<int64_t>(end, 0, (int64_t) l.table.size());
    first = std::clamp<int64_t>(first, 0, end);
    const int64_t slots = write_need(lane, first, end);
    if (!slots) return true;
    if (slots > free_chunks()) return false;
    copies.reserve((size_t) (slots - std::max<int64_t>(0, end - l.held)));
    bool grew = false;
    reserve(lane, end, &grew);
    for (int64_t c = first; c < end; ++c) {
        const int32_t old = l.table[(size_t) c];
        if (owners(old) == 1) continue;
        const int32_t fresh = storage_->take();
        storage_->drop(old);
        l.table[(size_t) c] = fresh;
        copies.emplace_back(old, fresh);
    }
    if (!copies.empty()) ++storage_->version;
    if (changed) *changed = grew || !copies.empty();
    return true;
}
bool KvChunkMap::share_fits(const Prefix& p, int64_t count, int64_t need, int64_t logical) const {
    return compatible(p) && count >= 0 && count <= (int64_t) p.chunks_.size() && need >= count && need <= logical;
}
bool KvChunkMap::plan_share(std::span<const int32_t> held, const Prefix& p, int64_t count, int64_t need,
                            std::span<const int64_t> removed, SharePlan& plan) const {
    plan.refs = storage_->refs;
    plan.free = storage_->free;
    plan.free.reserve((size_t) n_chunks());
    plan.table.resize((size_t) need, trash());
    std::copy_n(held.begin(), std::min<int64_t>(need, (int64_t) held.size()), plan.table.begin());
    for (size_t c = 0; c < removed.size(); ++c) {
        plan.refs[c] -= removed[c];
        if (removed[c] && plan.refs[c] == 0) plan.free.push_back((int32_t) c);
    }
    auto& refs = plan.refs;
    auto& free = plan.free;
    auto& table = plan.table;
    auto& copies = plan.copies;
    copies.reserve((size_t) (need - count));
    const int64_t old_held = (int64_t) held.size();
    for (int64_t c = old_held - 1; c >= need; --c) {
        const int32_t old = held[(size_t) c];
        if (--refs[(size_t) old] == 0) free.push_back(old);
    }
    for (int64_t c = 0; c < count; ++c) {
        const int32_t old = table[(size_t) c], src = p.chunks_[(size_t) c];
        if (old == src) continue;
        ++refs[(size_t) src];
        if (c < old_held && --refs[(size_t) old] == 0) free.push_back(old);
        table[(size_t) c] = src;
    }
    for (int64_t c = count; c < need; ++c) {
        const int32_t old = table[(size_t) c];
        if (c < old_held && refs[(size_t) old] == 1) continue;
        if (free.empty()) return false;
        const int32_t fresh = free.back(); free.pop_back();
        plan.allocated.push_back(fresh);
        ++refs[(size_t) fresh];
        if (c < old_held) { --refs[(size_t) old]; copies.emplace_back(old, fresh); }
        table[(size_t) c] = fresh;
    }
    return true;
}
void KvChunkMap::commit_share(SharePlan& plan, std::vector<Copy>& copies) {
    // A prefix replacement can free and immediately recycle a chunk in the same transaction.
    for (int32_t c : plan.allocated) ++storage_->generation[(size_t) c];
    storage_->refs.swap(plan.refs);
    storage_->free.swap(plan.free);
    copies = std::move(plan.copies);
    ++storage_->version;
}
bool KvChunkMap::can_share(Lane lane, const Prefix& p, int64_t count, int64_t need,
                           const std::vector<Lane>& releasing, const std::vector<const Prefix*>& prefixes) const {
    if (!share_fits(p, count, need, logical(lane)) ||
        std::find(prefixes.begin(), prefixes.end(), &p) != prefixes.end()) return false;
    SharePlan plan;
    const auto removed = releasing.empty() && prefixes.empty() ? std::vector<int64_t>{}
                                                                : released_refs(releasing, prefixes, lane);
    return plan_share(chunks(lane), p, count, need, removed, plan);
}
bool KvChunkMap::share(Lane lane, const Prefix& p, int64_t count, int64_t need,
                       std::vector<Copy>& copies, bool* changed) {
    copies.clear();
    if (changed) *changed = false;
    LaneData& l = *lanes_[(size_t) lane];
    if (!share_fits(p, count, need, logical(lane))) return false;
    if (need == l.held && std::equal(p.chunks_.begin(), p.chunks_.begin() + count, l.table.begin()) &&
        reclaimable(chunks(lane).subspan((size_t) count)) == need - count) return true;
    SharePlan plan;
    if (!plan_share(chunks(lane), p, count, need, {}, plan)) return false;
    commit_share(plan, copies);
    std::copy(plan.table.begin(), plan.table.end(), l.table.begin());
    std::fill(l.table.begin() + need, l.table.begin() + std::max(need, l.held), trash());
    l.held = need;
    if (changed) *changed = true;
    return true;
}
bool KvChunkMap::share(Reservation& r, const Prefix& p, int64_t count, int64_t need,
                       std::vector<Copy>& copies) {
    copies.clear();
    if ((r.storage_ && r.storage_ != storage_) || !share_fits(p, count, need, n_chunks())) return false;
    if (need == (int64_t) r.chunks_.size() && std::equal(p.chunks_.begin(), p.chunks_.begin() + count, r.chunks_.begin()) &&
        reclaimable(chunks(r).subspan((size_t) count)) == need - count) return true;
    SharePlan plan;
    if (!plan_share(r.chunks_, p, count, need, {}, plan)) return false;
    commit_share(plan, copies);
    r.chunks_.swap(plan.table);
    r.storage_ = need ? storage_ : nullptr;
    return true;
}
std::vector<int64_t> KvChunkMap::released_refs(const std::vector<Lane>& lanes,
                                             const std::vector<const Prefix*>& prefixes, Lane exclude) const {
    std::vector<int64_t> removed((size_t) n_chunks(), 0);
    std::vector<bool> seen(lanes_.size(), false);
    for (Lane id : lanes) {
        if (id == exclude || seen[(size_t) id]) continue;
        seen[(size_t) id] = true;
        const LaneData& l = *lanes_[(size_t) id];
        for (int64_t c = 0; c < l.held; ++c) ++removed[(size_t) l.table[(size_t) c]];
    }
    for (size_t i = 0; i < prefixes.size(); ++i) {
        const Prefix* p = prefixes[i];
        if (!compatible(*p) || std::find(prefixes.begin(), prefixes.begin() + i, p) != prefixes.begin() + i) continue;
        for (int32_t physical : p->chunks_) ++removed[(size_t) physical];
    }
    return removed;
}
int64_t KvChunkMap::reclaimable(const std::vector<Lane>& lanes, const std::vector<const Prefix*>& prefixes,
                               const std::vector<const Reservation*>& reservations) const {
    auto removed = released_refs(lanes, prefixes);
    for (auto it = reservations.begin(); it != reservations.end(); ++it) {
        if (std::find(reservations.begin(), it, *it) != it) continue;
        for (int32_t physical : chunks(**it)) ++removed[(size_t) physical];
    }
    int64_t n = 0;
    for (size_t c = 0; c < removed.size(); ++c) n += removed[c] && removed[c] == storage_->refs[c];
    return n;
}
int64_t KvChunkMap::reclaimable(std::span<const int32_t> held) const {
    return std::count_if(held.begin(), held.end(), [this](int32_t c) { return owners(c) == 1; });
}
int64_t KvChunkMap::reclaimable(Lane lane) const { return reclaimable(chunks(lane)); }
int64_t KvChunkMap::reclaimable(const Reservation& r) const { return reclaimable(chunks(r)); }

} // namespace strata::core
