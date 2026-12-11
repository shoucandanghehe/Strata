// src/core/kv_pool.cpp - see include/strata/core/kv_pool.hpp.
#include "strata/core/kv_pool.hpp"
#include "strata/core/on_device.hpp"

#include "strata/kernels/kv_q8.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace strata::core {

int64_t KvPool::chunks_for(int64_t cells) const {
    cells = std::max<int64_t>(cells, 0);
    const int64_t chunk = chunk_cells();
    return cells / chunk + (cells % chunk != 0);
}

bool KvPool::reserve(Reservation& r, int64_t cells) {
    return active() && cells >= 0 && map_.reserve(r, chunks_for(cells));
}

bool KvPool::reserve(Reservation& r, int64_t cells, const KvChunkMap::Prefix& prefix, int64_t shared_cells) {
    if (!compatible(prefix) || shared_cells < 0 || shared_cells > cells) return false;
    const int64_t need = std::max<int64_t>((int64_t) map_.chunks(r).size(), chunks_for(cells));
    std::vector<KvChunkMap::Copy> copies;
    if (!map_.share(r, prefix, shared_cells / chunk_cells(), need, copies)) return false;
    copy_chunks(copies);
    return true;
}

bool KvPool::bind(Reservation& r, const SessionState& ss) {
    const Table* t = find(ss);
    if (!t) return false;
    const auto before = version();
    if (!map_.bind(r, t->lane)) return false;
    if (version() != before) publish(*t);
    return true;
}

bool KvPool::park(const SessionState& ss, Reservation& r) {
    const Table* t = find(ss);
    if (!t) return false;
    const auto before = version();
    if (!map_.park(t->lane, r)) return false;
    if (version() != before) publish(*t);
    return true;
}

void KvPool::release(Reservation& r) noexcept { map_.release(r); }

int64_t KvPool::reserved_cells(const Reservation& r) const {
    return (int64_t) map_.chunks(r).size() * chunk_cells();
}

bool KvPool::init(const ModelGeometry& g, const SessionState& ref, int64_t tokens, std::string& error,
                  uint64_t budget_bytes) {
    page_size_ = strata::kernels::qsa_real_shapes().page_size;
    const int64_t n = chunks_for(tokens);
    if (n <= 0) { error = "kv pool: no tokens"; return false; }
    const int64_t pages = (n + 1) << kChunkShift;   // + the trash chunk
    if (sharing()) {
        bool streamed = false;
        for (int64_t j = 0; j < ref.qsa_alloc; ++j) {
            const QsaState& st = ref.qsa_states[ref.qsa_ord0 + j];
            if (st.kv_mode != 1) continue;
            if (!st.kv_int8 || st.kv_q4 || st.kv_hybrid) {
                error = "kv pool: prefix sharing requires INT8 streamed K/V";
                return false;
            }
            streamed = true;
        }
        if (!streamed) { error = "kv pool: prefix sharing requires streamed K/V"; return false; }
        const size_t rows = (size_t) chunk_cells() * g.n_head_kv;
        codes_per_chunk_ = rows * g.head_dim;
        scales_per_chunk_ = rows * (g.head_dim / strata::kernels::KV_Q8_GROUP) * sizeof(uint16_t);
    }
    if (budget_bytes != UINT64_MAX) {
        for (int64_t j = 0; j < ref.qsa_alloc; ++j) {
            const QsaState& st = ref.qsa_states[ref.qsa_ord0 + j];
            if (st.kv_mode != 1) continue;
            const uint64_t bytes = qsa_host_alloc_bytes(g, st, pages);
            if (!bytes || bytes > budget_bytes) {
                error = "kv pool: --host-cache-mib is too small for --kv-pool-tokens";
                return false;
            }
            budget_bytes -= bytes;
        }
    }
    qsa_ord0_ = ref.qsa_ord0;
    layers_.assign((size_t) ref.qsa_alloc, QsaHostAllocation{});
    const uint64_t before = qsa_kv_host_bytes();
    for (int64_t j = 0; j < ref.qsa_alloc; ++j) {
        const QsaState& st = ref.qsa_states[ref.qsa_ord0 + j];
        if (st.kv_mode != 1) continue;   // a layer kept whole in VRAM has no host copy
        if (!qsa_host_alloc(g, st, pages, layers_[(size_t) j])) {
            error = "kv pool: cannot pin the pool's K/V";
            return false;
        }
    }
    pinned_bytes_ = qsa_kv_host_bytes() - before;
    map_.init(n);
    return true;
}

struct KvPool::GpuStorage {
    struct Layer {
        int8_t *k = nullptr, *v = nullptr;
        uint16_t *ks = nullptr, *vs = nullptr;
        strata::kernels::KvStreamMap map;
        uint64_t* slot_generation = nullptr;
    };
    std::vector<Layer> layers;
    uint64_t* generations = nullptr;
    uint8_t* arena = nullptr;
    uint64_t bytes = 0;
    int device = -1;
    ~GpuStorage() {
        const OnDevice on(device);
        if (arena) cudaFree(arena);
    }
};

uint64_t KvPool::gpu_bytes() const { return gpu_ ? gpu_->bytes : 0; }

bool KvPool::init_gpu(const ModelGeometry& g, const SessionState& ref, std::string& error) {
    if (!sharing() || !active() || !ref.qsa_residency || !tables_.empty() || gpu_ ||
        map_.n_chunks() + 1 > (INT32_MAX >> kChunkShift)) {
        error = "GPU KV pool requires an unattached elastic INT8 host pool with int32 block IDs";
        return false;
    }
    auto storage = std::make_shared<GpuStorage>();
    storage->layers.resize(layers_.size());
    const int64_t blocks = (map_.n_chunks() + 1) << kChunkShift;
    const int64_t slots = ref.qsa_states[ref.qsa_primary()].n_slots;
    const int64_t selection = g.idx_top_k + g.idx_block - 1;
    if (slots < (selection + page_size_ - 1) / page_size_ + 1) {
        error = "GPU KV pool: --kv-resident cannot cover one QSA selection";
        return false;
    }
    const uint64_t codes = (uint64_t) slots * page_size_ * g.n_head_kv * g.head_dim;
    const uint64_t scales = codes / strata::kernels::KV_Q8_GROUP;
    // Size and carve the same layout. Only the small physical directory is proportional
    // to host capacity. There is no max-context device index in this arena.
    auto carve = [&] {
        uint64_t used = 0;
        auto take = [&](auto*& p, uint64_t n) {
            if (storage->arena) p = reinterpret_cast<std::remove_reference_t<decltype(p)>>(storage->arena + used);
            used = (used + n * sizeof(*p) + 15) & ~uint64_t(15);
        };
        take(storage->generations, map_.generations().size());
        for (auto& l : storage->layers) {
            take(l.k, codes); take(l.v, codes);
            take(l.ks, scales); take(l.vs, scales);
            l.map.n_blocks = blocks;
            l.map.n_slots = slots;
            take(l.map.page_table, blocks);
            take(l.map.slot_block, slots);
            take(l.map.slot_stamp, slots);
            take(l.map.slot_ref, slots);
            take(l.map.miss_block, slots);
            take(l.map.miss_slot, slots);
            take(l.map.ctl, strata::kernels::kKvCtlInts);
            take(l.slot_generation, slots);
        }
        return used;
    };
    storage->bytes = carve();
    if (cudaGetDevice(&storage->device) != cudaSuccess ||
        cudaMalloc((void**) &storage->arena, storage->bytes) != cudaSuccess) {
        error = "GPU KV pool: cannot allocate the global resident window";
        return false;
    }
    carve();
    for (const auto& l : storage->layers) strata::kernels::kv_stream_reset(l.map, nullptr);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        error = "GPU KV pool: directory initialization failed";
        return false;
    }
    gpu_ = std::move(storage);
    return true;
}

const KvPool::Table* KvPool::find(const SessionState& ss) const {
    for (const auto& t : tables_) if (t->ss == &ss) return t.get();
    return nullptr;
}
const KvPool::Table* KvPool::find(const QsaState& st) const {
    for (const auto& t : tables_) if (t->dev == st.host.chunk) return t.get();
    return nullptr;
}

bool KvPool::upload(const Table& t) {
    const size_t bytes = (size_t) map_.logical(t.lane) * sizeof(int32_t);
    // Both generations and chunk translations are graph inputs. Drain previous readers
    // before overwriting either array; publish them together to non-blocking streams.
    if (gpu_ && (cudaDeviceSynchronize() != cudaSuccess ||
                 cudaMemcpy(gpu_->generations, map_.generations().data(), map_.generations().size_bytes(),
                            cudaMemcpyHostToDevice) != cudaSuccess)) return false;
    if (cudaMemcpy(t.dev, map_.table(t.lane), bytes, cudaMemcpyHostToDevice) != cudaSuccess) return false;
    // A pageable H2D upload can return after staging; non-blocking graph streams must see the new table.
    return !sharing() || cudaDeviceSynchronize() == cudaSuccess;
}

void KvPool::publish(const Table& t) {
    if (!upload(t)) {
        std::fprintf(stderr, "strata: kv pool: chunk table upload failed\n");
        std::exit(1);   // the kernels would write through a table the movers disagree with
    }
}

bool KvPool::attach(SessionState& ss, std::string& error) {
    if (!active() || find(ss) != nullptr) { error = "kv pool: not initialized, or the session is attached already"; return false; }
    if (ss.qsa_ord0 != qsa_ord0_ || ss.qsa_alloc != (int64_t) layers_.size()) {
        error = "kv pool: the session's QSA layers differ from the pool's";
        return false;
    }
    for (int64_t j = 0; j < ss.qsa_alloc; ++j) {
        const QsaState& st = ss.qsa_states[ss.qsa_ord0 + j];
        if (gpu_ && (!ss.qsa_residency || st.kv_mode != 1 ||
                     st.n_slots != gpu_->layers[(size_t) j].map.n_slots)) {
            error = "GPU KV pool: incompatible elastic lane";
            return false;
        }
        if (st.kv_mode != 1) continue;
        if (!layers_[(size_t) j].pools.present()) { error = "kv pool: a streamed layer the pool has no K/V for"; return false; }
        if (sharing() && (!st.kv_int8 || st.kv_q4 || st.kv_hybrid)) {
            error = "kv pool: prefix sharing requires INT8 streamed K/V";
            return false;
        }
    }
    auto t = std::make_unique<Table>();
    t->ss = &ss;
    t->lane = map_.add_lane(chunks_for(ss.max_cells));
    if (cudaMalloc((void**) &t->dev, (size_t) map_.logical(t->lane) * sizeof(int32_t)) != cudaSuccess || !upload(*t)) {
        if (t->dev) (void) cudaFree(t->dev);
        error = "kv pool: cannot allocate a chunk table";
        return false;
    }
    for (int64_t j = 0; j < ss.qsa_alloc; ++j) {
        QsaState& st = ss.qsa_states[ss.qsa_ord0 + j];
        if (st.kv_mode != 1) continue;
        const auto& allocation = layers_[(size_t) j];
        st.host = allocation.pools;
        st.host_cpu_base = allocation.cpu_base;
        st.host_device_base = allocation.device_base;
        st.host_allocation_bytes = allocation.bytes;
        st.host.chunk = t->dev;
        st.host.chunk_host = map_.table(t->lane);
        st.host.chunk_shift = kChunkShift;
        st.prefix_pool = sharing() ? this : nullptr;
        if (gpu_) {
            const auto& l = gpu_->layers[(size_t) j];
            st.k_q = l.k; st.v_q = l.v;
            st.k_scale = l.ks; st.v_scale = l.vs;
            st.host.gpu = {l.map.page_table, l.map.slot_block, l.slot_generation, gpu_->generations};
            st.map = l.map;
            st.map.page_table = st.page_table;   // selected logical block -> slot, private until attention
            st.map.n_blocks = st.n_pages;
        }
    }
    tables_.push_back(std::move(t));
    return true;
}

bool KvPool::reserve(const SessionState& ss, int64_t cells) {
    const Table* t = find(ss);
    if (!t) return false;
    bool changed = false;
    if (!map_.reserve(t->lane, chunks_for(cells), &changed)) return false;
    if (changed) publish(*t);
    return true;
}

void KvPool::shrink(const SessionState& ss, int64_t cells) {
    const Table* t = find(ss);
    if (t && map_.shrink(t->lane, chunks_for(cells))) publish(*t);
}

int64_t KvPool::reserved_cells(const SessionState& ss) const {
    const Table* t = find(ss);
    return t ? map_.held(t->lane) * chunk_cells() : 0;
}

int64_t KvPool::reclaimable_cells(const SessionState& ss) const {
    const Table* t = find(ss);
    return t ? map_.reclaimable(t->lane) * chunk_cells() : 0;
}

int64_t KvPool::reclaimable_cells(const Reservation& r) const {
    return map_.reclaimable(r) * chunk_cells();
}

int64_t KvPool::reclaimable_cells(const std::vector<const SessionState*>& sessions,
                                  const std::vector<const Reservation*>& reservations) const {
    std::vector<KvChunkMap::Lane> lanes;
    lanes.reserve(sessions.size());
    for (const SessionState* ss : sessions) {
        const Table* t = find(*ss);
        if (t) lanes.push_back(t->lane);
    }
    return map_.reclaimable(lanes, {}, reservations) * chunk_cells();
}

bool KvPool::reserve(const SessionState& ss, int64_t cells, const KvChunkMap::Prefix& prefix, int64_t shared_cells) {
    const Table* t = find(ss);
    return t && share(*t, cells, prefix, shared_cells);
}

bool KvPool::can_reserve(const SessionState& ss, int64_t cells, const KvChunkMap::Prefix& prefix, int64_t shared_cells,
                         const std::vector<const KvChunkMap::Prefix*>& releasing) const {
    const Table* t = find(ss);
    if (!t || !compatible(prefix) || shared_cells < 0 || shared_cells > cells) return false;
    const int64_t need = std::max(chunks_for(cells), map_.held(t->lane));
    return map_.can_share(t->lane, prefix, shared_cells / chunk_cells(), need, {}, releasing);
}

bool KvPool::share(const Table& t, int64_t cells, const KvChunkMap::Prefix& prefix, int64_t shared_cells) {
    if (!compatible(prefix) || shared_cells < 0 || shared_cells > cells) return false;
    const int64_t need = std::clamp(chunks_for(cells), map_.held(t.lane), map_.logical(t.lane));
    if (gpu_ && t.ss->qsa_states[t.ss->qsa_primary()].idx_shared_bytes) {
        const auto count = std::min<int64_t>({shared_cells / chunk_cells(), map_.held(t.lane),
                                              (int64_t) prefix.chunks().size()});
        const auto* current = map_.table(t.lane);
        const int64_t common = std::mismatch(current, current + count, prefix.chunks().begin()).first - current;
        if (!session_prepare_index_write(*t.ss, common * chunk_cells())) return false;
    }
    std::vector<KvChunkMap::Copy> copies;
    bool changed = false;
    if (!map_.share(t.lane, prefix, shared_cells / chunk_cells(), need, copies, &changed)) return false;
    copy_chunks(copies);
    if (changed) publish(t);
    return true;
}

std::shared_ptr<const KvChunkMap::Prefix> KvPool::retain(const QsaState& st, int64_t cells) {
    const Table* t = sharing() ? find(st) : nullptr;
    return t && cells >= 0 ? map_.retain(t->lane, cells / chunk_cells()) : nullptr;
}

bool KvPool::restore(const QsaState& st, const KvChunkMap::Prefix& prefix, int64_t cells) {
    const Table* t = sharing() ? find(st) : nullptr;
    return t && share(*t, cells, prefix, cells);
}

bool KvPool::prepare_write(const SessionState& ss, int64_t first, int64_t end) {
    if (!sharing()) return true;
    const Table* t = find(ss);
    return t && prepare_write(*t, first, end);
}

bool KvPool::prepare_write(const QsaState& st, int64_t first, int64_t end) {
    if (!sharing()) return true;
    const Table* t = find(st);
    return t && prepare_write(*t, first, end);
}

bool KvPool::prepare_write(const Table& t, int64_t first, int64_t end) {
    if (end <= first) return true;
    if (gpu_ && !session_prepare_index_write(*t.ss, std::max<int64_t>(first, 0))) return false;
    bool changed = false;
    std::vector<KvChunkMap::Copy> copies;
    if (!map_.prepare_write(t.lane, std::max<int64_t>(first, 0) / chunk_cells(), chunks_for(end), copies, &changed))
        return false;
    copy_chunks(copies);
    if (changed) publish(t);
    return true;
}

void KvPool::copy_chunks(const std::vector<KvChunkMap::Copy>& copies) const {
    if (copies.empty()) return;
    // The host copy is authoritative, but its last GPU write may still be in flight.
    const cudaError_t status = cudaDeviceSynchronize();
    if (status != cudaSuccess) {
        std::fprintf(stderr, "strata: KV prefix pool synchronize failed: %s\n", cudaGetErrorString(status));
        std::exit(1);
    }
    for (const auto& h : layers_) {
        if (!h.pools.present()) continue;
        const std::pair<const void*, size_t> arrays[] = {
            {h.pools.k_q, codes_per_chunk_}, {h.pools.v_q, codes_per_chunk_},
            {h.pools.k_scale, scales_per_chunk_}, {h.pools.v_scale, scales_per_chunk_}};
        for (const auto& [alias, bytes] : arrays) {
            const auto offset = reinterpret_cast<uintptr_t>(alias) - reinterpret_cast<uintptr_t>(h.device_base);
            uint8_t* const base = h.cpu_base + offset;
            for (const auto& [from, to] : copies)
                std::memcpy(base + (size_t) to * bytes, base + (size_t) from * bytes, bytes);
        }
    }
}

}  // namespace strata::core
