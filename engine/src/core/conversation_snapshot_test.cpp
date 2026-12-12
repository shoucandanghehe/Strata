#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/conversation_file.hpp"
#include "strata/core/kv_pool.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <string>
#include <cstdlib>
#include <limits>
#include <new>
#include <utility>
#include <vector>

// The cumulative bytes requested on the exchange thread upper-bound its
// transient live allocations, even when a temporary buffer is freed in-call.
static thread_local bool count_exchange_allocations = false;
static thread_local size_t exchange_allocated_bytes = 0;
void* operator new(std::size_t n) {
    if (count_exchange_allocations) exchange_allocated_bytes += n;
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete(p); }

using namespace strata::core;
using namespace strata::kernels;

namespace {
// STRATA_CKPT_ASYNC=1 (the ctest entries conversation_snapshot_test_ckpt_async / _vram_slots): the checkpoint's GDN bytes land in
// the background; the test reads them at once, so it joins after each save (the engine's readers join before they read)
template <class... A> bool ckpt_save(A&&... a) {
    const bool ok = conversation_checkpoint_save(std::forward<A>(a)...);
    conversation_checkpoint_join(nullptr);
    return ok;
}
template <class... A> bool snap_save(A&&... a) {
    const bool ok = conversation_snapshot_save(std::forward<A>(a)...);
    conversation_checkpoint_join(nullptr);
    return ok;
}
}  // namespace

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}
void cuda_check(cudaError_t e) {
    if (e != cudaSuccess) { std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e)); std::exit(1); }
}
struct Fixture {
    ModelGeometry g;
    QsaState state;
    std::vector<void*> device, host;
    std::array<void*,5> sources{};
    std::array<size_t,5> sizes{};

    template<class T> void alloc(T*& p, size_t n, bool pinned = false) {
        if (!n) return;
        void* raw = nullptr;
        if (pinned) {
            cuda_check(cudaHostAlloc(&raw, n, cudaHostAllocMapped));
            host.push_back(raw);
            void* mapped = nullptr;
            cuda_check(cudaHostGetDevicePointer(&mapped, raw, 0));
            p = static_cast<T*>(mapped);
        } else {
            cuda_check(cudaMalloc(&raw, n)); device.push_back(raw); p = static_cast<T*>(raw);
        }
    }
    Fixture(int fmt, int mode, bool single_host = false, int64_t pages = 24, ModelGeometry geometry = {})
        : g(geometry) {
        auto& st = state;
        st.kv_mode = mode; st.kv_int8 = fmt==kKvInt8; st.kv_q4 = fmt==kKvQ4; st.kv_hybrid = fmt==3;
        st.n_pages = pages; st.n_slots = mode ? 4 : st.n_pages;
        st.max_cells = st.n_pages * 4; st.idx_pooled_rows = mode==2 ? 2 : st.max_cells/4+2;
        const size_t per = fmt==kKvQ4 ? kv_q4_bytes_per_head((int)g.head_dim) : g.head_dim*((st.kv_int8 || st.kv_hybrid) ? 1:2);
        const size_t rows = st.max_cells*g.n_head_kv, slot_rows = st.n_slots*4*g.n_head_kv;
        sizes = {rows*per, rows*per, fmt==kKvInt8 ? rows*(g.head_dim/64)*2:0,
                 fmt==kKvInt8 ? rows*(g.head_dim/64)*2:0, (size_t)st.idx_pooled_rows*g.idx_key_dim*4};
        if (fmt==3)
            sizes = {rows*per, rows*kv_q4_bytes_per_head((int)g.head_dim), rows*(g.head_dim/64)*2, 0,
                     (size_t)st.idx_pooled_rows*g.idx_key_dim*4};
        std::array<void*,4> mapped{};
        if (mode && single_host) {
            size_t total=0;
            for (size_t i=0;i<4;++i) total+=sizes[i];
            void* cpu=nullptr; void* alias=nullptr;
            cuda_check(cudaHostAlloc(&cpu,total,cudaHostAllocMapped));
            host.push_back(cpu);
            cuda_check(cudaHostGetDevicePointer(&alias,cpu,0));
            st.host_cpu_base=static_cast<uint8_t*>(cpu);
            st.host_device_base=static_cast<uint8_t*>(alias);
            st.host_allocation_bytes=total;
            size_t at=0;
            for (size_t i=0;i<4;++i) {
                if (sizes[i]) mapped[i]=static_cast<uint8_t*>(alias)+at;
                at+=sizes[i];
            }
        }
        if (fmt==3) {
            alloc(st.k_q,sizes[0]); alloc(st.v_q4,sizes[1]); alloc(st.k_scale,sizes[2]);
            sources[0]=st.k_q; sources[1]=st.v_q4; sources[2]=st.k_scale;
        } else if (fmt==kKvQ4) {
            alloc(st.k_q4,slot_rows*per); alloc(st.v_q4,slot_rows*per);
            if (mode && single_host) {st.host.k_q4=static_cast<uint8_t*>(mapped[0]); st.host.v_q4=static_cast<uint8_t*>(mapped[1]);}
            else if (mode) {alloc(st.host.k_q4,sizes[0],true); alloc(st.host.v_q4,sizes[1],true);}
            sources[0]=mode?st.host.k_q4:st.k_q4; sources[1]=mode?st.host.v_q4:st.v_q4;
        } else if (fmt==kKvInt8) {
            alloc(st.k_q,slot_rows*per); alloc(st.v_q,slot_rows*per);
            alloc(st.k_scale,slot_rows*(g.head_dim/64)*2); alloc(st.v_scale,slot_rows*(g.head_dim/64)*2);
            if (mode && single_host) {
                st.host.k_q=static_cast<int8_t*>(mapped[0]); st.host.v_q=static_cast<int8_t*>(mapped[1]);
                st.host.k_scale=static_cast<uint16_t*>(mapped[2]); st.host.v_scale=static_cast<uint16_t*>(mapped[3]);
            } else if (mode) {
                alloc(st.host.k_q,sizes[0],true); alloc(st.host.v_q,sizes[1],true);
                alloc(st.host.k_scale,sizes[2],true); alloc(st.host.v_scale,sizes[3],true);
            }
            sources[0]=mode?st.host.k_q:st.k_q; sources[1]=mode?st.host.v_q:st.v_q;
            sources[2]=mode?st.host.k_scale:st.k_scale; sources[3]=mode?st.host.v_scale:st.v_scale;
        } else {
            alloc(st.k_pool,slot_rows*per); alloc(st.v_pool,slot_rows*per);
            if (mode && single_host) {st.host.k_pool=static_cast<uint16_t*>(mapped[0]); st.host.v_pool=static_cast<uint16_t*>(mapped[1]);}
            else if (mode) {alloc(st.host.k_pool,sizes[0],true); alloc(st.host.v_pool,sizes[1],true);}
            sources[0]=mode?st.host.k_pool:st.k_pool; sources[1]=mode?st.host.v_pool:st.v_pool;
        }
        alloc(st.idx_pooled,sizes[4]); sources[4]=st.idx_pooled;
        st.idx_pooled_allocation=st.idx_pooled; st.idx_pooled_allocation_bytes=sizes[4];
        alloc(st.page_table,st.n_pages*4);
        if (mode==1) {
            auto& m=st.map;
            m.page_table=st.page_table; m.n_blocks=st.n_pages; m.n_slots=st.n_slots;
            alloc(m.slot_block,st.n_slots*4); alloc(m.slot_stamp,st.n_slots*4); alloc(m.slot_ref,st.n_slots*4);
            alloc(m.miss_block,st.n_slots*4); alloc(m.miss_slot,st.n_slots*4); alloc(m.ctl,kKvCtlInts*4);
        } else if (mode==2) {
            kv_ring_table(st.page_table,st.n_pages,st.n_slots,nullptr);
        }
    }
    void fill(uint8_t salt) {
        for (size_t i=0;i<sources.size();++i) {
            std::vector<uint8_t> data(sizes[i]);
            for (size_t j=0;j<data.size();++j) data[j]=(uint8_t)(salt+i*31+j*7+j/257);
            if (!data.empty()) cuda_check(cudaMemcpy(sources[i],data.data(),data.size(),cudaMemcpyDefault));
        }
    }
    void fill_after(uint8_t salt, int64_t first_dirty) {
        for (size_t i=0;i<sources.size();++i) {
            const size_t offset = i == 4 ? size_t(first_dirty/4)*g.idx_key_dim*4
                                         : (sizes[i]/size_t(state.max_cells))*size_t((first_dirty/4)*4);
            if (sizes[i] > offset)
                cuda_check(cudaMemset(static_cast<uint8_t*>(sources[i])+offset, salt, sizes[i]-offset));
        }
    }
    ~Fixture() { for (void* p:device) cudaFree(p); for (void* p:host) cudaFreeHost(p); }
};
bool equal(const ConversationKv& a,const ConversationKv& b) {
    return a.k==b.k && a.v==b.v && a.k_scale==b.k_scale && a.v_scale==b.v_scale && a.pooled==b.pooled;
}

void full_swap(int fmt, size_t a_tokens, size_t b_tokens) {
    Fixture main(fmt,1,true), draft(fmt,2,true);
    auto& g=main.g;
    g.n_layers=4; g.n_expert=256;
    g.ssm_state_size=2; g.ssm_v_heads=2; g.ssm_conv_channels=8;
    SessionState ss;
    ss.max_cells=96; ss.qsa_states=&main.state; ss.layer_hi=g.n_layers;
    ss.gdn_alloc=g.n_gdn_layers(); ss.qsa_alloc=g.n_qsa_layers();
    std::string err;
    ConversationStateSizes sizes;
    check(conversation_state_sizes(g,sizes,err),"exchange state sizes");
    main.alloc(ss.gdn_state,sizes.gdn); main.alloc(ss.ple_hist,sizes.ple);
    main.alloc(main.state.idx_tail,sizes.tail); main.alloc(main.state.idx_dead,sizes.dead);
    main.alloc(main.state.idx_block_pos,sizes.block_pos);
    auto ids_for=[](size_t n,int32_t base) {
        std::vector<int32_t> ids(n);
        for (size_t i=0;i<n;++i) ids[i]=base+(int32_t)i;
        return ids;
    };
    const auto ids_a=ids_for(a_tokens,100), ids_b=ids_for(b_tokens,1000);
    const std::vector<ConversationImageKey> imgs_a{{2,123}}, imgs_b{{2,456}};
    auto fill=[&](uint8_t salt, size_t tokens) {
        main.fill(salt); draft.fill(salt);
        for (const auto& [p,n] : std::vector<std::pair<void*,size_t>>{
                 {ss.gdn_state,sizes.gdn},{ss.ple_hist,sizes.ple},{main.state.idx_tail,sizes.tail},
                 {main.state.idx_dead,sizes.dead},{main.state.idx_block_pos,sizes.block_pos}})
            cuda_check(cudaMemset(p,salt,n));
        cuda_check(cudaMemcpy(main.state.idx_pooled+(tokens/4)*g.idx_key_dim,main.state.idx_dead,
                              sizes.dead,cudaMemcpyDeviceToDevice));
        cuda_check(cudaDeviceSynchronize());
    };
    auto capture=[&](uint8_t salt, const std::vector<int32_t>& ids,
                     const std::vector<ConversationImageKey>& imgs, bool cvec, SavedConversation& image) {
        fill(salt,ids.size());
        ConversationCheckpoint cp;
        cp.ids.assign(ids.begin(),ids.begin()+3); cp.imgs=imgs; cp.used=salt; cp.pinned=true;
        cp.plan.chunk=5; cp.plan.from=1; cp.plan.to=3; cp.plan.lend=7;
        cp.plan.pipe=0.5; cp.plan.single=true; cp.plan.chunked=true;
        check(ckpt_save(cp,ss,g,err),"exchange fixture checkpoint");
        const std::vector<ConversationCheckpoint> checkpoints{cp};
        const ConversationView view{ids,imgs,checkpoints,cvec};
        check(snap_save(image,view,ss,g,draft.state,err),"exchange fixture snapshot");
    };
    auto same=[&](const SavedConversation& x,const SavedConversation& y) {
        if (x.geometry!=y.geometry || x.cvec!=y.cvec || x.live.ids!=y.live.ids || x.live.imgs!=y.live.imgs ||
            x.live.gdn!=y.live.gdn || x.live.ple!=y.live.ple || x.live.tails!=y.live.tails ||
            x.live.dead!=y.live.dead || x.live.block_pos!=y.live.block_pos || x.kv.size()!=y.kv.size() ||
            x.checkpoints.size()!=y.checkpoints.size()) return false;
        for (size_t i=0;i<x.kv.size();++i) if (!equal(x.kv[i],y.kv[i])) return false;
        for (size_t i=0;i<x.checkpoints.size();++i) {
            const auto& a=x.checkpoints[i]; const auto& b=y.checkpoints[i];
            if (a.ids!=b.ids || a.imgs!=b.imgs || a.gdn!=b.gdn || a.ple!=b.ple || a.tails!=b.tails ||
                a.dead!=b.dead || a.block_pos!=b.block_pos || a.used!=b.used || a.pinned!=b.pinned ||
                a.plan.chunk!=b.plan.chunk || a.plan.from!=b.plan.from || a.plan.to!=b.plan.to ||
                a.plan.lend!=b.plan.lend || a.plan.pipe!=b.plan.pipe || a.plan.single!=b.plan.single ||
                a.plan.chunked!=b.plan.chunked) return false;
        }
        return true;
    };
    SavedConversation incoming, expected_a, expected_b;
    capture(177,ids_b,imgs_b,false,incoming);
    expected_b=incoming;
    capture(13,ids_a,imgs_a,true,expected_a);
    ConversationCheckpoint later=expected_a.checkpoints.front();
    later.ids.assign(ids_a.begin(),ids_a.begin()+5);
    later.pinned=false;
    expected_a.checkpoints.push_back(std::move(later));
    const ConversationView view_a{ids_a,imgs_a,expected_a.checkpoints,true};
    const ConversationView view_b{ids_b,imgs_b,expected_b.checkpoints,false};
    constexpr size_t block=37;
    ConversationSwapPlan plan;
    if (fmt==kKvF16 && a_tokens==65 && b_tokens==65) {
        // The default uses the original capture/restore/retain path, with no exchange.
        const size_t disabled=conversation_cache_swap_block_bytes(conversation_cache_swap_default_block_mib);
        check(disabled==0 && !conversation_snapshot_swap_prepare(plan,incoming,view_a,ss,g,&draft.state,disabled,err),
              "default zero does not prepare an exchange");
        SavedConversation old_out, old_readback;
        check(snap_save(old_out,view_a,ss,g,draft.state,err) && same(old_out,expected_a),
              "default path captures the outgoing session and all checkpoints");
        ConversationCache old_cache(old_out.bytes()+incoming.bytes()+4096,2);
        check(old_cache.put(std::move(old_out)) &&
              conversation_snapshot_restore(incoming,ss,g,draft.state,err)==ConversationRestore::restored,
              "default path parks A and restores B");
        old_cache.retain(std::move(incoming.kv),int64_t(ids_b.size()),{},ids_b);
        check(old_cache.retained_bytes()>0 && snap_save(old_readback,view_b,ss,g,draft.state,err) &&
              same(old_readback,expected_b), "default path retains B's K/V after restoring it");
        check(conversation_snapshot_restore(expected_a,ss,g,draft.state,err)==ConversationRestore::restored,
              "return to A before testing the opt-in path");
        incoming=expected_b;
    }
    auto* alias_base=main.state.host_device_base;
    main.state.host_device_base=alias_base+1;
    check(!conversation_snapshot_swap_prepare(plan,incoming,view_a,ss,g,&draft.state,block,err),
          "refuse a host alias outside the recorded mapping");
    main.state.host_device_base=alias_base;
    const size_t index_bytes=main.state.idx_pooled_allocation_bytes;
    main.state.idx_pooled_allocation_bytes=0;
    check(!conversation_snapshot_swap_prepare(plan,incoming,view_a,ss,g,&draft.state,block,err),
          "refuse an index outside its recorded device allocation");
    main.state.idx_pooled_allocation_bytes=index_bytes;
    check(conversation_snapshot_swap_prepare(plan,incoming,view_a,ss,g,&draft.state,block,err),"prepare whole-session exchange");
    check(plan.held_bytes<incoming.bytes(),"shared B K/V is not charged a second time");
    const auto incoming_before=incoming;
    SavedConversation outgoing, readback;
    auto reject=[](size_t,size_t) { return false; };
    check(conversation_snapshot_swap(plan,incoming,outgoing,view_a,ss,g,block,reject,err)==ConversationSwap::unavailable,
          "refused admission falls back before exchange");
    check(same(incoming,incoming_before),"pre-write refusal preserves B despite reserved growth");
    check(snap_save(readback,view_a,ss,g,draft.state,err) && same(readback,expected_a),
          "pre-write refusal leaves A active");
    std::array<const uint8_t*,2> parked_address{};
    std::array<size_t,2> parked_capacity{};
    for (size_t i=0;i<2;++i) {
        incoming.kv[i].k.visit(0,1,[&](const uint8_t* p,size_t,size_t) { parked_address[i]=p; return true; });
        parked_capacity[i]=incoming.kv[i].k.bytes();
    }
    const auto* active_main=main.state.host_cpu_base;
    const auto* active_draft=draft.state.host_cpu_base;
    const auto* main_alias=main.state.host_device_base;
    const auto* draft_alias=draft.state.host_device_base;
    const auto* main_table=main.state.page_table;
    const auto* draft_table=draft.state.page_table;
    check(conversation_snapshot_swap_prepare(plan,incoming,view_a,ss,g,&draft.state,block,err),"prepare after refusal");
    const std::function<bool(size_t,size_t)> accept=[](size_t,size_t) { return true; };
    const bool measure_allocations = fmt==kKvF16 && a_tokens==65 && b_tokens==65;
    exchange_allocated_bytes = 0;
    count_exchange_allocations = measure_allocations;
    const auto swap_result = conversation_snapshot_swap(plan,incoming,outgoing,view_a,ss,g,block,accept,err);
    count_exchange_allocations = false;
    check(swap_result==ConversationSwap::swapped,"exchange A and B");
    if (measure_allocations) {
        size_t full_kv = 0;
        for (const auto& kv : expected_a.kv)
            full_kv += kv.k.size() + kv.v.size() + kv.k_scale.size() + kv.v_scale.size();
        check(full_kv > 0 && exchange_allocated_bytes > 0 && exchange_allocated_bytes <= plan.additional_bytes &&
              plan.additional_bytes - exchange_allocated_bytes < full_kv,
              "transient allocation upper bound leaves no room for a third full K/V image");
    }
    check(main.state.host_cpu_base==active_main && draft.state.host_cpu_base==active_draft &&
          main.state.host_device_base==main_alias && draft.state.host_device_base==draft_alias &&
          main.state.page_table==main_table && draft.state.page_table==draft_table,
          "exchange keeps CPU mappings, device aliases and page tables fixed");
    check(incoming.kv.empty(),"B no longer owns its old K/V segments");
    for (size_t i=0;i<2;++i) {
        outgoing.kv[i].k.visit(0,1,[&](const uint8_t* p,size_t,size_t) {
            check(p==parked_address[i],"outgoing image owns B's original segment"); return true;
        });
        if (a_tokens<=b_tokens) check(outgoing.kv[i].k.bytes()==parked_capacity[i],
                                       "no extra full K/V allocation when B has enough capacity");
    }
    check(same(outgoing,expected_a),"outgoing image retains A K/V and every checkpoint");
    check(outgoing.checkpoints.size()==2 && outgoing.checkpoints[0].pinned && outgoing.live.ids.size()==a_tokens,
          "all upstream checkpoints and the complete live session are retained");
    check(snap_save(readback,view_b,ss,g,draft.state,err) && same(readback,expected_b),
          "incoming B K/V and running state are active");
    check(ss.ple_prev[0]==ids_b[ids_b.size()-2] && ss.ple_prev[1]==ids_b.back(),"B PLE window restored");
    ConversationCache cache(outgoing.bytes()+incoming.bytes()+4096,2);
    SavedConversation other;
    other.live.ids={9999}; other.live.gdn.resize(64,1); other.cvec=false;
    check(cache.put(std::move(other)) && cache.can_fit(outgoing.bytes(),incoming.bytes()) &&
          cache.put_exchanged(std::move(outgoing),incoming.bytes()),"publish A without evicting the unrelated entry");
    check(cache.evictions()==0 && cache.size()==2 && cache.retained_bytes()==0,
          "successful publication has no retained B K/V");
    outgoing=cache.take(1);
    check(conversation_snapshot_restore(outgoing,ss,g,draft.state,err)==ConversationRestore::restored,
          "restore exchanged A");
    check(snap_save(readback,view_a,ss,g,draft.state,err) && same(readback,expected_a),"A/B/A round trip exact");

    if (fmt==kKvF16 && a_tokens==65 && b_tokens==65) {
        int mib=conversation_cache_swap_default_block_mib;
        check(parse_conversation_cache_swap_block_mib("1",mib),"parse a positive opt-in block");
        const size_t enabled=conversation_cache_swap_block_bytes(mib);
        incoming=expected_b;
        check(enabled==(size_t(1)<<20) &&
              conversation_snapshot_swap_prepare(plan,incoming,view_a,ss,g,&draft.state,enabled,err) &&
              conversation_snapshot_swap(plan,incoming,outgoing,view_a,ss,g,enabled,accept,err)==ConversationSwap::swapped &&
              same(outgoing,expected_a), "positive option enables the whole-session exchange");
        check(snap_save(readback,view_b,ss,g,draft.state,err) && same(readback,expected_b),
              "positive option restores B through exchange");
        check(conversation_snapshot_restore(outgoing,ss,g,draft.state,err)==ConversationRestore::restored,
              "return to A before the post-write fault test");
    }
    incoming=expected_b;
    check(conversation_snapshot_swap_prepare(plan,incoming,view_a,ss,g,&draft.state,block,err),"prepare post-write fault");
    auto fail_restore=[&](size_t,size_t) { incoming.live.dead.pop_back(); return true; };
    check(conversation_snapshot_swap(plan,incoming,outgoing,view_a,ss,g,block,fail_restore,err)==ConversationSwap::transfer_failed,
          "failure restoring B after exchange is fatal, not a fallback");
}

void full_session(int fmt, int mode, int experts) {
    Fixture main(fmt,mode), draft(fmt==3?kKvInt8:fmt,2);
    auto& g=main.g;
    g.n_layers=4; g.n_expert=experts;
    g.ssm_state_size=2; g.ssm_v_heads=2; g.ssm_conv_channels=8;
    if (std::getenv("STRATA_TEST_BIG_GDN")) { g.ssm_state_size=64; g.ssm_v_heads=64; }   // a GDN state over 1 MiB: the async checkpoint path
    SessionState ss;
    ss.max_cells=96; ss.qsa_states=&main.state;
    ss.layer_hi=g.n_layers; ss.gdn_alloc=g.n_gdn_layers(); ss.qsa_alloc=g.n_qsa_layers();   // the whole-model carve
    std::string err;
    ConversationStateSizes sizes;
    check(conversation_state_sizes(g,sizes,err),"whole-session geometry sizes");
    main.alloc(ss.gdn_state,sizes.gdn); main.alloc(ss.ple_hist,sizes.ple);
    main.alloc(main.state.idx_tail,sizes.tail); main.alloc(main.state.idx_dead,sizes.dead);
    main.alloc(main.state.idx_block_pos,sizes.block_pos);
    std::vector<int32_t> ids(65);
    for (size_t i=0;i<ids.size();++i) ids[i]=(int32_t)i+1;
    std::vector<ConversationImageKey> images;
    std::vector<ConversationCheckpoint> checkpoints;
    auto fill=[&](uint8_t salt) {
        main.fill(salt); draft.fill(salt);
        for (const auto& [p,n] : std::vector<std::pair<void*,size_t>>{
                 {ss.gdn_state,sizes.gdn},{ss.ple_hist,sizes.ple},{main.state.idx_tail,sizes.tail},
                 {main.state.idx_dead,sizes.dead},{main.state.idx_block_pos,sizes.block_pos}})
            cuda_check(cudaMemset(p,salt,n));
        // A real indexer maintains its spare pooled row as a copy of idx_dead.
        cuda_check(cudaMemcpy(main.state.idx_pooled+(ids.size()/4)*g.idx_key_dim,
                              main.state.idx_dead,sizes.dead,cudaMemcpyDeviceToDevice));
        cuda_check(cudaDeviceSynchronize());
    };
    fill(13);
    ConversationCheckpoint checkpoint;
    checkpoint.ids.assign(ids.begin(),ids.begin()+3);
    check(ckpt_save(checkpoint,ss,g,err),"save complete running checkpoint");
    checkpoint.used = 17;
    checkpoints.push_back(std::move(checkpoint));
    const ConversationView view{ids,images,checkpoints,true};
    SavedConversation a,b,restored;
    check(snap_save(a,view,ss,g,draft.state,err),"capture complete A");
    check(a.checkpoints[0].used == 17,"upstream checkpoint LRU stamp survives capture");
    fill(177);
    check(snap_save(b,view,ss,g,draft.state,err),"capture complete B");
    {
        // disk save path: metadata + streamed K/V give the same file as the captured image
        SavedConversation meta;
        std::vector<SessionKvSource> sources;
        check(conversation_snapshot_sources(meta,sources,view,ss,g,draft.state,err),"disk-save sources");
        check(meta.kv.empty() && sources.size()==b.kv.size(),"one source per K/V layer, none captured");
        const SessionFileIdentity id{1,2};
        namespace fs=std::filesystem;
        const fs::path dir=fs::temp_directory_path()/("strata-snap-test-"+std::to_string(experts)+"-"+
            std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(dir);
        const std::string p1=(dir/"streamed.bin").string(), p2=(dir/"captured.bin").string();
        auto slurp=[](const std::string& p){ std::ifstream f(p,std::ios::binary);
            return std::vector<char>((std::istreambuf_iterator<char>(f)),std::istreambuf_iterator<char>()); };
        size_t n1=0,n2=0;
        check(session_file_write(p1,meta,sources,id,n1,err),"streamed session write");
        check(session_file_write(p2,b,id,n2,err),"captured session write");
        SavedConversation x,y;
        check(session_file_read(p1,id,x,n1,err) && session_file_read(p2,id,y,n2,err) && n1==n2,"both files read");
        check(x.live.gdn==y.live.gdn && x.live.dead==y.live.dead && x.live.ids==y.live.ids &&
              x.checkpoints.size()==y.checkpoints.size() && equal(x.kv[0],y.kv[0]) && equal(x.kv.back(),y.kv.back()),
              "streamed file equals captured file");
        check(slurp(p1)==slurp(p2),"streamed file is byte-identical to the captured file");
        SavedConversation no_draft, meta_no_draft, loaded;
        std::vector<SessionKvSource> no_draft_sources;
        check(snap_save(no_draft,view,ss,g,nullptr,err),"capture without MTP");
        check(conversation_snapshot_sources(meta_no_draft,no_draft_sources,view,ss,g,nullptr,err),"disk sources without MTP");
        check(no_draft_sources.size()==no_draft.kv.size() && no_draft_sources.size()+1==b.kv.size(),"no phantom draft source");
        check(session_file_write(p1,meta_no_draft,no_draft_sources,id,n1,err) && session_file_write(p2,no_draft,id,n2,err),"write no-MTP sessions");
        check(slurp(p1)==slurp(p2),"streamed no-MTP file equals captured file");
        SessionReadLimits limits;
        check(conversation_session_read_limits(limits,ss,g,nullptr,96,1,err),"no-MTP runtime read bounds");
        check(session_file_read(p1,id,loaded,n1,err,limits),"read no-MTP file under runtime bounds");
        check(!conversation_snapshot_validate(loaded,ss,g,draft.state,err),"no-MTP file refused by MTP session");
        fill(91);
        check(conversation_snapshot_restore(loaded,ss,g,nullptr,err)==ConversationRestore::restored,"restore no-MTP disk file");
        SavedConversation checked;
        check(snap_save(checked,view,ss,g,nullptr,err) && checked.live.gdn==no_draft.live.gdn &&
              checked.live.dead==no_draft.live.dead && equal(checked.kv[0],no_draft.kv[0]),"no-MTP disk round trip exact");
        check(conversation_snapshot_restore(b,ss,g,draft.state,err)==ConversationRestore::restored,"restore original fixture after no-MTP disk check");
        std::error_code ec;
        fs::remove_all(dir,ec);
        auto empty_ids=std::vector<int32_t>{};
        const ConversationView none{empty_ids,images,checkpoints,true};
        check(!conversation_snapshot_sources(meta,sources,none,ss,g,draft.state,err),"empty session refused");
    }
    check(a.live.dead!=b.live.dead,"different opening-state spare keys in regression fixture");
    auto bad=a; bad.kv.back().k.pop_back();
    check(conversation_snapshot_restore(bad,ss,g,draft.state,err)==ConversationRestore::invalid,
          "reject invalid late draft before any main-layer write");
    check(snap_save(restored,view,ss,g,draft.state,err),"capture B after refused restore");
    check(restored.live.gdn==b.live.gdn && restored.live.dead==b.live.dead &&
          equal(restored.kv[0],b.kv[0]) && equal(restored.kv[1],b.kv[1]),"refusal preserves all tested state");
    check(conversation_snapshot_restore(a,ss,g,draft.state,err)==ConversationRestore::restored,"restore complete A");
    check(snap_save(restored,view,ss,g,draft.state,err),"capture restored A");
    check(restored.live.gdn==a.live.gdn && restored.live.ple==a.live.ple && restored.live.tails==a.live.tails &&
          restored.live.dead==a.live.dead && restored.live.block_pos==a.live.block_pos &&
          equal(restored.kv[0],a.kv[0]) && equal(restored.kv[1],a.kv[1]),"whole-session A/B/A exactness including spare key");
    check(ss.ple_prev[0]==64 && ss.ple_prev[1]==65,"PLE token window reconstructed");
    {
        // #2409: a restore writes into the session's own buffers. After the copy stream exists (the restores above made
        // it) a restore of either image allocates nothing on the card: free memory does not move (2 MiB allocation
        // granules; 4 MiB of slack for a desktop card's other programs).
        check(conversation_copy_stream_ready(0),"this thread has its copy stream after the first restore");
        cudaDeviceSynchronize();
        size_t before=0,after=0,total=0;
        check(cudaMemGetInfo(&before,&total)==cudaSuccess,"free memory before the repeated restores");
        for(int i=0;i<6;++i)
            check(conversation_snapshot_restore(i%2?b:a,ss,g,draft.state,err)==ConversationRestore::restored,"repeated restore");
        cudaDeviceSynchronize();
        check(cudaMemGetInfo(&after,&total)==cudaSuccess,"free memory after the repeated restores");
        check((long long)after+(4ll<<20)>=(long long)before,"six more restores allocate nothing on the card");
        check(conversation_snapshot_restore(a,ss,g,draft.state,err)==ConversationRestore::restored,"A is back");
    }
    {
        // a borrowed prefix (ConversationCache::borrows): the K/V of A's first tokens and A's checkpoint there, A
        // untouched - the same bytes as restoring A whole and rewinding to that checkpoint
        const int64_t at = (int64_t) a.checkpoints[0].ids.size();
        check(conversation_snapshot_restore(a,ss,g,draft.state,err)==ConversationRestore::restored,"restore A whole");
        check(conversation_checkpoint_restore(a.checkpoints[0],ss,g,err),"rewind it to its checkpoint");
        ConversationKv want_main,want_draft,got_main,got_draft;
        ConversationCheckpoint want_state,got_state;
        want_state.ids=got_state.ids=a.checkpoints[0].ids;
        check(conversation_kv_save(want_main,main.state,g,at,true,err) &&
              conversation_kv_save(want_draft,draft.state,g,at,false,err) &&
              ckpt_save(want_state,ss,g,err),"capture the rewound prefix");
        fill(201);   // another conversation in the session
        const SavedConversation untouched=a;
        check(conversation_snapshot_restore_prefix(a,(int64_t)a.live.ids.size()+1,ss,g,draft.state,err)==
                  ConversationRestore::invalid &&
              conversation_snapshot_restore_prefix(a,0,ss,g,draft.state,err)==ConversationRestore::invalid,
              "a prefix outside the image is refused");
        check(conversation_snapshot_restore_prefix(a,at,ss,g,draft.state,err)==ConversationRestore::restored,
              "restore A's prefix only");
        check(conversation_checkpoint_restore(a.checkpoints[0],ss,g,err),"mount the checkpoint over it");
        check(conversation_kv_save(got_main,main.state,g,at,true,err) &&
              conversation_kv_save(got_draft,draft.state,g,at,false,err) &&
              ckpt_save(got_state,ss,g,err),"capture the borrowed prefix");
        check(equal(got_main,want_main) && equal(got_draft,want_draft),
              "borrowed K/V equals the whole restore's prefix");
        check(got_state.gdn==want_state.gdn && got_state.ple==want_state.ple && got_state.tails==want_state.tails &&
              got_state.dead==want_state.dead && got_state.block_pos==want_state.block_pos,"the same running state");
        check(untouched.live.ids==a.live.ids && equal(untouched.kv[0],a.kv[0]) && equal(untouched.kv[1],a.kv[1]),
              "the parked image is unchanged");
    }
    for (int64_t dirty : {65, 3, 0}) {
        check(conversation_snapshot_restore(a,ss,g,draft.state,err)==ConversationRestore::restored,"restore growth fixture base");
        ConversationKvReuse reuse{a.kv,65,dirty};
        const uint8_t* original = nullptr;
        reuse.kv[0].k.visit(0,1,[&](const uint8_t* p,size_t,size_t){original=p;return true;});
        main.fill_after(91,dirty); draft.fill_after(91,std::max<int64_t>(0,dirty-1));
        cuda_check(cudaMemset(ss.gdn_state,91,sizes.gdn));
        ids.resize(70);
        for (size_t i=65;i<ids.size();++i) ids[i]=int32_t(i+1);
        cuda_check(cudaMemcpy(main.state.idx_pooled+(ids.size()/4)*g.idx_key_dim,
                              main.state.idx_dead,sizes.dead,cudaMemcpyDeviceToDevice));
        SavedConversation fresh,incremental;
        check(snap_save(fresh,view,ss,g,draft.state,err),"full capture reference after growth or rewind");
        size_t peak=0,reused=0;
        check(conversation_snapshot_capture_bytes(reuse,view,ss,g,draft.state,peak,err),"admit incremental capture peak");
        check(snap_save(incremental,view,ss,g,draft.state,err,std::move(reuse),&reused),"capture with retained pages");
        check(incremental.bytes() <= peak,"incremental allocation stays within admitted bound");
        check(incremental.live.gdn==fresh.live.gdn && incremental.live.ple==fresh.live.ple &&
              incremental.live.dead==fresh.live.dead && equal(incremental.kv[0],fresh.kv[0]) &&
              equal(incremental.kv[1],fresh.kv[1]),"incremental capture equals full capture after growth or rewind");
        check((dirty>=4)==(reused>0),"only complete unchanged pages or rows are retained");
        incremental.kv[0].k.visit(0,1,[&](const uint8_t* p,size_t,size_t){
            check(p==original,"growth never reallocates the retained payload");return true;
        });
        check(conversation_snapshot_restore(incremental,ss,g,draft.state,err)==ConversationRestore::restored,"restore segmented incremental snapshot");
        uint64_t fingerprint=0;
        check(conversation_kv_verify(incremental.kv.back(),draft.state,g,70,false,fingerprint,err),"incremental draft authoritative and ring read-back");
        ids.resize(65);
    }
    {
        // a layer split's later stage: the same image WITHOUT the draft layer's K/V (draft == nullptr)
        check(conversation_snapshot_restore(a,ss,g,draft.state,err)==ConversationRestore::restored,"restore A before stage images");
        size_t with_draft=0,without=0;
        check(conversation_snapshot_bytes(view,ss,g,draft.state,with_draft,err) &&
              conversation_snapshot_bytes(view,ss,g,nullptr,without,err) && without<with_draft,
              "a stage image's estimate leaves the draft out");
        SavedConversation stage,stage_b,stage_back;
        check(snap_save(stage,view,ss,g,nullptr,err),"capture a stage image");
        check(stage.kv.size()==a.kv.size()-1 && equal(stage.kv[0],a.kv[0]) && stage.live.gdn==a.live.gdn,
              "a stage image holds the session's own layers, no draft");
        check(stage.bytes()<a.bytes(),"a stage image is smaller by the draft ring");
        check(conversation_snapshot_validate(stage,ss,g,nullptr,err),"validate a stage image without a draft");
        check(!conversation_snapshot_validate(stage,ss,g,draft.state,err),"a stage image is refused where a draft is expected");
        check(!conversation_snapshot_validate(a,ss,g,nullptr,err),"an image with a draft is refused where none is expected");
        fill(201);
        check(snap_save(stage_b,view,ss,g,nullptr,err),"capture another stage state");
        check(conversation_snapshot_restore(a,ss,g,nullptr,err)==ConversationRestore::invalid,
              "restoring a draft image as a stage image is refused before any write");
        check(snap_save(stage_back,view,ss,g,nullptr,err) && stage_back.live.gdn==stage_b.live.gdn &&
              equal(stage_back.kv[0],stage_b.kv[0]),"the refusal left the stage untouched");
        check(conversation_snapshot_restore(stage,ss,g,nullptr,err)==ConversationRestore::restored,"restore a stage image");
        check(snap_save(stage_back,view,ss,g,nullptr,err) && stage_back.live.gdn==stage.live.gdn &&
              stage_back.live.dead==stage.live.dead && equal(stage_back.kv[0],stage.kv[0]),"stage A/B/A exactness");
        // its retained K/V: the next park copies only what changed, and equals a full capture
        ConversationKvReuse reuse{stage.kv,65,65,{}};
        SavedConversation fresh,incremental;
        size_t peak=0,reused=0;
        check(snap_save(fresh,view,ss,g,nullptr,err),"full stage capture reference");
        check(conversation_snapshot_capture_bytes(reuse,view,ss,g,nullptr,peak,err),"admit an incremental stage capture");
        check(snap_save(incremental,view,ss,g,nullptr,err,std::move(reuse),&reused),"incremental stage capture");
        check(reused>0 && incremental.bytes()<=peak && equal(incremental.kv[0],fresh.kv[0]) &&
              incremental.live.gdn==fresh.live.gdn,"an incremental stage capture reuses pages and equals a full one");
        SavedConversation split_image=stage;
        split_image.stage_images.push_back(stage);
        check(!conversation_snapshot_validate(split_image,ss,g,draft.state,err),
              "a layer split's image is refused by the whole-session form");
        ConversationKvReuse wrong{a.kv,65,65,{}};
        check(!conversation_snapshot_capture_bytes(wrong,view,ss,g,nullptr,peak,err),"a draft image's K/V is not a stage's reuse");
    }
    check(conversation_snapshot_restore(a,ss,g,draft.state,err)==ConversationRestore::restored,"restore A after stage images");
    check(conversation_checkpoint_restore(a.checkpoints[0],ss,g,err),"restore early running checkpoint");
    std::vector<uint8_t> spare(sizes.dead);
    cuda_check(cudaMemcpy(spare.data(),main.state.idx_pooled,sizes.dead,cudaMemcpyDeviceToHost));
    check(spare==a.checkpoints[0].dead,"checkpoint rebuilds spare row over a later completed block");
    check(ss.ple_prev[0]==2 && ss.ple_prev[1]==3,"checkpoint PLE token window");
}

void pooled_snapshots() {
    constexpr int64_t chunk = 4LL << KvPool::kChunkShift;
    constexpr int64_t cells = 2 * chunk;
    Fixture a(kKvInt8, 1, false, cells / 4);
    Fixture b(kKvInt8, 1, false, cells / 4);
    Fixture resident(kKvInt8, 0, false, cells / 4);
    SessionState lane_a{}, lane_b{};
    lane_a.max_cells = lane_b.max_cells = cells;
    lane_a.qsa_alloc = lane_b.qsa_alloc = 1;
    lane_a.qsa_states = &a.state;
    lane_b.qsa_states = &b.state;
    KvPool pool;
    std::string err;
    check(pool.init(a.g, lane_a, 2 * cells, err), "allocate the test KV pool");
    check(pool.attach(lane_a, err) && pool.attach(lane_b, err), "attach the test lanes");
    check(pool.reserve(lane_a, chunk) && pool.reserve(lane_b, chunk) &&
          pool.reserve(lane_a, cells) && pool.reserve(lane_b, cells) && pool.free_cells() == 0,
          "interleave two lanes' chunks until the physical pool is full");
    check(a.state.host.contiguous(0, a.state.n_pages) == chunk / 4 &&
          b.state.host.contiguous(0, b.state.n_pages) == chunk / 4, "both lanes are physically noncontiguous");

    resident.fill(13);
    ConversationKv want_a, want_b, got;
    check(conversation_kv_save(want_a, resident.state, a.g, cells, true, err), "capture resident A reference");
    check(conversation_kv_restore(want_a, a.state, a.g, cells, true, err), "restore A through a pooled layout");
    resident.fill(177);
    check(conversation_kv_save(want_b, resident.state, a.g, cells, true, err), "capture distinct resident B reference");
    check(conversation_kv_copy(resident.state, b.state, a.g, cells, true, err), "copy resident B to its pooled lane");
    cuda_check(cudaDeviceSynchronize());
    check(conversation_kv_save(got, b.state, a.g, cells, true, err) && equal(got,want_b), "read B through its chunk table");
    check(conversation_kv_save(got, a.state, a.g, cells, true, err) && equal(got,want_a), "writing B did not touch A");
    check(conversation_kv_copy(a.state, resident.state, a.g, cells, true, err), "copy pooled A back to resident memory");
    cuda_check(cudaDeviceSynchronize());
    check(conversation_kv_save(got, resident.state, a.g, cells, true, err) && equal(got,want_a), "resident A is restored byte for byte");

    SessionKvSource source;
    check(conversation_kv_source(source, a.state, a.g, cells, true, err), "prepare a pooled disk source");
    const size_t start = want_a.k.size() / 2 - 11;
    std::array<uint8_t,31> from_pool{}, from_image{};
    check(source.read(0,start,from_pool.data(),from_pool.size()) &&
          want_a.k.read(from_image.data(),start,from_image.size()) && from_pool == from_image,
          "disk source reads an unaligned range crossing the physical chunk boundary");
    const int64_t prefix = chunk + 4;
    ConversationKv want_prefix;
    check(conversation_kv_save(want_prefix, resident.state, a.g, prefix, true, err), "capture a resident reference prefix");
    check(conversation_kv_restore_prefix(want_a, b.state, a.g, cells, prefix, true, err),
          "restore a prefix across the pooled chunk boundary");
    cuda_check(cudaDeviceSynchronize());
    check(conversation_kv_save(got, b.state, a.g, prefix, true, err) && equal(got,want_prefix),
          "prefix restoration into another pooled lane preserves every byte");

    KvPool::Reservation parked, competitor;
    const auto version_full = pool.version();
    const auto* source_table = a.state.host.chunk;
    const auto* target_table = b.state.host.chunk;
    const std::array<int32_t,2> chunks_a{a.state.host.chunk_host[0], a.state.host.chunk_host[1]};
    std::array<int32_t,2> device_chunks{};
    check(pool.park(lane_a, parked) && pool.reserved_cells(lane_a) == 0 &&
          pool.reserved_cells(parked) == cells && pool.free_cells() == 0,
          "park A from its executor without freeing its physical chunks");
    const auto version_parked = pool.version();
    check(version_parked == version_full + 1, "park publishes new ownership without changing free capacity");
    cuda_check(cudaMemcpy(device_chunks.data(), source_table, sizeof(device_chunks), cudaMemcpyDeviceToHost));
    const auto trash = (int32_t) (pool.total_cells() / chunk);
    check(device_chunks == std::array<int32_t,2>{trash, trash} &&
          a.state.host.chunk_host[0] == trash && a.state.host.chunk_host[1] == trash,
          "park invalidates the source host and device tables");
    auto detached = b.state;
    const auto mapping = pool.host_chunks(parked);
    check(mapping.size() == chunks_a.size(), "detached reservation exposes its full host mapping");
    detached.host.chunk_host = mapping.data();
    check(conversation_kv_save(got, detached, a.g, cells, false, err) &&
          got.k == want_a.k && got.v == want_a.v && got.k_scale == want_a.k_scale && got.v_scale == want_a.v_scale,
          "snapshot uses detached chunks even while both executors' tables contain other mappings");
    check(!pool.reserve(competitor, 1) && !pool.reserve(parked, cells + 1) &&
          !pool.park(lane_b, parked) && !pool.bind(parked, lane_b) &&
          pool.reserved_cells(competitor) == 0 && pool.reserved_cells(parked) == cells &&
          pool.reserved_cells(lane_b) == cells && pool.version() == version_parked,
          "parked chunks cannot be claimed, grown past capacity, overwritten, or bound over active KV");

    pool.release(lane_b);
    check(pool.reserve(competitor, 1) && pool.reserve(competitor, chunk + 1) &&
          pool.reserved_cells(competitor) == cells && pool.reserved_cells(lane_a) == 0 &&
          pool.reserved_cells(lane_b) == 0 && pool.free_cells() == 0,
          "logical admission grows independently of either executor");
    KvPool::Reservation moved(std::move(parked));
    const auto version_unbound = pool.version();
    check(pool.reserved_cells(parked) == 0 && pool.reserved_cells(moved) == cells &&
          pool.bind(moved, lane_b) && pool.reserved_cells(moved) == 0,
          "move parked ownership and bind to a different executor");
    check(pool.version() == version_unbound + 1, "bind publishes new ownership without changing free capacity");
    cuda_check(cudaMemcpy(device_chunks.data(), target_table, sizeof(device_chunks), cudaMemcpyDeviceToHost));
    check(b.state.host.chunk == target_table && device_chunks == chunks_a &&
          b.state.host.chunk_host[0] == chunks_a[0] && b.state.host.chunk_host[1] == chunks_a[1],
          "rebind publishes the same ordered physical chunks at the target's fixed table address");
    check(conversation_kv_save(got, b.state, a.g, cells, false, err) &&
          got.k == want_a.k && got.v == want_a.v && got.k_scale == want_a.k_scale && got.v_scale == want_a.v_scale,
          "detached rebind preserves every INT8 code and scale byte without moving the index");

    pool.release(competitor);
    check(pool.free_cells() == cells && pool.reserved_cells(competitor) == 0,
          "explicit release returns only detached chunks");
    pool.release(lane_b);
    {
        KvPool::Reservation oversized;
        check(pool.reserve(oversized, cells + 1) && !pool.bind(oversized, lane_a) &&
              pool.reserved_cells(oversized) == cells + chunk && pool.reserved_cells(lane_a) == 0,
              "bind refuses a reservation larger than the attached table");
    }
    check(pool.free_cells() == pool.total_cells(), "attached, detached and RAII release leave no chunks held");
}

void shared_snapshots() {
    constexpr int64_t chunk = 4LL << KvPool::kChunkShift;
    constexpr int64_t cells = 3 * chunk, captured = 2 * chunk + 5, branch = chunk + 5, hit = 13;
    Fixture a(kKvInt8, 1, false, cells / 4), b(kKvInt8, 1, false, cells / 4);
    Fixture resident(kKvInt8, 0, false, cells / 4);
    auto& g = a.g;
    g.n_layers = 4;
    SessionState lane_a{}, lane_b{};
    lane_a.max_cells = lane_b.max_cells = cells;
    lane_a.qsa_alloc = lane_b.qsa_alloc = 1;
    lane_a.layer_hi = lane_b.layer_hi = g.n_layers;
    lane_a.gdn_alloc = lane_b.gdn_alloc = g.n_gdn_layers();
    lane_a.qsa_states = &a.state;
    lane_b.qsa_states = &b.state;
    KvPool pool;
    std::string err;
    ConversationStateSizes state_sizes;
    check(conversation_session_sizes(g, lane_a, state_sizes, err) && state_sizes.gdn >= (size_t(1) << 20),
          "fixture has enough GDN state to exercise the checkpoint staging policy");
    a.alloc(lane_a.gdn_state, state_sizes.gdn);
    a.alloc(a.state.idx_tail, state_sizes.tail);
    a.alloc(a.state.idx_dead, state_sizes.dead);
    a.alloc(a.state.idx_block_pos, state_sizes.block_pos);
    b.alloc(lane_b.gdn_state, state_sizes.gdn);
    b.alloc(b.state.idx_tail, state_sizes.tail);
    b.alloc(b.state.idx_dead, state_sizes.dead);
    b.alloc(b.state.idx_block_pos, state_sizes.block_pos);
    cuda_check(cudaMemset(lane_a.gdn_state, 0x17, state_sizes.gdn));
    cuda_check(cudaMemset(a.state.idx_tail, 0x42, state_sizes.tail));
    cuda_check(cudaMemset(a.state.idx_dead, 0x53, state_sizes.dead));
    cuda_check(cudaMemset(a.state.idx_block_pos, 0x64, state_sizes.block_pos));
    pool.set_share_prefix(true);
    const uint64_t kv_bytes = ((resident.sizes[0] + resident.sizes[1] + resident.sizes[2] + resident.sizes[3]) /
                              cells) * (2 * cells + chunk) + 1024;
    const uint64_t pinned_before = qsa_kv_host_bytes();
    check(!pool.init(a.g, lane_a, 2 * cells, err, kv_bytes - 1) && !pool.active() &&
          qsa_kv_host_bytes() == pinned_before, "too small a combined budget fails before pinning any backing memory");
    check(pool.init(a.g, lane_a, 2 * cells, err, kv_bytes) && pool.pinned_bytes() == kv_bytes &&
          pool.attach(lane_a, err) && pool.attach(lane_b, err), "a combined budget covering the backing store exactly fits");
    check(pool.reserve(lane_a, chunk) && pool.reserve(lane_b, hit) && pool.reserve(lane_a, cells),
          "reserve non-contiguous source chunks and one private target chunk");
    const std::vector<int32_t> source_chunks{a.state.host.chunk_host[0], a.state.host.chunk_host[1]};

    resident.fill(13);
    ConversationKv flat, expected_branch, got;
    check(conversation_kv_save(flat, resident.state, a.g, captured, true, err) &&
          conversation_kv_save(expected_branch, resident.state, a.g, branch, true, err) &&
          conversation_kv_restore(flat, a.state, a.g, captured, true, err), "populate the source's codes, scales and index");
    const std::vector<int32_t> ids(captured, 13);
    const std::vector<ConversationImageKey> images{{1, 1234}};
    ConversationCheckpoint early, anchor;
    early.ids.assign(ids.begin(), ids.begin() + hit);
    early.imgs = images;
    check(ckpt_save(early, lane_a, g, err), "save the short SSD checkpoint");
    cuda_check(cudaMemset(lane_a.gdn_state, 0x31, state_sizes.gdn));
    cuda_check(cudaDeviceSynchronize());
    anchor.ids.assign(ids.begin(), ids.begin() + branch);
    anchor.imgs = images;
    check(ckpt_save(anchor, lane_a, g, err), "save state at the matched checkpoint");
    const std::vector<ConversationCheckpoint> checkpoints{early, anchor};
    const ConversationView view{ids, images, checkpoints, true};
    SavedConversation snapshot;
    check(conversation_snapshot_save(snapshot, view, lane_a, g, nullptr, err),
          "capture immutable chunks, private tail and running state through the whole-session path");
    check(!snapshot.pending && !snapshot.live_pending && snapshot.live.ids == ids && snapshot.live.imgs == images &&
          snapshot.live.gdn.size() == state_sizes.gdn && snapshot.live.gdn.back() == 0x31,
          "a shared park publishes complete checkpoint and K/V copies even when async staging is configured");
    const auto& shared = snapshot.kv.front();
    check(shared.prefix && snapshot.pool_prefix() == shared.prefix.get() && shared.prefix->chunks() == source_chunks &&
          shared.bytes() < flat.bytes() &&
          shared.k.shared_size() == flat.k.size() / size_t(flat.cells) * size_t(2 * chunk) &&
          shared.pooled.shared_size() == 0 && equal(shared, flat),
          "aliasing omits full host payload from the estimate without changing logical snapshot bytes");
    auto owned_target = b.state;
    owned_target.prefix_pool = nullptr; // read the target independently of the aliased capture path
    namespace fs = std::filesystem;
    const auto file = fs::temp_directory_path() /
        ("strata-kv-slice-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    const SessionFileIdentity id{1, 2};
    uint64_t bytes = 0;
    check(session_file_write(file, snapshot, id, bytes, err), "keep the old branch on disk before releasing blocks");
    {
        // The first 13 tokens use 16 cells. Keep a different page after them to detect any suffix write.
        ConversationKv expected, seed;
        resident.fill_after(177, 16);
        cuda_check(cudaMemcpy(resident.state.idx_pooled + 3 * g.idx_key_dim, a.state.idx_dead,
                              state_sizes.dead, cudaMemcpyDeviceToDevice));
        cuda_check(cudaDeviceSynchronize());
        check(conversation_kv_save(expected, resident.state, g, 20, true, err), "reference with spare and guard page");
        resident.fill_after(177, 0);
        cuda_check(cudaDeviceSynchronize());
        check(conversation_kv_save(seed, resident.state, g, 20, true, err) &&
              conversation_kv_restore(seed, b.state, g, 20, true, err), "seed the private target and guard page");
        const auto first_chunk = b.state.host.chunk_host[0];
        const auto rows = b.state.idx_pooled_rows;
        b.state.idx_pooled_rows = 4;  // only the three completed blocks and the spare are available
        SessionReadLimits limits;
        limits.prefix_tokens = hit;
        check(pool.reserved_cells(lane_b) == chunk && pool.prepare_write(lane_b, 0, hit) &&
              conversation_session_read_limits(limits, lane_b, g, nullptr, cells, 2, err) && limits.kv_slice,
              "prepare only the matched prefix, not the stored extent");
        ConversationKv malformed = seed;
        SessionKvSlice slice;
        malformed.cells = 16;
        malformed.pooled_rows = flat.pooled_rows;
        check(!limits.kv_slice(0, malformed, captured, hit, slice, err),
              "a header with prefix cells instead of the full stored extent is invalid");
        malformed.cells = flat.cells;
        malformed.format ^= 16;
        check(!limits.kv_slice(0, malformed, captured, hit, slice, err), "projection rejects rotated INT8 bytes");
        limits.kv_target = [&](size_t, const ConversationKv& image, size_t part, size_t n) {
            return conversation_pool_read_target(image, b.state, g, hit, pool.reserved_cells(lane_b), part, n);
        };
        SavedConversation direct;
        check(session_file_read(file, id, direct, bytes, err, limits) && direct.kv.size() == 1 &&
              direct.live.ids == early.ids && direct.live.imgs == images && direct.live.gdn == early.gdn &&
              direct.checkpoints.empty(), "project the early checkpoint, discarding both later running states");
        const auto& k = direct.kv.front();
        check(k.cells == 16 && k.pooled_rows == 4 && k.k.shared_size() == k.k.size() &&
              k.v.shared_size() == k.v.size() && k.k_scale.shared_size() == k.k_scale.size() &&
              k.v_scale.shared_size() == k.v_scale.size(), "read all four page-rounded parts directly into the pool");
        check(conversation_snapshot_restore(direct, lane_b, g, nullptr, err) == ConversationRestore::restored,
              "restore a projected SSD checkpoint as a whole session");
        b.state.idx_pooled_rows = rows;
        ConversationCheckpoint readback;
        readback.ids = early.ids;
        check(ckpt_save(readback, lane_b, g, err) && readback.gdn == early.gdn &&
              conversation_kv_save(got, owned_target, g, 20, true, err) && equal(got, expected) &&
              b.state.host.chunk_host[0] == first_chunk && pool.reserved_cells(lane_b) == chunk && equal(shared, flat),
              "restore exact codes, scales, checkpoint spare and GDN without touching the guard or donor");
    }
    check(pool.reserve(lane_b, cells), "grow the private target for the whole-file read");
    const int32_t target_tail = b.state.host.chunk_host[2];
    {
        SessionReadLimits limits;
        limits.kv_target = [&](size_t, const ConversationKv& image, size_t part, size_t n) {
            return conversation_pool_read_target(image, b.state, g, captured, pool.reserved_cells(lane_b), part, n);
        };
        SavedConversation direct;
        const int32_t first_chunk = b.state.host.chunk_host[0], second_chunk = b.state.host.chunk_host[1];
        check(session_file_read(file, id, direct, bytes, err, limits) && !direct.kv.empty() &&
              direct.kv.front().k.shared_size() == flat.k.size(),
              "load disk K/V straight into the private non-contiguous target");
        check(!direct.kv.empty() && conversation_kv_restore_prefix(direct.kv.front(), b.state, b.g, captured, branch, true, err) &&
              conversation_kv_save(got, owned_target, b.g, branch, true, err) && equal(got, expected_branch) &&
              b.state.host.chunk_host[0] == first_chunk && b.state.host.chunk_host[1] == second_chunk &&
              equal(shared, flat), "direct SSD restore keeps byte-exact checkpoint K/V and leaves the donor alone");
    }
    check(conversation_kv_restore_prefix(shared, b.state, b.g, captured, branch, true, err) &&
          conversation_kv_save(got, owned_target, b.g, branch, true, err) && equal(got, expected_branch) &&
          b.state.host.chunk_host[0] == source_chunks[0] && b.state.host.chunk_host[1] != source_chunks[1] &&
          b.state.host.chunk_host[2] == target_tail && pool.reserved_cells(lane_b) == cells,
          "checkpoint restore shares only whole chunks, copies a tail inside an alias, and preserves reservation");
    check(conversation_kv_restore(shared, b.state, b.g, captured, true, err) &&
          conversation_kv_save(got, owned_target, b.g, captured, true, err) && equal(got, flat) &&
          b.state.host.chunk_host[1] == source_chunks[1] && b.state.host.chunk_host[2] == target_tail,
          "whole restore installs the other shared chunk and writes the private captured tail");
    const auto version = pool.version();
    check(conversation_kv_restore(shared, b.state, b.g, captured, true, err) && pool.version() == version,
          "repeated layer installation leaves the table and reservation untouched");

    ConversationKv other;
    resident.fill(177);
    check(conversation_kv_save(other, resident.state, a.g, branch, true, err) &&
          conversation_kv_restore_prefix(other, b.state, b.g, branch, branch, true, err) &&
          conversation_kv_save(got, owned_target, b.g, branch, true, err) && equal(got, other) &&
          b.state.host.chunk_host[0] != source_chunks[0] && b.state.host.chunk_host[1] != source_chunks[1] &&
          equal(shared, flat), "owned image restore detaches both destination chunks and preserves the donor bytes");

    // The matched checkpoint lies inside a full aliased block, with two private
    // blocks needed for the continuation. Only one is free until the donor goes.
    SavedConversation matched;
    check(conversation_snapshot_slice(matched, snapshot, branch, lane_a, g, nullptr, err),
          "take a checkpoint without retaining the donor's unmatched blocks");
    check(matched.live.gdn == anchor.gdn && matched.live.imgs == images &&
          matched.checkpoints.size() == 2 && matched.pool_prefix()->chunks() == std::vector<int32_t>{source_chunks[0]},
          "keep the checkpoint and just the complete reusable block");
    pool.release(lane_b);
    pool.release(lane_a);
    check(pool.reserve(lane_b, cells) && pool.free_cells() == chunk &&
          !pool.reserve(lane_a, cells, *snapshot.pool_prefix(), branch) &&
          pool.can_reserve(lane_a, cells, *matched.pool_prefix(), branch, {snapshot.pool_prefix()}),
          "the continuation fits only after a full old-branch spill");
    snapshot = {};
    check(pool.reserve(lane_a, cells, *matched.pool_prefix(), branch) &&
          conversation_snapshot_restore_prefix(matched, branch, lane_a, g, nullptr, err) == ConversationRestore::restored,
          "admit the new suffix and restore the matched prefix under KV pressure");
    auto owned_source = a.state;
    owned_source.prefix_pool = nullptr;
    check(conversation_kv_save(got, owned_source, a.g, branch, true, err) && equal(got, expected_branch),
          "retained prefix and boundary page are byte-identical after the old blocks were reused");
    SavedConversation on_disk;
    check(session_file_read(file, id, on_disk, bytes, err) && on_disk.live.ids == ids &&
          on_disk.live.imgs == images && equal(on_disk.kv.front(), flat), "the full old branch remains recoverable");
    fs::remove(file);
}

#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
void elastic_qsa_snapshot() {
    if (!vmm_available()) {
        std::puts("conversation_snapshot_test: elastic QSA skipped (CUDA VMM unavailable)");
        return;
    }
    auto g = kCompiledGeometry;
    g.n_layers = g.qsa_interval;
    constexpr int64_t tokens = 9;
    Fixture seed(kKvInt8, 0, false, 3, g);
    const uint64_t gran = vmm_granularity();
    const auto sh = qsa_shapes(g);
    // The guard row, not just completed blocks, crosses the first CUDA allocation boundary.
    const int64_t grow = ((int64_t) (gran / (g.idx_key_dim * sizeof(float))) - 1) * g.idx_block;
    const int64_t resident_cells = std::max(qsa_kv_resident_min(), 1024 * sh.page_size);
    const int64_t cells = std::max(grow, resident_cells) + 2 * sh.page_size;
    constexpr int64_t k = 10;
    qsa_set_kv_resident(resident_cells);
    qsa_set_kv_int8(true);
    check(session_bytes(g, cells, k, 0, -1, false, true) == 0, "elastic QSA rejects private host K/V");
    qsa_set_kv_shared_host(true);
    check(session_bytes(g, resident_cells, k, 0, -1, false, true) == 0, "elastic QSA rejects a fully resident layout");
    const uint64_t bytes = session_bytes(g, cells, k, 0, -1, false, true);
    check(bytes > 0 && bytes < session_bytes(g, cells, k), "elastic arena excludes the window and index");
    void* arena = nullptr;
    cuda_check(cudaMalloc(&arena, (size_t) bytes));
    SessionState ss;
    std::string err;
    check(session_init(g, cells, k, arena, ss, 0, -1, nullptr, true) > 0, "reserve the elastic session");
    auto& q = ss.qsa_states[ss.qsa_primary()];
    const auto addresses = [&] { return qsa_attn_pools(q); };
    const auto pools = addresses();
    const auto* index = q.idx_pooled;
    const auto stable = [&] {
        auto now = addresses();
        return q.idx_pooled == index && now.k_q == pools.k_q && now.v_q == pools.v_q &&
               now.k_scale == pools.k_scale && now.v_scale == pools.v_scale;
    };
    check(q.kv_mode == 1 && q.idx_pooled_rows == cells / g.idx_block + 2 && session_qsa_mapped_bytes(ss) == 0,
          "init reserves addresses without consuming physical payload");
    session_zero(ss, g, nullptr, nullptr);
    cuda_check(cudaDeviceSynchronize());
    check(session_map_qsa(ss, 0, err), "map the minimum QSA extent");
    const uint64_t minimum = session_qsa_mapped_bytes(ss);
    check(minimum > gran && stable(), "minimum maps the window and one index chunk at their reserved addresses");
    const auto read_float = [](const float* p) {
        float out = -1;
        cuda_check(cudaMemcpy(&out, p, sizeof(out), cudaMemcpyDeviceToHost));
        return out;
    };
    const float marker = 2;
    cuda_check(cudaMemcpy(q.idx_pooled, &marker, sizeof(marker), cudaMemcpyHostToDevice));
    check(session_map_qsa(ss, grow, err) && session_qsa_mapped_bytes(ss) == minimum + gran && stable(),
          "crossing the index boundary grows physical memory without moving any pointers");
    check(read_float(q.idx_pooled) == marker && read_float(q.idx_pooled + gran / sizeof(float)) == 0,
          "growth preserves old index bytes and zeroes the newly mapped guard row");
    check(session_map_qsa(ss, 0, err) && !session_map_qsa(ss, cells + 1, err) &&
          session_qsa_mapped_bytes(ss) == minimum + gran && read_float(q.idx_pooled) == marker,
          "a smaller map or invalid extent cannot discard live data");

    KvPool pool;
    pool.set_share_prefix(true);
    check(pool.init(g, ss, tokens, err) && pool.attach(ss, err) && pool.reserve(ss, tokens),
          "attach real authoritative shared host K/V");
    seed.fill(31);
    ConversationKv indexed, host, restored;
    check(conversation_kv_save(indexed, seed.state, g, tokens, true, err) &&
          conversation_kv_restore(indexed, q, g, tokens, true, err), "populate the pooled host K/V and index");
    cudaStream_t stream = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    scale_inplace(q.idx_pooled, 1, 3, stream);
    f32_to_f16_bulk(q.idx_pooled, q.k_scale, 1, stream);
    cuda_check(cudaStreamEndCapture(stream, &graph));
    cuda_check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    const int32_t resident = 7;
    cuda_check(cudaMemcpy(q.page_table, &resident, sizeof(resident), cudaMemcpyHostToDevice));
    cuda_check(cudaGraphLaunch(exec, stream));
    check(session_unmap_qsa(ss, err) && session_qsa_mapped_bytes(ss) == 0 && stable(),
          "idle teardown waits for queued GPU work and frees payloads but not graph addresses");
    int32_t page = 0;
    cuda_check(cudaMemcpy(&page, q.page_table, sizeof(page), cudaMemcpyDeviceToHost));
    check(page == -1, "idle teardown invalidates stale device routing");
    check(conversation_kv_save(host, q, g, tokens, false, err) && host.k == indexed.k && host.v == indexed.v &&
          host.k_scale == indexed.k_scale && host.v_scale == indexed.v_scale,
          "a host-only snapshot is byte-exact with the entire resident window gone");
    pool.release(ss);
    check(pool.reserve(ss, tokens) && conversation_kv_restore(host, q, g, tokens, false, err) &&
          session_qsa_mapped_bytes(ss) == 0, "host-only restore does not touch the absent device payloads");
    check(session_map_qsa(ss, tokens, err) && session_qsa_mapped_bytes(ss) == minimum && stable(),
          "a resumed short session only maps the minimum at the original addresses");
    uint16_t scale = 1;
    cuda_check(cudaMemcpy(&scale, q.k_scale, sizeof(scale), cudaMemcpyDeviceToHost));
    check(read_float(q.idx_pooled) == 0 && scale == 0, "remapped index and resident payload start zeroed");
    session_zero(ss, g, nullptr, nullptr);
    cuda_check(cudaDeviceSynchronize());
    check(conversation_kv_restore(indexed, q, g, tokens, true, err) &&
          conversation_kv_save(restored, q, g, tokens, true, err) && equal(indexed, restored),
          "remap and restore reproduce the indexed K/V snapshot byte for byte");
    cuda_check(cudaMemcpy(q.idx_pooled, &marker, sizeof(marker), cudaMemcpyHostToDevice));
    cuda_check(cudaGraphLaunch(exec, stream));
    cuda_check(cudaStreamSynchronize(stream));
    cuda_check(cudaMemcpy(&scale, q.k_scale, sizeof(scale), cudaMemcpyDeviceToHost));
    check(read_float(q.idx_pooled) == 6 && scale == 0x4600, "the original graph replays against both remapped ranges");
    cuda_check(cudaGraphExecDestroy(exec));
    cuda_check(cudaGraphDestroy(graph));
    cuda_check(cudaStreamDestroy(stream));
    session_release(ss);
    pool.release(ss);
    cuda_check(cudaFreeHost(q.host_step));
    cuda_check(cudaFreeHost(q.host_pos));
    delete[] ss.qsa_states;
    cuda_check(cudaFree(arena));
    qsa_set_kv_shared_host(false);
    qsa_set_kv_int8(false);
    qsa_set_kv_resident(0);
}

void shared_device_prefix() {
    if (!vmm_available()) return;
    auto g = kCompiledGeometry;
    g.n_layers = g.qsa_interval;
    const auto sh = qsa_shapes(g);
    const int64_t page_cells = (int64_t) (vmm_granularity() / (g.idx_key_dim * sizeof(float))) * g.idx_block;
    const int64_t prefix = std::max<int64_t>(4096, page_cells);
    const int64_t cells = std::max(prefix, qsa_kv_resident_min()) + 8192;
    qsa_set_kv_resident(4096);
    qsa_set_kv_int8(true);
    qsa_set_kv_shared_host(true);
    Fixture seed(kKvInt8, 0, false, prefix / sh.page_size, g);
    SessionState a, b;
    auto init = [&](SessionState& s, const QsaState* rope) {
        uint8_t* arena = nullptr;
        seed.alloc(arena, session_bytes(g, cells, 10, 0, -1, rope != nullptr, true));
        check(session_init(g, cells, 10, arena, s, 0, -1, rope, true) != 0, "initialize GPU pool lane");
    };
    init(a, nullptr);
    auto& qa = a.qsa_states[a.qsa_primary()];
    init(b, &qa);
    auto& qb = b.qsa_states[b.qsa_primary()];
    KvPool pool;
    pool.set_share_prefix(true);
    std::string err;
    check(pool.init(g, a, prefix + 8192, err) && pool.init_gpu(g, a, err) &&
          pool.attach(a, err) && pool.attach(b, err), "attach two elastic lanes to one GPU pool");
    check(qa.k_q == qb.k_q && qa.map.ctl == qb.map.ctl && qa.page_table != qb.page_table &&
          qa.idx_pooled != qb.idx_pooled, "share hot pages but not logical addresses");
    check(session_map_qsa(a, prefix, err) && pool.reserve(a, prefix), "back the first prefix");
    seed.fill(13);
    auto read = []<class T>(const T* p) {
        T value{};
        cuda_check(cudaMemcpy(&value, p, sizeof(value), cudaMemcpyDeviceToHost));
        return value;
    };
    const float marker = 7, spare = 9;
    cuda_check(cudaMemcpy(seed.state.idx_pooled, &marker, sizeof(float), cudaMemcpyHostToDevice));
    const size_t spare_at = (size_t) (prefix / g.idx_block) * g.idx_key_dim;
    cuda_check(cudaMemcpy(seed.state.idx_pooled + spare_at, &spare, sizeof(float), cudaMemcpyHostToDevice));
    ConversationKv flat, snapshot;
    check(conversation_kv_save(flat, seed.state, g, prefix, true, err) &&
          conversation_kv_restore(flat, qa, g, prefix, true, err) &&
          conversation_kv_save(snapshot, qa, g, prefix, true, err) && snapshot.prefix,
          "save a prefix with independent flat K/V and index bytes");
    int32_t* ids = nullptr;
    seed.alloc(ids, sizeof(int32_t));
    cuda_check(cudaMemset(ids, 0, sizeof(int32_t)));
    for (auto* q : {&qa, &qb}) {
        qsa_step_fill(q->host_step, 0, sh);
        cuda_check(cudaMemcpy(q->step, q->host_step, qsa_step_bytes(), cudaMemcpyHostToDevice));
    }
    qsa_kv_resolve(qa, g, ids, qa.step, 1, 1, nullptr);
    const int slot = read(qa.page_table);
    const auto code = [&](int page) { return read(qa.k_q + (size_t) page * sh.page_size * g.n_head_kv * g.head_dim); };
    check(slot >= 0 && code(slot) == 13 && kv_stream_counters(qa.map).misses == 1, "first resident block");
    KvPool::Reservation pending;
    check(pool.reserve(pending, prefix + 1, *snapshot.prefix, prefix) &&
          pool.map_request(b, pending, prefix + 1, err, nullptr) && pool.bind(pending, b),
          "map shared index pages from the active owner");
    check(qb.idx_shared_bytes >= vmm_granularity() && read(qb.idx_pooled) == marker &&
          read(qb.idx_pooled + spare_at) == 0, "completed index visible before restore; spare remains private");
    check(conversation_kv_restore(snapshot, qb, g, prefix, true, err) &&
          read(qb.idx_pooled + spare_at) == spare, "restore the private spare");
    cudaStream_t stream = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    qsa_kv_resolve(qb, g, ids, qb.step, 1, 1, stream);
    cuda_check(cudaStreamEndCapture(stream, &graph));
    cuda_check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    auto replay = [&] {
        cuda_check(cudaGraphLaunch(exec, stream));
        cuda_check(cudaStreamSynchronize(stream));
        return read(qb.page_table);
    };
    check(replay() == slot && kv_stream_counters(qb.map).misses == 1, "other lane reuses the same hot page");
    check(pool.prepare_write(b, 0, 1) && read(qb.idx_pooled) == marker, "COW keeps completed index rows");
    scale_inplace(qb.idx_pooled, 1, 3, stream);
    std::vector<float> values((size_t) g.n_head_kv * g.head_dim, 1.0f);
    float* input = nullptr;
    seed.alloc(input, values.size() * sizeof(float));
    cuda_check(cudaMemcpy(input, values.data(), values.size() * sizeof(float), cudaMemcpyHostToDevice));
    kv_append_q8_step(qb.k_q, qb.v_q, qb.k_scale, qb.v_scale, qb.page_table, qb.step, input, input, sh, stream, &qb.host);
    const auto branch_slot = replay();
    check(branch_slot >= 0 && branch_slot != slot && code(branch_slot) == 127 && code(slot) == 13 &&
          read(qb.idx_pooled) == 21 && read(qa.idx_pooled) == marker, "rewind cannot corrupt the donor KV or index");
    const int recycled = qb.host.chunk_host[0];
    pool.release(b);
    check(session_unmap_qsa(b, err) && pool.reserve(b, 1) && qb.host.chunk_host[0] == recycled &&
          session_map_qsa(b, 1, err), "recycle a physical ID at unchanged graph addresses");
    const int8_t fresh = 44;
    const auto offset = (uintptr_t) qb.host.k_q - (uintptr_t) qb.host_device_base;
    qb.host_cpu_base[offset + (size_t) recycled * pool.chunk_cells() * g.n_head_kv * g.head_dim] = fresh;
    const int fresh_slot = replay();
    check(fresh_slot >= 0 && code(fresh_slot) == fresh && kv_stream_counters(qb.map).misses == 3,
          "graph replay misses the recycled generation even with the same physical ID");
    ConversationKv replacement;
    check(conversation_kv_save(replacement, seed.state, g, 1, true, err) &&
          conversation_kv_restore(replacement, qb, g, 1, true, err), "overwrite the same private allocation");
    const int restored_slot = replay();
    check(restored_slot >= 0 && code(restored_slot) == 13 && kv_stream_counters(qb.map).misses == 4,
          "restoring host bytes must invalidate hot pages even without recycling");
    pool.release(b);
    check(session_unmap_qsa(b, err) && pool.reserve(pending, prefix, *snapshot.prefix, prefix) &&
          pool.map_request(b, pending, prefix, err, nullptr) && pool.bind(pending, b), "rebind shared index");
    pool.release(a);
    check(session_unmap_qsa(a, err) && read(qb.idx_pooled) == marker && replay() == slot,
          "the borrower retains the index mapping and hot page after donor teardown");
    cuda_check(cudaMemset(qb.idx_dead, 0, g.idx_key_dim * sizeof(float)));
    check(pool.reserve(pending, prefix, *snapshot.prefix, prefix) &&
          pool.map_request(a, pending, prefix, err, nullptr) && pool.bind(pending, a) &&
          read(qa.idx_pooled) == marker && conversation_checkpoint_copy(b, a, {1}, g, err) &&
          qa.host.chunk_host[0] != qb.host.chunk_host[0] && read(qa.idx_pooled) == 0 &&
          read(qb.idx_pooled) == marker, "a rewound checkpoint detaches its spare and its donor identity");
    pool.release(a);
    cuda_check(cudaGraphExecDestroy(exec));
    cuda_check(cudaGraphDestroy(graph));
    cuda_check(cudaStreamDestroy(stream));
    pool.release(b);
    for (auto* s : {&b, &a}) {
        session_release(*s);
        cuda_check(cudaFreeHost(s->qsa_states[0].host_step));
        cuda_check(cudaFreeHost(s->qsa_states[0].host_pos));
        delete[] s->qsa_states;
    }
    qsa_set_kv_shared_host(false);
    qsa_set_kv_int8(false);
    qsa_set_kv_resident(0);
}
#endif
}

int main() {
    int devices=0;
    if (cudaGetDeviceCount(&devices)!=cudaSuccess || !devices) return 77;
    pooled_snapshots();
    shared_snapshots();
    for (int fmt : std::array<int,4>{kKvF16,kKvInt8,kKvQ4,3}) for (int mode : {0,1,2}) {
        if (fmt==3 && mode!=0) continue;
        Fixture f(fmt,mode);
        if (fmt==3) {
            std::string err;
            ConversationKv invalid;
            for (int unsupported : {1,2}) {
                f.state.kv_mode=unsupported;
                check(conversation_kv_bytes(f.state,f.g,9,true)==0,"hybrid streaming/ring rejected without block-mover abort");
                check(!conversation_kv_save(invalid,f.state,f.g,9,true,err),"hybrid streaming/ring capture fails closed");
            }
            f.state.kv_mode=0;
        }
        {
            std::string err;
            ConversationKv invalid;
            for (const int64_t bad : {-1LL, 97LL, (long long) std::numeric_limits<int64_t>::max()}) {
                check(!conversation_kv_save(invalid,f.state,f.g,bad,mode!=2,err),"reject invalid save extent before allocation");
                check(!conversation_kv_restore(invalid,f.state,f.g,bad,mode!=2,err),"reject invalid restore extent before copying");
                check(conversation_kv_bytes(f.state,f.g,bad,mode!=2)==0,"invalid extent cannot overflow byte estimate");
            }
        }
        for (int64_t upto : {0,1,3,4,5,63,64,65,96}) {
            const bool index=mode!=2;
            std::string err;
            f.fill(13);
            ConversationKv a,b,restored;
            cuda_check(cudaDeviceSynchronize());
            check(conversation_kv_save(a,f.state,f.g,upto,index,err),"save A");
            check(a.bytes()==conversation_kv_bytes(f.state,f.g,upto,index),"size estimate equals snapshot payload");
            f.fill(177);
            check(conversation_kv_save(b,f.state,f.g,upto,index,err),"save B");
            check(upto==0 || !equal(a,b),"fixture changes state");
            check(conversation_kv_restore(a,f.state,f.g,upto,index,err),"restore A over B");
            cuda_check(cudaDeviceSynchronize());
            check(conversation_kv_save(restored,f.state,f.g,upto,index,err),"read back restored A");
            check(equal(a,restored),"A/B/A byte-exact K/V and indexer state");
            uint64_t fingerprint = 0;
            check(conversation_kv_verify(a,f.state,f.g,upto,index,fingerprint,err),"verify restored authoritative and resident bytes without rewriting them");
            {
                // disk save streams the same bytes as a captured image, without the host copy
                SessionKvSource src;
                check(conversation_kv_source(src,f.state,f.g,upto,index,err),"K/V source for a disk save");
                check(src.format==a.format && src.cells==a.cells && src.heads==a.heads && src.head_dim==a.head_dim &&
                      src.page_size==a.page_size && src.pooled_rows==a.pooled_rows && src.idx_dim==a.idx_dim,
                      "K/V source metadata equals the captured image");
                const std::array<const ConversationBuffer*,5> parts={&a.k,&a.v,&a.k_scale,&a.v_scale,&a.pooled};
                for (size_t i=0;i<5;++i) {
                    check(src.sizes[i]==parts[i]->size(),"K/V source part size");
                    std::vector<uint8_t> got(src.sizes[i]), want(src.sizes[i]);
                    const size_t half=src.sizes[i]/2;   // two reads: offsets are honoured
                    check(src.read(i,0,got.data(),half) && src.read(i,half,got.data()+half,src.sizes[i]-half),
                          "K/V source reads");
                    check(parts[i]->read(want.data(),0,want.size()) && got==want,"K/V source bytes equal the image");
                }
                SessionKvSource none;
                check(!conversation_kv_source(none,f.state,f.g,-1,index,err),"K/V source rejects an invalid extent");
            }
            if (mode==1) {
                std::vector<int32_t> table((size_t)f.state.n_pages);
                cuda_check(cudaMemcpy(table.data(),f.state.page_table,table.size()*4,cudaMemcpyDeviceToHost));
                check(std::all_of(table.begin(),table.end(),[](int32_t x){return x==-1;}),"stale VRAM pages invalidated");
            }
            if (mode==2 && upto>0) {
                const auto s=qsa_real_shapes();
                const int64_t b1=(upto+s.page_size-1)/s.page_size,b0=std::max<int64_t>(0,b1-f.state.n_slots);
                const size_t block=kv_block_bytes(s,fmt)/2;
                // Codes and scales are separate in INT8; check code bytes here.
                const size_t code_block=fmt==kKvInt8 ? s.page_size*s.n_head_kv*s.head_dim : block;
                const void* slots=fmt==kKvQ4?(void*)f.state.k_q4:fmt==kKvInt8?(void*)f.state.k_q:(void*)f.state.k_pool;
                std::vector<uint8_t> got(code_block);
                for (int64_t page=b0;page<b1;++page) {
                    cuda_check(cudaMemcpy(got.data(),(const uint8_t*)slots+(page%f.state.n_slots)*code_block,code_block,cudaMemcpyDeviceToHost));
                    std::vector<uint8_t> expected(code_block);
                    check(a.k.read(expected.data(), page*code_block, code_block),"read segmented expected draft page");
                    check(got == expected,"draft ring contains restored pages");
                }
            }
            auto bad=a; bad.head_dim++;
            check(!conversation_kv_restore(bad,f.state,f.g,upto,index,err),"reject incompatible geometry");
            if (fmt==kKvInt8) {
                // #293: INT8 K/V saved through the Hadamard rotation (STRATA_KV_ROT=1) never restores into a state
                // without it, nor the reverse
                f.state.kv_rot=true;
                ConversationKv rotated;
                check(conversation_kv_save(rotated,f.state,f.g,upto,index,err),"save rotated INT8");
                check(!conversation_kv_restore(a,f.state,f.g,upto,index,err),"unrotated image into a rotated state rejected");
                f.state.kv_rot=false;
                check(!conversation_kv_restore(rotated,f.state,f.g,upto,index,err),"rotated image into an unrotated state rejected");
                check(conversation_kv_restore(a,f.state,f.g,upto,index,err),"unrotated image still restores");
            }
            if (!a.k.empty()) {
                bad=a; bad.k.pop_back();
                check(!conversation_kv_restore(bad,f.state,f.g,upto,index,err),"reject malformed payload");
            }
        }
    }
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    elastic_qsa_snapshot();
    shared_device_prefix();
    if (!std::getenv("STRATA_PARK_ASYNC") && !std::getenv("STRATA_CKPT_ASYNC") &&
        !std::getenv("STRATA_SNAPSHOT_VERIFY") && !std::getenv("STRATA_SNAPSHOT_FULL_CAPTURE") &&
        !std::getenv("STRATA_CKPT_REREAD"))
        for (int fmt : {kKvF16,kKvInt8,kKvQ4})
            for (const auto& lengths : std::array<std::array<size_t,2>,3>{{{65,65},{81,37},{37,81}}})
                full_swap(fmt,lengths[0],lengths[1]);
#endif
    for (int fmt : {kKvF16,kKvInt8,kKvQ4}) for (int mode : {0,1}) for (int experts : {256,512})
        full_session(fmt,mode,experts);
    for (int experts : {256,512}) full_session(3,0,experts);
    std::printf("conversation_snapshot_test: %d checks passed\n",checks);
}
