// src/core/dflash2.cpp - see include/strata/core/dflash2.hpp.
#include "strata/core/dflash2.hpp"
#include "strata/core/dflash2_attention_mode.hpp"
#include "strata/core/geometry.hpp"

#include "strata/core/native_head.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/weights.hpp"
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/tree_verify_kernels.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <algorithm>
#include <climits>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <atomic>
#include <initializer_list>
#include <new>
#include <stdexcept>

namespace strata::core {
namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

bool mapped(size_t bytes, void** h, void** d) {
    if (cudaHostAlloc(h, bytes, cudaHostAllocMapped) != cudaSuccess) return false;
    std::memset(*h, 0, bytes);
    if (cudaHostGetDevicePointer(d, *h, 0) == cudaSuccess) return true;
    cudaFreeHost(*h);
    return false;
}

constexpr int GGML_Q8_0 = 8;

}  // namespace

Dflash2Drafter::~Dflash2Drafter() {
    if (device_ < 0) return;
    prof_report();
    const OnDevice on_device(device_);
#if !defined(STRATA_USE_HIP)
    invalidate_draft_group();
#endif
    prof_free();
    if (cs_) cudaStreamSynchronize(cs_);
    for (cudaGraphExec_t& e : exec_)
        if (e) cudaGraphExecDestroy(e);
    for (cudaGraphExec_t& e : exec_tree_)
        if (e) cudaGraphExecDestroy(e);
    auto fr = [](void* p) { if (p) cudaFree(p); };
    if (h_logq_) cudaFreeHost(h_logq_);
    if (h_logd_) cudaFreeHost(h_logd_);
    fr(rb_q_); fr(rb_d_); fr(rb_pos_);
    if (pack_owner_ == this) fr(blob_);
    fr(landing_); if (dpend_) cudaFreeHost(dpend_); fr(tag_); fr(d_meta_); fr(xq_); fr(xil_); fr(xqp_); fr(xdp_); fr(xqc_); fr(xdc_); fr(rt_ctx_); fr(rope_inv_);
    for (int l = 0; l < kMaxLayers; ++l) { fr(kring_[l]); fr(vring_[l]); }
    fr(fcy_); fr(hctx_); fr(kc_); fr(vc_); fr(h_); fr(xn_); fr(xc_); fr(dyn_); fr(q_); fr(qn_); fr(k_); fr(v_); fr(kblk_); fr(ao_); fr(o_);
    fr(gate_); fr(up_); fr(mlp_); fr(part_); fr(fn_); fr(logits_); fr(topval_); fr(hsel_); fr(toptok_); fr(topscratch_);
    if (!dhead_shared_ && pack_owner_ == this) { fr(dvocab_); fr(dhead_); }
    if (h_meta_) cudaFreeHost(h_meta_);
    if (h_out_) cudaFreeHost(h_out_);
    if (cs_) cudaStreamDestroy(cs_);
    if (cs2_) cudaStreamDestroy(cs2_);
    if (ev_fork_) cudaEventDestroy(ev_fork_);
    if (ev_join_) cudaEventDestroy(ev_join_);
    for (cudaEvent_t e : ev_ctx_) if (e) cudaEventDestroy(e);
    for (cudaEvent_t e : ev_hs_) if (e) cudaEventDestroy(e);
    if (ev_a_) cudaEventDestroy(ev_a_);
    if (ev_b_) cudaEventDestroy(ev_b_);
    free_ctx_batch();
}

struct Dflash2Drafter::CtxBatch {
    static constexpr int kB = 64;
    int32_t* pos = nullptr;
    float* rt = nullptr;
    uint8_t* xqc = nullptr;
    float* xdc = nullptr;
    float* fcy = nullptr;
    float* kc = nullptr;
    float* vc = nullptr;
    int8_t* h_logq[2] = {};
    float* h_logd[2] = {};
    cudaEvent_t ev[2] = {};
};

void Dflash2Drafter::free_ctx_batch() {
    if (!ctx_batch_) return;
    auto* cb = ctx_batch_;
    ctx_batch_ = nullptr;
    auto fr = [](void* p) { if (p) cudaFree(p); };
    fr(cb->pos); fr(cb->rt); fr(cb->xqc); fr(cb->xdc); fr(cb->fcy); fr(cb->kc); fr(cb->vc);
    for (int i = 0; i < 2; ++i) {
        if (cb->h_logq[i]) cudaFreeHost(cb->h_logq[i]);
        if (cb->h_logd[i]) cudaFreeHost(cb->h_logd[i]);
        if (cb->ev[i]) cudaEventDestroy(cb->ev[i]);
    }
    delete cb;
}

bool Dflash2Drafter::ensure_ctx_batch(std::string& err) {
    if (ctx_batch_) return true;
    auto* cb = new (std::nothrow) CtxBatch();
    if (!cb) return false;
    constexpr int B = CtxBatch::kB;
    auto dev = [&](auto** p, size_t n) {
        using T = std::remove_pointer_t<std::remove_reference_t<decltype(*p)>>;
        return cudaMalloc((void**) p, n * sizeof(T)) == cudaSuccess;
    };
    const size_t tap_n = taps_.size() * (size_t) N_;
    bool ok = dev(&cb->pos, B) && dev(&cb->rt, (size_t) B * 128) &&
              dev(&cb->xqc, (size_t) B * tap_n + 4096) && dev(&cb->xdc, (size_t) B * (tap_n / 32) + 64) &&
              dev(&cb->fcy, (size_t) B * N_) && dev(&cb->kc, (size_t) B * NKV_ * HD_) &&
              dev(&cb->vc, (size_t) B * NKV_ * HD_);
    for (int i = 0; ok && i < 2; ++i) {
        ok = cudaEventCreateWithFlags(&cb->ev[i], cudaEventDisableTiming) == cudaSuccess;
        if (ok && log_on_) {
            ok = cudaHostAlloc((void**) &cb->h_logq[i], (size_t) B * N_, cudaHostAllocDefault) == cudaSuccess &&
                 cudaHostAlloc((void**) &cb->h_logd[i], (size_t) B * (N_ / 32) * sizeof(float), cudaHostAllocDefault) == cudaSuccess;
        }
    }
    if (!ok) {
        (void) cudaGetLastError();
        ctx_batch_ = cb;
        free_ctx_batch();
        (void) err;
        return false;
    }
    ctx_batch_ = cb;
    return true;
}

// STRATA_DF2_PROFILE=1 (measurement only): the round runs without its graph and an event follows every stage; the per-stage averages print at exit
struct Dflash2Drafter::Prof {
    std::vector<cudaEvent_t> ev;
    std::vector<std::string> name;
    std::vector<std::pair<std::string, double>> total;
    int64_t rounds = 0;
};

void Dflash2Drafter::prof_free() {
    if (prof_) for (auto e : prof_->ev) cudaEventDestroy(e);
    delete prof_;
    prof_ = nullptr;
}

// STRATA_DF2_SKIP=attn,head,ctx,mlp,qkvo (measurement only): leaves those parts out of the round, so the graph's GPU time without them can be read
static bool skip_part(const char* what) {
    static const std::string list = [] { const char* e = std::getenv("STRATA_DF2_SKIP"); return std::string(e ? e : ""); }();
    return !list.empty() && list.find(what) != std::string::npos;
}

void Dflash2Drafter::stamp(const char* name) {
    if (!prof_) return;
    cudaEvent_t e;
    cudaEventCreate(&e);
    cudaEventRecord(e, cs_);
    prof_->ev.push_back(e);
    prof_->name.push_back(name);
}

void Dflash2Drafter::prof_collect() {
    if (!prof_ || prof_->ev.size() < 2) return;
    cudaStreamSynchronize(cs_);
    for (size_t i = 1; i < prof_->ev.size(); ++i) {
        float ms = 0;
        cudaEventElapsedTime(&ms, prof_->ev[i - 1], prof_->ev[i]);
        auto it = std::find_if(prof_->total.begin(), prof_->total.end(), [&](const auto& t) { return t.first == prof_->name[i]; });
        if (it == prof_->total.end()) prof_->total.emplace_back(prof_->name[i], ms); else it->second += ms;
    }
    for (cudaEvent_t e : prof_->ev) cudaEventDestroy(e);
    prof_->ev.clear();
    prof_->name.clear();
    ++prof_->rounds;
}

void Dflash2Drafter::prof_report() const {
    if (!prof_ || prof_->rounds == 0) return;
    double sum = 0;
    for (const auto& t : prof_->total) sum += t.second;
    std::fprintf(stderr, "strata dflash2 profile (%lld rounds, ms per round, total %.3f):", (long long) prof_->rounds, sum / (double) prof_->rounds);
    for (const auto& t : prof_->total) std::fprintf(stderr, " %s %.3f", t.first.c_str(), t.second / (double) prof_->rounds);
    std::fputc(10, stderr);
}

const Dflash2Drafter::Tensor& Dflash2Drafter::find(const std::string& name) const {
    for (const Tensor& t : tensors_)
        if (t.name == name) return t;
    throw std::runtime_error("dflash2: tensor " + name + " is missing from the pack");
}

bool Dflash2Drafter::load(const std::string& path, int device, std::string& err) {
    device_ = device;
    const OnDevice on_device(device_);
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) { err = "dflash2: cannot open " + path; return false; }
    struct Closer { std::FILE* f; ~Closer() { std::fclose(f); } } closer{f};
    uint32_t hdr[3];
    if (std::fread(hdr, 4, 3, f) != 3 || std::memcmp(hdr, "DF2P", 4) != 0 || hdr[1] != 1) { err = "dflash2: " + path + " is not a DF2P v1 pack"; return false; }
    std::string index(hdr[2], ' ');
    if (std::fread(index.data(), 1, hdr[2], f) != hdr[2]) { err = "dflash2: the pack's index is cut short"; return false; }
    const long data_off = 12 + (long) hdr[2];
    int block = kRows, conv_kernel = 2, top_k = kernels::kDf2TopK;
    uint64_t total = 0;
    for (size_t i = 0; i < index.size();) {
        const size_t j = index.find('\n', i);
        if (j == std::string::npos) break;
        const std::string line = index.substr(i, j - i);
        i = j + 1;
        char a[256], b[64], c[256];
        long long v1, v2, v3, v4;
        if (std::sscanf(line.c_str(), "cfg %63s %255s", b, c) == 2) {
            const std::string key = b;
            if (key == "hidden") N_ = std::atoi(c);
            else if (key == "layers") L_ = std::atoi(c);
            else if (key == "heads") NH_ = std::atoi(c);
            else if (key == "kv_heads") NKV_ = std::atoi(c);
            else if (key == "head_dim") HD_ = std::atoi(c);
            else if (key == "inter") I_ = std::atoi(c);
            else if (key == "window") window_ = std::atoi(c);
            else if (key == "rope_theta") theta_ = (float) std::atof(c);
            else if (key == "eps") eps_ = (float) std::atof(c);
            else if (key == "conv_kernel") conv_kernel = std::atoi(c);
            else if (key == "block") block = std::atoi(c);
            else if (key == "top_k") top_k = std::atoi(c);
            else if (key == "conv_group") group_ = std::atoi(c);
            else if (key == "rank") rank_ = std::atoi(c);
            else if (key == "mask_token") mask_token_ = std::atoi(c);
            else if (key == "vocab") vocab_ = std::atoll(c);
            else if (key == "taps") {
                taps_.clear();
                for (const char* q = c; *q;) { taps_.push_back(std::atoi(q)); while (*q && *q != ',') ++q; if (*q == ',') ++q; }
            }
        } else if (std::sscanf(line.c_str(), "t %255s %63s %lld %lld %lld %lld", a, b, &v1, &v2, &v3, &v4) == 6) {
            if (v1 < 1 || v1 > INT_MAX || v2 < 1 || v2 > INT_MAX || v3 < 0 || v3 % 16 || v4 <= 0) {
                err = std::string("dflash2: invalid tensor dimensions or offset for ") + a;
                return false;
            }
            Tensor t;
            t.name = a; t.dtype = b; t.rows = v1; t.cols = v2; t.off = (uint64_t) v3; t.bytes = (uint64_t) v4;
            tensors_.push_back(t);
            total = std::max(total, t.off + t.bytes);
        }
    }
    auto sorted_taps = taps_;
    std::sort(sorted_taps.begin(), sorted_taps.end());
    if ((!sorted_taps.empty() && sorted_taps.front() < 0) ||
        std::adjacent_find(sorted_taps.begin(), sorted_taps.end()) != sorted_taps.end()) {
        err = "dflash2: target tap layers must be distinct and nonnegative";
        return false;
    }
    // The finish convolution holds three 1024-element tiles. The hidden, MLP and attention
    // widths are GEMM reduction dimensions (multiples of 512); projected outputs need 16 rows.
    if (tensors_.empty() || taps_.empty() || L_ < 1 || L_ > kMaxLayers ||
        HD_ != kernels::kDf2Hd || NH_ < 4 || NH_ % 4 ||
        NKV_ < 1 || (NH_ / 4) % NKV_ || (int64_t) NH_ + NKV_ > 65535 || N_ < 512 || N_ > 3072 || N_ % 512 ||
        I_ <= 0 || I_ > INT_MAX / 2 || I_ % 512 || group_ <= 0 || N_ % group_ || conv_stride() % 16 ||
        window_ < 1 || window_ > kRing - 16 || conv_kernel != 2 || block != kRows ||
        top_k != kernels::kDf2TopK || rank_ != 256 || vocab_ <= 0 || vocab_ > INT_MAX ||
        mask_token_ < 0 || mask_token_ >= vocab_) {
        err = "dflash2: unsupported DF2P geometry (check attention heads, 512-wide GEMM tiles, convolution, block, window and selector)";
        return false;
    }
    // Check the index before tiling or capturing: the GEMMs take their dimensions from
    // the weight tensors while their destination buffers are sized from the pack geometry.
    try {
        auto matrix = [&](const std::string& name, int rows, int cols) {
            const Tensor& t = find(name);
            if ((t.dtype != "q8_0" && t.dtype != "q4_0") || t.rows != rows || t.cols != cols)
                throw std::runtime_error("dflash2: unexpected matrix shape or type for " + name);
        };
        auto vector = [&](const std::string& name, int elements) {
            const Tensor& t = find(name);
            if (t.dtype != "f32" || t.rows * t.cols != elements)
                throw std::runtime_error("dflash2: unexpected float tensor shape or type for " + name);
        };
        for (const Tensor& t : tensors_) {
            const bool quant = t.dtype == "q4_0" || t.dtype == "q8_0";
            const uint64_t ne = (uint64_t) t.rows * t.cols;
            const bool book = t.name.find("_codebook") != std::string::npos;
            if ((quant && !book && (t.cols % 512 || t.rows % 16)) ||
                (quant && t.cols % 32) ||
                t.bytes != (quant ? ne / 32 * (t.dtype == "q4_0" ? 18 : 34) : ne * (t.dtype == "bf16" ? 2 : 4)))
                throw std::runtime_error("dflash2: invalid storage size or tile shape for " + t.name);
        }
        matrix("fc.weight", N_, (int) taps_.size() * N_);
        vector("hidden_norm.weight", N_);
        vector("norm.weight", N_);
        for (int l = 0; l < L_; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            for (const char* conv : {"attention_conv.", "mlp_conv."}) {
                matrix(p + conv + "kernel_projection.weight", conv_stride(), N_);
                vector(p + conv + "base_kernel", 4 * N_);
            }
            vector(p + "input_layernorm.weight", N_);
            vector(p + "post_attention_layernorm.weight", N_);
            vector(p + "self_attn.q_norm.weight", HD_);
            vector(p + "self_attn.k_norm.weight", HD_);
            matrix(p + "self_attn.q_proj.weight", NH_ * HD_, N_);
            matrix(p + "self_attn.k_proj.weight", NKV_ * HD_, N_);
            matrix(p + "self_attn.v_proj.weight", NKV_ * HD_, N_);
            matrix(p + "self_attn.o_proj.weight", N_, NH_ * HD_);
            matrix(p + "mlp.gate_proj.weight", I_, N_);
            matrix(p + "mlp.up_proj.weight", I_, N_);
            matrix(p + "mlp.down_proj.weight", N_, I_);
        }
        matrix("candidate_selector.hidden_projection.weight", rank_, N_);
        const auto& pred = find("candidate_selector.predecessor_codebook");
        const auto& succ = find("candidate_selector.successor_codebook");
        if ((pred.dtype != "bf16" && pred.dtype != "q4_0") || pred.dtype != succ.dtype ||
            pred.rows != vocab_ || succ.rows != vocab_ || pred.cols != rank_ || succ.cols != rank_)
            throw std::runtime_error("dflash2: selector codebooks disagree with the pack geometry");
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    if (cudaMalloc((void**) &blob_, total) != cudaSuccess) { err = "dflash2: the pack does not fit in VRAM (" + std::to_string(total >> 20) + " MiB)"; return false; }
    vram_ += total;
    uint64_t max_bytes = 0;
    for (const Tensor& t : tensors_) max_bytes = std::max(max_bytes, t.bytes);
    std::vector<uint8_t> stage(max_bytes);
    uint8_t* tmp = nullptr;
    if (cudaMalloc((void**) &tmp, max_bytes) != cudaSuccess) { err = "dflash2: upload scratch"; return false; }
    struct TmpFree { uint8_t* p; ~TmpFree() { cudaFree(p); } } tmp_free{tmp};
    for (const Tensor& t : tensors_) {
#if defined(_WIN32)
        _fseeki64(f, data_off + (long long) t.off, SEEK_SET);
#else
        fseeko(f, data_off + (off_t) t.off, SEEK_SET);
#endif
        if (std::fread(stage.data(), 1, t.bytes, f) != t.bytes) { err = "dflash2: the pack is shorter than its index"; return false; }
        if (t.dtype == "q8_0") {   // GGUF blocks -> the tiled qs plane at the tensor's offset, then the d plane (same total bytes)
            if (cudaMemcpy(tmp, stage.data(), t.bytes, cudaMemcpyHostToDevice) != cudaSuccess) { err = "dflash2: weight upload failed"; return false; }
            kernels::df2_q8_tile(tmp, blob_ + t.off, blob_ + t.off + (uint64_t) t.rows * (uint64_t) t.cols, (int) t.cols, t.rows * t.cols / 32, nullptr);
            if (cudaDeviceSynchronize() != cudaSuccess) { err = "dflash2: weight conversion failed"; return false; }
        } else if (t.dtype == "q4_0" && t.name.find("_codebook") != std::string::npos) {   // the selector's Q4_0 rows stay in block order (read row by row)
            if (cudaMemcpy(blob_ + t.off, stage.data(), t.bytes, cudaMemcpyHostToDevice) != cudaSuccess) { err = "dflash2: weight upload failed"; return false; }
        } else if (t.dtype == "q4_0") {   // GGML Q4_0 blocks -> the tiled nibble plane at the tensor's offset, then the d plane (same total bytes)
            if (cudaMemcpy(tmp, stage.data(), t.bytes, cudaMemcpyHostToDevice) != cudaSuccess) { err = "dflash2: weight upload failed"; return false; }
            kernels::df2_q4_tile(tmp, blob_ + t.off, blob_ + t.off + (uint64_t) t.rows * (uint64_t) t.cols / 2, (int) t.cols, t.rows * t.cols / 32, nullptr);
            if (cudaDeviceSynchronize() != cudaSuccess) { err = "dflash2: weight conversion failed"; return false; }
            q4_ = true;
        } else if (cudaMemcpy(blob_ + t.off, stage.data(), t.bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "dflash2: weight upload failed";
            return false;
        }
    }
    if (!make_streams(err)) return false;
    return alloc(err);
}

bool Dflash2Drafter::make_streams(std::string& err) {
    // the draft round runs while the verifier's async commit still has work on the card: a high-priority stream keeps it from queueing behind that
    // (CUDA by default; on HIP only with STRATA_DF2_PRIO=1, where the engine's other streams keep the default priority)
    int prio_lo = 0, prio_hi = 0;
#if defined(STRATA_USE_HIP)
    static const bool hi_prio = [] { const char* e = std::getenv("STRATA_DF2_PRIO"); return e && e[0] == '1'; }();
    if (hi_prio) hipDeviceGetStreamPriorityRange(&prio_lo, &prio_hi);
    if (hipStreamCreateWithPriority(&cs_, hipStreamNonBlocking, hi_prio ? prio_hi : 0) != cudaSuccess ||
        hipStreamCreateWithPriority(&cs2_, hipStreamNonBlocking, hi_prio ? prio_hi : 0) != cudaSuccess) {
#else
    static const bool hi_prio = [] { const char* e = std::getenv("STRATA_DF2_PRIO"); return !(e && e[0] == '0'); }();
    cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi);
    if (cudaStreamCreateWithPriority(&cs_, cudaStreamNonBlocking, hi_prio ? prio_hi : 0) != cudaSuccess ||
        cudaStreamCreateWithPriority(&cs2_, cudaStreamNonBlocking, hi_prio ? prio_hi : 0) != cudaSuccess) {
#endif
        err = "dflash2: stream";
        return false;
    }
    for (auto& e : ev_hs_)
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) { err = "dflash2: head events"; return false; }
    if (cudaEventCreateWithFlags(&ev_fork_, cudaEventDisableTiming) != cudaSuccess || cudaEventCreateWithFlags(&ev_join_, cudaEventDisableTiming) != cudaSuccess) {
        err = "dflash2: events";
        return false;
    }
    for (int l = 0; l < L_; ++l)
        if (cudaEventCreateWithFlags(&ev_ctx_[l], cudaEventDisableTiming) != cudaSuccess) { err = "dflash2: events"; return false; }
    if (const char* e = std::getenv("STRATA_DF2_PROFILE"); e && e[0] == '1') prof_ = new Prof();
    if (const char* e = std::getenv("STRATA_DF2_TIMING"); e && e[0] == '1') {
        timing_ = true;
        if (cudaEventCreate(&ev_a_) != cudaSuccess || cudaEventCreate(&ev_b_) != cudaSuccess) {
            err = "dflash2: timing events";
            return false;
        }
    }
    return true;
}

size_t Dflash2Drafter::attention_partial_floats() const {
    return (size_t) kernels::kDf2MaxChunks * (NH_ / 4) * 32 * 130;
}

bool Dflash2Drafter::alloc(std::string& err) {
    auto dev = [&](auto** p, size_t n) {
        using T = std::remove_pointer_t<std::remove_reference_t<decltype(*p)>>;
        if (cudaMalloc((void**) p, n * sizeof(T)) != cudaSuccess) return false;
        vram_ += n * sizeof(T);
        return true;
    };
    const size_t B = kRows;
    const size_t context_width = taps_.size() * N_;
    const size_t block_width = std::max({N_, NH_ * HD_, I_});
    bool ok = dev(&d_meta_, 32) && dev(&xq_, kernels::native_q8_1_bytes(N_, kRows) + 4096) && dev(&xil_, kernels::native_q8_1_il_bytes(N_, kRows) + 4096) &&
              dev(&xqp_, B * block_width + 4096) && dev(&xdp_, B * block_width / 32 + 64) &&
              dev(&xqc_, B * context_width + 4096) && dev(&xdc_, B * context_width / 32 + 64) && dev(&rt_ctx_, 2 * B * 128) && dev(&rope_inv_, 64) &&
              dev(&fcy_, B * N_) && dev(&hctx_, B * N_) && dev(&kc_, B * NKV_ * HD_) && dev(&vc_, B * NKV_ * HD_) && dev(&h_, B * N_) && dev(&xn_, B * N_) &&
              dev(&xc_, B * N_) && dev(&dyn_, B * conv_stride()) && dev(&q_, B * NH_ * HD_) && dev(&qn_, B * NH_ * HD_) && dev(&k_, B * NKV_ * HD_) && dev(&v_, B * NKV_ * HD_) &&
              dev(&kblk_, B * NKV_ * HD_) && dev(&ao_, B * NH_ * HD_) && dev(&o_, B * N_) && dev(&gate_, B * I_) && dev(&up_, B * I_) && dev(&mlp_, B * N_) &&
              dev(&part_, attention_partial_floats()) && dev(&fn_, B * N_) && dev(&topval_, kDrafts * 16) && dev(&toptok_, kDrafts * 16) &&
              dev(&hsel_, kDrafts * rank_) && dev(&topscratch_, (size_t) kDrafts * kernels::kDf2TopBlocks * kernels::kDf2TopK * 2);
    ok = ok && dev(&landing_, (size_t) std::max<int>(kRows, strata::kernels::kVerifyLongT) * std::max<size_t>(taps_.size(), 1) * (size_t) N_);
    ring_bf16_ = kernels::df2_bf16_ring_supported();
    const size_t ring_bytes = ring_plane_bytes();
    for (int l = 0; ok && l < L_; ++l) {
        ok = cudaMalloc(&kring_[l], ring_bytes) == cudaSuccess && cudaMalloc(&vring_[l], ring_bytes) == cudaSuccess;
        if (ok) vram_ += 2 * (uint64_t) ring_bytes;
    }
    if (!ok) { err = "dflash2: the drafter's buffers do not fit in VRAM"; return false; }
    void* hd = nullptr;
    void* dd = nullptr;
    if (!mapped(32 * 4, (void**) &hd, &dd)) { err = "dflash2: mapped staging"; return false; }
    h_meta_ = (int32_t*) hd;
    m_meta_ = (int32_t*) dd;
    if (!mapped(128 * 4, &hd, &dd)) { err = "dflash2: mapped output"; return false; }
    h_out_ = (int32_t*) hd;
    out_tok_ = (int32_t*) dd;            // the select kernel writes the 7 picks here (host-visible) ...
    out_prob_ = (float*) dd + 16;        // ... and their probabilities at +16 ints
    rt_blk_ = rt_ctx_ + B * 128;
    // A runtime clone initializes only on its own stream; it must not fence every live slot.
    if (cudaMalloc((void**) &tag_, (size_t) kRing * 8) != cudaSuccess) { err = "dflash2: ring tags"; return false; }
    vram_ += (uint64_t) kRing * 8;
    auto zero = [&](void* p, size_t bytes) { return cudaMemsetAsync(p, 0, bytes, cs_) == cudaSuccess; };
    ok = cudaMemsetAsync(tag_, 0xff, (size_t) kRing * 8, cs_) == cudaSuccess && zero(rt_ctx_, 2 * B * 128 * 4) &&
         zero(xqp_, B * block_width + 4096) && zero(xdp_, (B * block_width / 32 + 64) * 4) &&
         zero(xqc_, B * context_width + 4096) && zero(xdc_, (B * context_width / 32 + 64) * 4);
    for (int l = 0; ok && l < L_; ++l) ok = zero(kring_[l], ring_bytes) && zero(vring_[l], ring_bytes);
    if (!ok) { err = "dflash2: buffer initialization"; return false; }
    kernels::df2_rope_inv(theta_, rope_inv_, cs_);
    for (int64_t& t : slot_pos_) t = -1;
    init_ring_log();
    if (cudaStreamSynchronize(cs_) != cudaSuccess) { err = "dflash2: buffer initialization sync"; return false; }
    return true;
}

bool Dflash2Drafter::bind_raw(EmbedFn embed, const void* head_w, int head_type, int64_t head_rows, const std::vector<int32_t>& vocab, std::string& err) {
    const OnDevice on_device(device_);
#if !defined(STRATA_USE_HIP)
    invalidate_draft_group();
#endif
    embed_ = std::move(embed);
    head_w_ = head_w;
    head_type_ = head_type;
    n_dvocab_ = head_rows;
    if (!vocab.empty()) {
        n_dvocab_ = (int64_t) vocab.size();
        if (dhead_shared_) {   // the MTP drafter's copy of the same vocabulary (checked in bind)
            dvocab_ = const_cast<int32_t*>(shared_.vocab_dev);
        } else {
            if (cudaMalloc((void**) &dvocab_, vocab.size() * 4) != cudaSuccess) { err = "dflash2: draft vocabulary"; return false; }
            vram_ += vocab.size() * 4;
            cudaMemcpy(dvocab_, vocab.data(), vocab.size() * 4, cudaMemcpyHostToDevice);
        }
    }
    if ((n_dvocab_ + kernels::kDf2TopBlocks - 1) / kernels::kDf2TopBlocks > 4096) { err = "dflash2: the head has too many rows for the top-k"; return false; }
    if (!logits_ && cudaMalloc((void**) &logits_, (size_t) kDrafts * (size_t) n_dvocab_ * 4) != cudaSuccess) { err = "dflash2: the draft logits do not fit"; return false; }
    vram_ += (uint64_t) kDrafts * (uint64_t) n_dvocab_ * 4;
    bound_ = true;
    return true;
}

#ifndef STRATA_DF2_NO_BIND   // the split engine (src/split) binds through bind_raw only: bind() copies head rows between cards with the peer API
bool Dflash2Drafter::bind(const WeightTable& wt, const NativeHead* head, const std::string& vocab_file, std::string& err, int head_device) {
    const OnDevice on_device(device_);
    if (head == nullptr || !head->loaded()) { err = "dflash2: the drafter needs the native head (--native)"; return false; }
    const WeightRef* we = wt.find("token_embd.weight");
    if (we == nullptr && native_embed() == nullptr) { err = "dflash2: token_embd.weight is missing"; return false; }   // (a later stage of a layer split may not carry it: the native table serves)
    EmbedFn embed = [we](const int32_t* tok, int n, float* out, cudaStream_t cs) {
        if (const NativeEmbed* ne = native_embed()) {
            ne->gather_dev(tok, n, out, cs);
        } else if (we != nullptr) {
            const auto* codes = (const uint8_t*) we->data;
            const auto* scales = (const float*) (codes + we->codes_bytes);
            const auto* offsets = we->has_offset ? (const float*) (codes + we->codes_bytes + we->scales_bytes) : nullptr;
            kernels::embedding_gather_dev(codes, scales, offsets, tok, n, we->ne0, we->code_bits, we->code_bias, we->group_elems,
                                          (uint64_t) (we->ne0 / (8 / we->code_bits)), (uint64_t) (we->ne0 / we->group_elems), out, cs);
        }
    };
    std::vector<int32_t> vocab;
    // STRATA_DF2_HEAD=native: the drafter runs its head on the target's own resident head (every vocabulary row, no 213 MiB pruned copy, no vocabulary file read)
    // (a head on another card, a layer split's last stage, is not read in place: the pruned copy is gathered there and copied over, as before)
    const bool head_native = Dflash2Drafter::head_native() && (head_device < 0 || head_device == device_);
    if (!vocab_file.empty() && !head_native) {
        if (std::FILE* vf = std::fopen(vocab_file.c_str(), "rb")) {
            std::fseek(vf, 0, SEEK_END);
            const long size = std::ftell(vf);
            std::fseek(vf, 0, SEEK_SET);
            if (size >= 4 && size % 4 == 0) {
                vocab.resize((size_t) size / 4);
                if (std::fread(vocab.data(), 4, vocab.size(), vf) != vocab.size()) vocab.clear();
            }
            std::fclose(vf);
        }
    }
    const void* hw = head->weights();
    const int64_t row_bytes = (int64_t) head->row_bytes();
    int64_t head_rows = row_bytes > 0 ? (int64_t) (head->weight_bytes() / (uint64_t) row_bytes) : 0;
    if (head_rows != vocab_ || kernels::native_mmvq_weight_bytes(head->type(), N_, 1) != head->row_bytes()) {
        err = "dflash2: the target head and drafter have different hidden or vocabulary sizes";
        return false;
    }
    if (std::any_of(vocab.begin(), vocab.end(), [&](int32_t id) { return id < 0 || id >= head_rows; })) {
        err = "dflash2: token outside the target vocabulary in the draft subset";
        return false;
    }
    if (!vocab.empty() && shared_.rows != nullptr && !std::getenv("STRATA_DF2_SHARE_HEAD_OFF") && shared_.type == head->type() &&
        shared_.n == (int64_t) vocab.size() && shared_.vocab_host != nullptr && *shared_.vocab_host == vocab && shared_.vocab_dev != nullptr) {
        // DF-05: the MTP drafter gathered these very rows (same vocabulary ids in the same order, the main head's own layout and type): use them
        dhead_ = const_cast<uint8_t*>(shared_.rows);
        dhead_shared_ = true;
        hw = dhead_;
        head_rows = (int64_t) vocab.size();
    } else if (!vocab.empty() && head_device >= 0 && head_device != device_) {
        // the head is on another card: gather the subset's rows there, copy them over once
        const size_t bytes = (size_t) ((int64_t) vocab.size() * row_bytes);
        uint8_t* tmp = nullptr;
        int32_t* dv = nullptr;
        {
            const OnDevice on_head(head_device);
            if (cudaMalloc((void**) &dv, vocab.size() * 4) != cudaSuccess || cudaMalloc((void**) &tmp, bytes) != cudaSuccess) {
                if (dv) cudaFree(dv);
                err = "dflash2: the draft vocabulary's head rows do not fit on the head's card";
                return false;
            }
            cudaMemcpy(dv, vocab.data(), vocab.size() * 4, cudaMemcpyHostToDevice);
            kernels::gather_rows((const uint8_t*) hw, row_bytes, dv, (int64_t) vocab.size(), tmp, nullptr);
            cudaDeviceSynchronize();
            cudaFree(dv);
        }
        if (cudaMalloc((void**) &dhead_, bytes) != cudaSuccess) {
            { const OnDevice on_head(head_device); cudaFree(tmp); }
            err = "dflash2: the draft vocabulary's head rows do not fit";
            return false;
        }
        const cudaError_t pe = cudaMemcpyPeer(dhead_, device_, tmp, head_device, bytes);
        { const OnDevice on_head(head_device); cudaFree(tmp); }
        if (pe != cudaSuccess) { err = std::string("dflash2: the head rows' copy to the drafter's card: ") + cudaGetErrorString(pe); return false; }
        vram_ += bytes;
        hw = dhead_;
        head_rows = (int64_t) vocab.size();
    } else if (!vocab.empty() && head->is_split()) {
        const size_t bytes = (size_t) ((int64_t) vocab.size() * row_bytes);
        if (cudaMalloc((void**) &dhead_, bytes) != cudaSuccess) {
            err = "dflash2: the draft vocabulary's head rows do not fit";
            return false;
        }
        if (!head->gather_rows(vocab.data(), (int64_t) vocab.size(), device_, dhead_, err)) {
            cudaFree(dhead_);
            dhead_ = nullptr;
            return false;
        }
        vram_ += bytes;
        hw = dhead_;
        head_rows = (int64_t) vocab.size();
    } else if (!vocab.empty()) {
        int32_t* dv = nullptr;
        if (cudaMalloc((void**) &dv, vocab.size() * 4) != cudaSuccess || cudaMalloc((void**) &dhead_, (size_t) ((int64_t) vocab.size() * row_bytes)) != cudaSuccess) {
            if (dv) cudaFree(dv);
            err = "dflash2: the draft vocabulary's head rows do not fit";
            return false;
        }
        cudaMemcpy(dv, vocab.data(), vocab.size() * 4, cudaMemcpyHostToDevice);
        kernels::gather_rows((const uint8_t*) hw, row_bytes, dv, (int64_t) vocab.size(), dhead_, nullptr);
        cudaDeviceSynchronize();
        cudaFree(dv);
        vram_ += (uint64_t) ((int64_t) vocab.size() * row_bytes);
        hw = dhead_;
        head_rows = (int64_t) vocab.size();
    }
    if (!bind_raw(embed, hw, head->type(), head_rows, vocab, err)) return false;
    std::fprintf(stderr, "strata dflash2: %lld-token draft head (%.1f MiB%s), drafter %.0f MiB of VRAM (%s weights)\n", (long long) n_dvocab_,
                 (double) (n_dvocab_ * row_bytes) / 1048576.0, dhead_shared_ ? ", the MTP drafter's copy, no second one" : "", (double) vram_ / 1048576.0, q4_ ? "Q4_0" : "Q8_0");
    // the pack's selector codebooks as Q4_0 rows (tools/dflash2_pack.py --q4_0-selector; strata_control/drafting.py reads this text from the program to know it can use that pack)
    if (find("candidate_selector.predecessor_codebook").dtype == "q4_0")
        std::fprintf(stderr, "strata dflash2: selector codebooks: Q4_0 rows (about 174 MiB less than bf16)\n");
    return true;
}

#endif  // STRATA_DF2_NO_BIND
void Dflash2Drafter::gemm(std::initializer_list<const char*> names, std::initializer_list<float*> outs, int ncols, cudaStream_t cs,
                           const uint8_t* xq, const float* xd, bool prefer_tc) {
    kernels::Df2Mat mats[3];
    int n = 0, n_in = 0;
    auto o = outs.begin();
    for (const char* name : names) {
        const Tensor& t = find(name);
        mats[n] = kernels::Df2Mat{blob_ + t.off, *o++, (int) t.rows, t.dtype == "q4_0"};
        if (n == 0) n_in = (int) t.cols;
        ++n;
    }
    kernels::df2_gemm(mats, n, xq, xd, n_in, ncols, cs, prefer_tc);
}

// The part of a context update after the activations are quantized: per layer the keys and values (projection, k-norm, rope, ring write).  Also what a ring
// rebuild runs over logged rows: `xq` / `xd` are then the log's codes and scales, `pos` the rows' positions (device), rt_ctx_ their rope table.
bool Dflash2Drafter::record_kv(int n, cudaStream_t cs, const uint8_t* xq, const float* xd, const int32_t* pos,
                                std::string& err, Dflash2Drafter* peer) {
    using namespace kernels;
    try {
        for (int l = 0; l < L_; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            const std::string kp = p + "self_attn.k_proj.weight", vp = p + "self_attn.v_proj.weight";
            gemm({kp.c_str(), vp.c_str()}, {kc_, vc_}, n, cs, xq, xd, /*prefer_tc=*/true);
            stamp("gemm:kp");
#if !defined(STRATA_USE_HIP)
            if (peer) {
                df2_kv_ring_pair(kc_, vc_, f32(p + "self_attn.k_norm.weight"), pos, rt_ctx_,
                                 {kring_[l], vring_[l], tag_, d_meta_ + 18},
                                 {peer->kring_[l], peer->vring_[l], peer->tag_, peer->d_meta_ + 18},
                                 d_meta_ + 19, kRing, n, NKV_, eps_, cs);
            } else
#else
            (void) peer;
#endif
            if (ring_bf16_)
                df2_kv_ring_bf16(kc_, vc_, f32(p + "self_attn.k_norm.weight"), pos, rt_ctx_, static_cast<uint16_t*>(kring_[l]), static_cast<uint16_t*>(vring_[l]), kRing, n, NKV_, eps_, cs, tag_, d_meta_ + 18);
            else
                df2_kv_ring(kc_, vc_, f32(p + "self_attn.k_norm.weight"), pos, rt_ctx_, static_cast<float*>(kring_[l]), static_cast<float*>(vring_[l]), kRing, n, NKV_, eps_, cs, tag_, d_meta_ + 18);
            stamp("df2_kv_ring");
            if (fork_) cudaEventRecord(ev_ctx_[l], cs);   // layer l's keys and values are in the ring
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return true;
}

bool Dflash2Drafter::record_context(const float* taps, int n, cudaStream_t cs, std::string& err, bool rope, Dflash2Drafter* peer) {
    using namespace kernels;
    if (skip_part("ctx")) return true;
    try {
        const int tap_n = (int) taps_.size() * N_;
        if (rope) df2_rope_table_inv(d_meta_ + 0, n, rope_inv_, rt_ctx_, cs);
        stamp("df2_rope_table");
#if !defined(STRATA_USE_HIP)
        if (peer) df2_quant_pair(taps, d_meta_ + 19, tap_n, n, xqc_, xdc_, cs);
        else
#endif
            df2_quant_rows(taps, tap_n, n, xqc_, xdc_, cs);
        stamp("df2_quant_rows");
        gemm({"fc.weight"}, {fcy_}, n, cs, xqc_, xdc_, /*prefer_tc=*/true);
        stamp("gemm:fc");
        df2_rms_quant(fcy_, f32("hidden_norm.weight"), nullptr, n, N_, eps_, xqc_, xdc_, cs);
        stamp("df2_rms_quant");
        if (log_on_) {   // the ring log: these codes and scales are all the K/V of all layers are made from (see begin_request)
            cudaMemcpyAsync(h_logq_, xqc_, (size_t) n * N_, cudaMemcpyDeviceToHost, cs);
            cudaMemcpyAsync(h_logd_, xdc_, (size_t) n * (N_ / 32) * 4, cudaMemcpyDeviceToHost, cs);
        }
        if (!record_kv(n, cs, xqc_, xdc_, d_meta_, err, peer)) return false;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return true;
}

bool Dflash2Drafter::record_block(cudaStream_t cs, std::string& err, bool rope, Dflash2Drafter* const* lanes, int count, bool packed_head) {
    using namespace kernels;
    try {
        static const bool causal = [] {
            const char* mode = std::getenv("STRATA_DF2_ATTN_MODE");
            return dflash2_causal_attention(mode ? mode : "", kGeometryName);
        }();
        const int B = kRows;
        // Only the projections span blocks. Convolution row zero must never see the other block's last mask.
        Dflash2Drafter* solo = this;
        if (!lanes) lanes = &solo;
        const auto each = [&](auto op) { for (int i = 0; i < count; ++i) op(*lanes[i]); };
        using Output = float* Dflash2Drafter::*;
        const auto project = [&](std::initializer_list<const char*> names, std::initializer_list<Output> outputs) {
            Df2Mat mats[3];
            int n = 0, n_in = 0;
            for (const char* name : names) {
                const Tensor& t = find(name);
                n_in = (int) t.cols;
                mats[n] = {blob_ + t.off, this->*outputs.begin()[n], (int) t.rows, t.dtype == "q4_0"};
                ++n;
            }
#if !defined(STRATA_USE_HIP)
            if (count > 1) {
                Df2Block blocks[kVerifyMaxT];
                for (int i = 0; i < count; ++i) {
                    blocks[i] = {lanes[i]->xqp_, lanes[i]->xdp_, {}};
                    for (int m = 0; m < n; ++m) blocks[i].y[m] = lanes[i]->*outputs.begin()[m];
                }
                df2_gemm_group(mats, n, blocks, count, n_in, cs);
                return;
            }
#endif
            df2_gemm(mats, n, xqp_, xdp_, n_in, B, cs);
        };
        if (rope) each([&](auto& d) { df2_rope_table_inv(d.d_meta_ + 8, B, rope_inv_, d.rt_blk_, cs); });
        stamp("df2_rope_table");
        each([&](auto& d) { d.embed_(d.d_meta_ + 24, B, d.h_, cs); });
        stamp("embed_");
        each([&](auto& d) { df2_rms_quant(d.h_, f32("layers.0.input_layernorm.weight"), d.xn_, B, N_, eps_, d.xqp_, d.xdp_, cs); });
        stamp("df2_rms_quant");
        for (int l = 0; l < L_; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            const float* base_a = f32(p + "attention_conv.base_kernel");
            const float* base_m = f32(p + "mlp_conv.base_kernel");
            const std::string akp = p + "attention_conv.kernel_projection.weight", mkp = p + "mlp_conv.kernel_projection.weight";
            const std::string qp = p + "self_attn.q_proj.weight", kp = p + "self_attn.k_proj.weight", vp = p + "self_attn.v_proj.weight";
            const std::string gp = p + "mlp.gate_proj.weight", up = p + "mlp.up_proj.weight";
            const std::string op = p + "self_attn.o_proj.weight";
            if (!skip_part("tiny")) project({akp.c_str()}, {&Dflash2Drafter::dyn_});
            stamp("gemm:akp");
            if (!skip_part("small")) each([&](auto& d) { df2_conv_quant(d.xn_, d.dyn_, conv_stride(), base_a, B, N_, group_, d.xqp_, d.xdp_, cs); });
            stamp("df2_conv_quant");
            if (!skip_part("qkvo")) project({qp.c_str(), kp.c_str(), vp.c_str()}, {&Dflash2Drafter::q_, &Dflash2Drafter::k_, &Dflash2Drafter::v_});
            stamp("gemm:qp");
            if (!skip_part("small")) each([&](auto& d) {
                df2_norm_rope_qk(d.q_, d.k_, f32(p + "self_attn.q_norm.weight"), f32(p + "self_attn.k_norm.weight"),
                                 d.rt_blk_, d.qn_, d.kblk_, B, NH_, NKV_, eps_, cs);
            });
            stamp("df2_norm_rope_qk");
            if (fork_) cudaStreamWaitEvent(cs, ev_ctx_[l], 0);   // the context update has written this layer's ring
            if (!skip_part("attn")) each([&](auto& d) {
                if (ring_bf16_)
                    df2_attention_bf16(d.qn_, static_cast<const uint16_t*>(d.kring_[l]), static_cast<const uint16_t*>(d.vring_[l]),
                                       d.kblk_, d.v_, d.d_meta_ + 17, kRing, window_, NH_, NKV_, d.part_, d.xqp_, d.xdp_,
                                       cs, d.tag_, d.d_meta_ + 18, causal);
                else
                    df2_attention(d.qn_, static_cast<const float*>(d.kring_[l]), static_cast<const float*>(d.vring_[l]),
                                  d.kblk_, d.v_, d.d_meta_ + 17, kRing, window_, NH_, NKV_, d.part_, d.xqp_, d.xdp_,
                                  cs, d.tag_, d.d_meta_ + 18, causal);
            });
            stamp("df2_attention");
            if (!skip_part("qkvo")) project({op.c_str()}, {&Dflash2Drafter::o_});
            stamp("gemm:o_proj");
            if (!skip_part("small")) each([&](auto& d) {
                df2_conv_rms_quant(d.o_, d.dyn_ + conv_stride() / 2, conv_stride(), base_a + 2 * N_, d.h_,
                                   f32(p + "post_attention_layernorm.weight"), d.xn_, B, N_, group_, eps_, d.xqp_, d.xdp_, cs);
            });
            stamp("df2_conv_rms_quant");
            if (!skip_part("tiny")) project({mkp.c_str()}, {&Dflash2Drafter::dyn_});
            stamp("gemm:mkp");
            if (!skip_part("small")) each([&](auto& d) { df2_conv_quant(d.xn_, d.dyn_, conv_stride(), base_m, B, N_, group_, d.xqp_, d.xdp_, cs); });
            stamp("df2_conv_quant");
            if (!skip_part("mlp")) project({gp.c_str(), up.c_str()}, {&Dflash2Drafter::gate_, &Dflash2Drafter::up_});
            stamp("gemm:gp");
            if (!skip_part("small")) each([&](auto& d) { df2_swiglu_quant(d.gate_, d.up_, B, I_, d.xqp_, d.xdp_, cs); });
            stamp("df2_swiglu_quant");
            if (!skip_part("mlp")) project({(p + "mlp.down_proj.weight").c_str()}, {&Dflash2Drafter::mlp_});
            stamp("gemm:mlp.down_proj");
            // the next layer's input norm, or after the last layer the final norm (-> fn_, the rows the head and the selector read)
            const std::string next_gamma = l + 1 < L_ ? "layers." + std::to_string(l + 1) + ".input_layernorm.weight" : std::string("norm.weight");
            if (!skip_part("small")) each([&](auto& d) {
                df2_conv_rms_quant(d.mlp_, d.dyn_ + conv_stride() / 2, conv_stride(), base_m + 2 * N_, d.h_, f32(next_gamma),
                                   l + 1 < L_ ? d.xn_ : d.fn_, B, N_, group_, eps_, d.xqp_, d.xdp_, cs);
            });
            stamp("df2_conv_rms_quant");
        }
#if !defined(STRATA_USE_HIP)
        if (packed_head) return record_group_selectors(lanes, count, cs, err);
#else
        (void) packed_head;
#endif
        for (int i = 0; i < count; ++i) if (!lanes[i]->record_selector(cs, err)) return false;
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

void Dflash2Drafter::record_head(const void* weights, int vocab_rows, const void* xq, float* logits, int rows, cudaStream_t cs) {
    using namespace kernels;
    if (skip_part("head")) return;
    static const bool il_on = [] { const char* e = std::getenv("STRATA_DF2_HEAD_IL"); return !(e && e[0] == '0'); }();
    if (il_on && native_mmvq_il_supported(head_type_, rows, vocab_rows)) {
        native_q8_1_interleave(xq, xil_, N_, rows, cs);
        native_mmvq_il(head_type_, weights, xq, xil_, logits, N_, vocab_rows, rows, cs);
    } else {
        native_mmvq(head_type_, weights, xq, logits, N_, vocab_rows, rows, cs);
    }
}

#if !defined(STRATA_USE_HIP)
bool Dflash2Drafter::record_group_selectors(Dflash2Drafter* const* lanes, int count, cudaStream_t cs, std::string& err) {
    using namespace kernels;
    // The MLP gate and attention partials are dead. Reuse them for the head's packed
    // quantized columns and logits: no extra device allocation, even for a full vocabulary.
    auto* q = reinterpret_cast<uint8_t*>(gate_);
    const size_t row_bytes = native_q8_1_bytes(N_, 1);
    const int limit = (int) std::min((size_t) kVerifyMaxT, (kRows * sizeof(float) * I_) / row_bytes);
    const size_t part_floats = attention_partial_floats();
    for (int begin = 0; begin < count;) {
        auto& first = *lanes[begin];
        int end = begin, rows = 0;
        while (end < count && lanes[end]->head_w_ == first.head_w_ && lanes[end]->head_type_ == first.head_type_ &&
               lanes[end]->n_dvocab_ == first.n_dvocab_ && rows + lanes[end]->ndraft_ <= limit)
            rows += lanes[end++]->ndraft_;
        // Registered Q8 heads may have been repacked in place. Their registered pointer
        // (not a vocabulary slice into it) must go to the normal slot head dispatcher.
        if (end < begin + 2 || (first.head_type_ == GGML_Q8_0 &&
                native_q8_0_packed_lookup(first.head_w_, nullptr, nullptr, nullptr, nullptr))) {
            if (!first.record_selector(cs, err)) return false;
            ++begin;
            continue;
        }
        int offset = 0;
        for (int s = begin; s < end; ++s) {
            auto& d = *lanes[s];
            native_quantize_q8_1(d.fn_ + N_, q + row_bytes * offset, N_, d.ndraft_, cs);
            offset += d.ndraft_;
        }
        const int vocab = (int) first.n_dvocab_;
        const size_t weight_row = native_mmvq_weight_bytes(first.head_type_, N_, 1);
        const int stripe = std::min(vocab, (int) (part_floats / rows / 128) * 128);
        for (int v = 0; v < vocab; v += stripe) {
            const int width = std::min(stripe, vocab - v);
            first.record_head(static_cast<const uint8_t*>(first.head_w_) + (size_t) v * weight_row,
                              width, q, part_, rows, cs);
            if (stripe == vocab) break;  // selectors read the packed head directly
            offset = 0;
            for (int s = begin; s < end; ++s) {
                auto& d = *lanes[s];
                const auto status = cudaMemcpy2DAsync(d.logits_ + v, vocab * sizeof(float),
                    part_ + (size_t) offset * width, width * sizeof(float), width * sizeof(float),
                    d.ndraft_, cudaMemcpyDeviceToDevice, cs);
                if (status != cudaSuccess) { err = std::string("dflash2: head stripe: ") + cudaGetErrorString(status); return false; }
                offset += d.ndraft_;
            }
        }
        offset = 0;
        for (int s = begin; s < end; ++s) {
            auto& d = *lanes[s];
            const float* logits = stripe == vocab ? part_ + (size_t) offset * vocab : d.logits_;
            if (!d.record_selector(cs, err, logits)) return false;
            offset += d.ndraft_;
        }
        begin = end;
    }
    return true;
}
#endif

bool Dflash2Drafter::record_selector(cudaStream_t cs, std::string& err, const float* packed_logits) {
    using namespace kernels;
    try {
        if (!packed_logits) native_quantize_q8_1(fn_ + N_, xq_, N_, ndraft_, cs);
        df2_quant_rows(fn_ + N_, N_, ndraft_, xqp_, xdp_, cs);   // and the selector projection's
        const bool hs_fork = fork_ && cs2_ != nullptr && ev_hs_[0] != nullptr;   // the selector's projection beside the head, the top-k and their launches
        if (hs_fork) {
            cudaEventRecord(ev_hs_[0], cs);
            cudaStreamWaitEvent(cs2_, ev_hs_[0], 0);
            gemm({"candidate_selector.hidden_projection.weight"}, {hsel_}, ndraft_, cs2_, xqp_, xdp_);
            cudaEventRecord(ev_hs_[1], cs2_);
        }
        if (!packed_logits) record_head(head_w_, (int) n_dvocab_, xq_, logits_, ndraft_, cs);
        stamp("native_mmvq");
        df2_topk(packed_logits ? packed_logits : logits_, (int) n_dvocab_, dvocab_, ndraft_, topscratch_, topval_, toptok_, cs);
        stamp("df2_topk");
        if (hs_fork) cudaStreamWaitEvent(cs, ev_hs_[1], 0);
        else gemm({"candidate_selector.hidden_projection.weight"}, {hsel_}, ndraft_, cs, xqp_, xdp_);
        stamp("gemm:candidate_selector.hidden_projection");
        const auto& pred_t = find("candidate_selector.predecessor_codebook");
        const auto& succ_t = find("candidate_selector.successor_codebook");
        const bool cb_q4 = pred_t.dtype == "q4_0";
        // Overlap tree tail-sink + df2_select_tree on cs2_ concurrently with linear df2_select on cs
        // (fn_ is dead after line 699 and disjoint from topscratch_; out_tok_[32..79] is disjoint from out_tok_[0..31]).
        const bool tree_fork = tree_mode_ && cs2_ != nullptr && ev_hs_[0] != nullptr && ev_hs_[1] != nullptr && prof_ == nullptr;
        if (tree_fork) {
            cudaEventRecord(ev_hs_[0], cs);
            cudaStreamWaitEvent(cs2_, ev_hs_[0], 0);
        }
        df2_select(hsel_, topval_, toptok_,
                   reinterpret_cast<const uint16_t*>(blob_ + pred_t.off),
                   reinterpret_cast<const uint16_t*>(blob_ + succ_t.off),
                   rank_, ndraft_, d_meta_ + 16, out_tok_, out_prob_, cs, cb_q4,
                   reinterpret_cast<float*>(topscratch_));
        if (tree_mode_) {
            cudaStream_t tcs = tree_fork ? cs2_ : cs;
            float* d_lzt = nullptr;
            if (tree_sink_) {
                d_lzt = reinterpret_cast<float*>(out_tok_ + 72);
                df2_logits_tail_sink(logits_, (int) n_dvocab_, topval_, ndraft_, d_lzt, tcs,
                                     tree_fork ? fn_ : reinterpret_cast<float*>(topscratch_));
            }
            df2_select_tree(hsel_, topval_, toptok_,
                            reinterpret_cast<const uint16_t*>(blob_ + pred_t.off),
                            reinterpret_cast<const uint16_t*>(blob_ + succ_t.off),
                            rank_, ndraft_, d_meta_ + 16,
                            out_tok_ + 32, out_tok_ + 40, out_tok_ + 48,
                            reinterpret_cast<uint32_t*>(out_tok_ + 56),
                            reinterpret_cast<float*>(out_tok_ + 64),
                            nullptr, nullptr, tcs, cb_q4, d_lzt);
            if (tree_fork) {
                cudaEventRecord(ev_hs_[1], cs2_);
                cudaStreamWaitEvent(cs, ev_hs_[1], 0);
            }
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return true;
}

bool Dflash2Drafter::record_graph(int n, const float* taps, std::string& err, Dflash2Drafter* peer) {
    struct Df2PdlScope {
        bool prev;
        explicit Df2PdlScope(bool on) : prev(kernels::pdl_scope()) { kernels::pdl_scope() = on; }
        ~Df2PdlScope() { kernels::pdl_scope() = prev; }
    };
    const Df2PdlScope pdl_guard(kernels::pdl_supported());
    kernels::copy_i32_from_mapped(d_meta_, m_meta_, 32, cs_);
    if (peer) {
        kernels::copy_i32_from_mapped(peer->d_meta_, peer->m_meta_, 32, cs_);
        kernels::df2_rope_table_inv(peer->d_meta_ + 8, kRows, rope_inv_, peer->rt_blk_, cs_);
    }
    bool ok = true;
    if (n == 0) {
        // Block only: a wide commit or a context-only round has already updated the ring.
        kernels::df2_rope_table_inv(d_meta_ + 8, kRows, rope_inv_, rt_blk_, cs_);
        fork_ = false;
        ok = record_block(cs_, err, false);
    } else {
        kernels::df2_rope_table_inv(d_meta_, 16, rope_inv_, rt_ctx_, cs_);   // the context rows' and the block rows' tables in one launch, before the branches split
        // the context update (fc, the keys and values) and the block's front run side by side: they meet before each layer's attention
        // measured: -0.3 ms a round on an RTX 3060, +0.0..0.7 on a Strix Halo (gfx1151), so the HIP builds keep one stream (STRATA_DF2_FORK=1 / 0 overrides)
#if defined(STRATA_USE_HIP)
        static const bool fork_default = false;
#else
        static const bool fork_default = true;
#endif
        static const bool fork_on = [] { const char* e = std::getenv("STRATA_DF2_FORK"); return e && e[0] ? e[0] == '1' : fork_default; }();
        fork_ = fork_on && prof_ == nullptr && cs2_ != nullptr;
        if (fork_) {
            cudaEventRecord(ev_fork_, cs_);
            cudaStreamWaitEvent(cs2_, ev_fork_, 0);
        }
        ok = record_context(taps, n, fork_ ? cs2_ : cs_, err, false, peer);
        if (fork_) cudaEventRecord(ev_join_, cs2_);
        Dflash2Drafter* pair[] = {this, peer};
        if (ok) ok = record_block(cs_, err, false, pair, peer ? 2 : 1);
        if (fork_) cudaStreamWaitEvent(cs_, ev_join_, 0);
        fork_ = false;
    }
    return ok;
}

void Dflash2Drafter::graph_oom() {
    (void) cudaGetLastError();
    if (!graph_oom_) std::fprintf(stderr, "strata dflash2: draft graph does not fit; running uncaptured widths directly\n");
    graph_oom_ = true;
}

bool Dflash2Drafter::capture(cudaGraphExec_t& slot, int n, const float* taps, std::string& err, Dflash2Drafter* peer, bool warmup) {
    if (slot) return true;
    cudaGraph_t graph = nullptr;
    cudaError_t ce = cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal);
    if (ce == cudaSuccess) {
        bool ok = false;
        try {
            ok = record_graph(n, taps, err, peer);
        } catch (const std::exception& e) {
            err = e.what();
        }
        ce = cudaStreamEndCapture(cs_, &graph);
        if (!ok) {
            if (graph) cudaGraphDestroy(graph);
            (void) cudaGetLastError();
            return false;
        }
    }
    cudaGraphExec_t exec = nullptr;
    if (ce == cudaSuccess) ce = cudaGraphInstantiate(&exec, graph, 0);
    if (graph) cudaGraphDestroy(graph);
    if (ce != cudaSuccess) {
        if (!warmup && !peer && pack_owner_ != this && ce == cudaErrorMemoryAllocation) {
            graph_oom();
            return true;
        }
        err = std::string("dflash2: capture: ") + cudaGetErrorString(ce);
        (void) cudaGetLastError();
        return false;
    }
    // Lazy graphs upload as part of the pending launch, without a host barrier.
    if (warmup) {
        if (cudaGraphUpload(exec, cs_) != cudaSuccess) {
            (void) cudaGetLastError();  // upload is optional; the first launch will upload it
        } else if (const auto status = cudaStreamSynchronize(cs_); status != cudaSuccess) {
            cudaGraphExecDestroy(exec);
            err = std::string("dflash2: graph upload: ") + cudaGetErrorString(status);
            return false;
        }
    }
    slot = exec;
    if (!peer && n > 0) graph_taps_ = taps;
    return true;
}

bool Dflash2Drafter::clone_alloc(const Dflash2Drafter& parent, std::string& err) try {
    if (device_ >= 0 || !parent.blob_ || !parent.tag_) { err = "dflash2: clone needs a fresh drafter and a loaded parent"; return false; }
    device_ = parent.device_;
    const OnDevice on_device(device_);
    N_ = parent.N_; L_ = parent.L_; NH_ = parent.NH_; NKV_ = parent.NKV_; HD_ = parent.HD_; I_ = parent.I_; window_ = parent.window_;
    group_ = parent.group_; rank_ = parent.rank_; mask_token_ = parent.mask_token_; theta_ = parent.theta_; eps_ = parent.eps_;
    taps_ = parent.taps_; vocab_ = parent.vocab_; q4_ = parent.q4_; tensors_ = parent.tensors_;
    blob_ = parent.blob_; pack_owner_ = parent.pack_owner_;
    if (make_streams(err) && alloc(err)) return true;
    // The caller drops the partially built clone. A failed admission must not leave
    // a CUDA allocation error for the next running slot's kernel check.
    (void) cudaGetLastError();
    return false;
} catch (const std::exception& e) {
    err = e.what();
    return false;
}

bool Dflash2Drafter::clone_bind(const Dflash2Drafter& parent, std::string& err) try {
    if (bound_ || !parent.bound_ || !tag_ || pack_owner_ == this || pack_owner_ != parent.pack_owner_) {
        err = "dflash2: clone needs an unbound slot and a bound parent with the same pack";
        return false;
    }
    const OnDevice on_device(device_);
    embed_ = parent.embed_; head_w_ = parent.head_w_; head_type_ = parent.head_type_; n_dvocab_ = parent.n_dvocab_;
    dvocab_ = parent.dvocab_; dhead_ = parent.dhead_; dhead_shared_ = true;
    ndraft_ = parent.ndraft_;
    if (cudaMalloc((void**) &logits_, (size_t) kDrafts * (size_t) n_dvocab_ * 4) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "dflash2: the slot drafter's draft logits do not fit";
        return false;
    }
    vram_ += (uint64_t) kDrafts * (uint64_t) n_dvocab_ * 4;
    bound_ = true;
    return true;
} catch (const std::exception& e) {
    err = e.what();
    return false;
}

bool Dflash2Drafter::copy_state_from(Dflash2Drafter& src, std::string& err) {
    if (src.device_ != device_ || src.L_ != L_ || src.N_ != N_ || src.NKV_ != NKV_ || src.taps_ != taps_ || src.ring_bf16_ != ring_bf16_) { err = "dflash2: the two drafters are not alike"; return false; }
    if (!src.context_wait(err) || !context_wait(err)) return false;
    const OnDevice on_device(device_);
    if (cudaStreamSynchronize(src.cs_) != cudaSuccess || cudaStreamSynchronize(cs_) != cudaSuccess) { err = "dflash2: sync before a state copy"; return false; }
    const size_t ring_bytes = ring_plane_bytes();
    for (int l = 0; l < L_; ++l)
        if (cudaMemcpyAsync(kring_[l], src.kring_[l], ring_bytes, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess ||
            cudaMemcpyAsync(vring_[l], src.vring_[l], ring_bytes, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) { err = "dflash2: ring copy"; return false; }
    if (cudaMemcpyAsync(tag_, src.tag_, (size_t) kRing * 8, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) { err = "dflash2: tag copy"; return false; }
    if (cudaStreamSynchronize(cs_) != cudaSuccess) { err = std::string("dflash2: state copy: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    clear_deferred();
    copy_log_state_from(src);   // history, the log (shared copy-on-write), the tag shadow, the epoch, ring_hi_ and have_ctx_
    return true;
}

struct Dflash2Drafter::RuntimeImage::State {
    const uint8_t* pack = nullptr;  // identity of the live shared allocation, not weight contents
    int device = -1;
    bool log_on = false, ring_bf16 = false;
    int32_t epoch = 0;
    int64_t have_ctx = 0, ring_hi = 0;
    int64_t deferred_lo = 0, deferred_hi = 0;
    int64_t tags[kRing], slot_pos[kRing];
    std::unique_ptr<uint8_t[]> kv;
    std::unique_ptr<float[]> deferred;
    Lineage lineage;
};

Dflash2Drafter::RuntimeImage::RuntimeImage() = default;
Dflash2Drafter::RuntimeImage::~RuntimeImage() = default;
Dflash2Drafter::RuntimeImage::RuntimeImage(RuntimeImage&&) noexcept = default;
Dflash2Drafter::RuntimeImage& Dflash2Drafter::RuntimeImage::operator=(RuntimeImage&&) noexcept = default;

uint64_t Dflash2Drafter::runtime_image_bytes() const {
    if (tag_ == nullptr) return 0;
    return sizeof(RuntimeImage::State) + 2 * L_ * ring_plane_bytes() +
           deferred_count() * taps_.size() * N_ * sizeof(float) +
           cur_.bytes() + cur_.chunks.size() * sizeof(std::shared_ptr<LogChunk>);
}

bool Dflash2Drafter::transfer_runtime_ring(RuntimeImage::State& state, cudaMemcpyKind kind, std::string& err) {
    const OnDevice on_device(device_);
    const size_t plane = ring_plane_bytes();
    auto copy = [&](void* dev, void* host, size_t bytes) {
        return kind == cudaMemcpyHostToDevice ? cudaMemcpyAsync(dev, host, bytes, kind, cs_)
                                              : cudaMemcpyAsync(host, dev, bytes, kind, cs_);
    };
    cudaError_t ce = cudaSuccess;
    for (int l = 0; l < L_ && ce == cudaSuccess; ++l) {
        ce = copy(kring_[l], state.kv.get() + (size_t) (2 * l) * plane, plane);
        if (ce == cudaSuccess)
            ce = copy(vring_[l], state.kv.get() + (size_t) (2 * l + 1) * plane, plane);
    }
    if (ce == cudaSuccess) ce = copy(tag_, state.tags, sizeof(state.tags));
    // Even on a failed submission, earlier copies may still use the image's host buffers.
    const cudaError_t sync = cudaStreamSynchronize(cs_);
    if (ce == cudaSuccess) ce = sync;
    if (ce == cudaSuccess) return true;
    err = std::string("dflash2: runtime image ring copy: ") + cudaGetErrorString(ce);
    return false;
}

void Dflash2Drafter::transfer_runtime_deferred(RuntimeImage::State& state, bool restore) {
    const size_t width = taps_.size() * (size_t) N_;
    // The image stores the held interval densely, in position order, including a run that wraps.
    for (int64_t pos = state.deferred_lo; pos < state.deferred_hi;) {
        const int64_t slot = pos % kRing2048;
        const int64_t rows = std::min(state.deferred_hi - pos, kRing2048 - slot);
        float* ring = dpend_ + (size_t) slot * width;
        float* dense = state.deferred.get() + (size_t) (pos - state.deferred_lo) * width;
        std::memcpy(restore ? ring : dense, restore ? dense : ring, (size_t) rows * width * sizeof(float));
        pos += rows;
    }
}

bool Dflash2Drafter::save_runtime(RuntimeImage& image, std::string& err) try {
    if (tag_ == nullptr || launched_) { err = "dflash2: runtime save needs an allocated drafter with no draft in flight"; return false; }
    if (!context_wait(err)) return false;
    auto state = std::make_unique<RuntimeImage::State>();
    state->pack = blob_;
    state->device = device_;
    state->log_on = log_on_;
    state->ring_bf16 = ring_bf16_;
    state->epoch = epoch_;
    state->have_ctx = have_ctx_;
    state->ring_hi = ring_hi_;
    state->deferred_lo = dpend_lo_;
    state->deferred_hi = dpend_hi_;
    state->lineage = cur_;  // token history copied, logged chunks shared copy-on-write
    std::memcpy(state->slot_pos, slot_pos_, sizeof(slot_pos_));
    state->kv.reset(new uint8_t[2 * L_ * ring_plane_bytes()]);
    if (has_deferred()) {
        state->deferred.reset(new float[deferred_count() * taps_.size() * (size_t) N_]);
        transfer_runtime_deferred(*state, false);
    }
    if (!transfer_runtime_ring(*state, cudaMemcpyDeviceToHost, err)) return false;
    image.state_ = std::move(state);
    return true;
} catch (const std::bad_alloc&) {
    err = "dflash2: runtime image does not fit in host memory";
    return false;
}

bool Dflash2Drafter::restore_runtime(RuntimeImage& image, std::string& err) try {
    if (tag_ == nullptr || launched_) { err = "dflash2: runtime restore needs an allocated drafter with no draft in flight"; return false; }
    if (!image) { err = "dflash2: no runtime image to restore"; return false; }
    auto& state = *image.state_;
    if (state.pack != blob_ || state.device != device_ || state.log_on != log_on_ || state.ring_bf16 != ring_bf16_) {
        err = "dflash2: runtime image needs a clone of the same pack with the same ring format and ring-log setting";
        return false;
    }
    if (!context_wait(err)) return false;
    if (state.deferred_hi > state.deferred_lo && !prepare_deferred_rows(err)) return false;
    if (!transfer_runtime_ring(state, cudaMemcpyHostToDevice, err)) return false;
    transfer_runtime_deferred(state, true);
    dpend_lo_ = state.deferred_lo;
    dpend_hi_ = state.deferred_hi;
    std::memcpy(slot_pos_, state.slot_pos, sizeof(slot_pos_));
    epoch_ = state.epoch;
    have_ctx_ = state.have_ctx;
    ring_hi_ = state.ring_hi;
    cur_ = std::move(state.lineage);
    image.state_.reset();
    return true;
} catch (const std::bad_alloc&) {
    err = "dflash2: runtime restore ran out of host memory";
    return false;
}

bool Dflash2Drafter::prepare_deferred_rows(std::string& err) {
    if (dpend_ != nullptr) return true;
    const OnDevice on_device(device_);
    if (cudaHostAlloc((void**) &dpend_, (size_t) kRing2048 * taps_.size() * (size_t) N_ * 4, cudaHostAllocPortable) == cudaSuccess)
        return true;
    (void) cudaGetLastError();
    dpend_ = nullptr;
    err = "dflash2: the deferred-rows buffer does not fit in pinned memory";
    return false;
}

float* Dflash2Drafter::defer_rows(int64_t pos0, int n, std::string& err) {
    if (!prepare_deferred_rows(err)) return nullptr;
    if (!has_deferred() || pos0 != dpend_hi_) { dpend_lo_ = pos0; dpend_hi_ = pos0; }
    dpend_hi_ = pos0 + n;
    if (dpend_hi_ - dpend_lo_ > kRing2048) dpend_lo_ = dpend_hi_ - kRing2048;
    n_deferred_rows += n;
    return dpend_ + (size_t) (pos0 % kRing2048) * (size_t) (taps_.size() * (size_t) N_);
}

bool Dflash2Drafter::catch_up(int64_t upto, std::string& err) {
    if (!has_deferred()) return true;
    const Clock::time_point t0 = Clock::now();
    const OnDevice on_device(device_);
    const size_t row = taps_.size() * (size_t) N_;
    int64_t from = std::max<int64_t>(dpend_lo_, upto - (window_ - 1));
    upto = std::min<int64_t>(upto, dpend_hi_);
    int64_t replayed = 0;
    while (from < upto) {
        const int m = (int) std::min<int64_t>(kRows, upto - from);
        if (!context_wait(err)) return false;
        for (int i = 0; i < m; ++i)   // (the held run wraps at 2048 positions: row by row)
            if (cudaMemcpyAsync(landing_ + (size_t) i * row, dpend_ + (size_t) ((from + i) % kRing2048) * row, row * 4, cudaMemcpyHostToDevice, cs_) != cudaSuccess) {
                err = "dflash2: the deferred rows' upload";
                return false;
            }
        if (!context(landing_, m, from, err)) return false;   // (waits for the stream, so the next chunk may reuse the landing)
        from += m;
        replayed += m;
    }
    dpend_lo_ = std::max<int64_t>(upto, dpend_lo_);
    if (dpend_lo_ >= dpend_hi_) dpend_lo_ = dpend_hi_ = 0;
    ++n_catchups;
    n_catchup_rows += replayed;
    ms_catchup += ms_since(t0);
    return true;
}

void Dflash2Drafter::set_max_drafts(int n) {
    n = std::max(1, std::min(n, (int) kDrafts));
    if (n == ndraft_) return;
    const OnDevice on_device(device_);
    cudaDeviceSynchronize();
    for (auto& e : exec_)
        if (e) { cudaGraphExecDestroy(e); e = nullptr; }
    for (auto& e : exec_tree_)
        if (e) { cudaGraphExecDestroy(e); e = nullptr; }
    graph_taps_ = nullptr;
#if !defined(STRATA_USE_HIP)
    invalidate_draft_group();
#endif
    ndraft_ = n;
}

void Dflash2Drafter::set_tree_mode(bool on, bool tail_sink) {
    if (on == tree_mode_ && tail_sink == tree_sink_) return;
    if (tail_sink != tree_sink_) {
        const OnDevice on_device(device_);
        cudaDeviceSynchronize();
        for (auto& e : exec_tree_)
            if (e) { cudaGraphExecDestroy(e); e = nullptr; }
    }
    tree_mode_ = on;
    tree_sink_ = tail_sink;
}

void Dflash2Drafter::last_tree(strata::spec::TreePlan& plan) const {
    plan = {};
    if (!tree_mode_ || h_out_ == nullptr) return;
    const int n_nodes = std::min(ndraft_ + 1, strata::spec::TreePlan::kMaxT);
    plan.T = n_nodes;
    const volatile int32_t* pi = h_out_;
    const volatile uint32_t* pu = reinterpret_cast<const volatile uint32_t*>(h_out_);
    const volatile float* pf = reinterpret_cast<const volatile float*>(h_out_);
    for (int u = 0; u < n_nodes; ++u) {
        plan.tok[u] = pi[32 + u];
        plan.parent[u] = pi[40 + u];
        plan.depth[u] = pi[48 + u];
        plan.anc_mask[u] = pu[56 + u];
        plan.reach[u] = pf[64 + u];
    }
}

bool Dflash2Drafter::prepare(const float* taps, std::string& err) {
    if (!bound_) { err = "dflash2: not bound"; return false; }
    if (prof_ != nullptr) return true;   // the profile runs without graphs
    if (graph_taps_ && graph_taps_ != taps) { err = "dflash2: the taps buffer moved after capture"; return false; }
    const OnDevice on_device(device_);
    const Clock::time_point t0 = Clock::now();
    for (int i = 0; i < 8; ++i) { h_meta_[i] = i; h_meta_[8 + i] = i; }
    for (int n = 0; n <= kRows; ++n)
        if (!capture(tree_mode_ ? exec_tree_[n] : exec_[n], n, taps, err, nullptr, true)) return false;
    ms_capture = ms_since(t0);
    return true;
}

// ---- ring log -----------------------------------------------------------------------------------------------------------------------------------------
// The ring holds the last 2064 positions of the lineage it was filled for.  Resuming a prompt below the highest position written (a repeated or rewound
// prefix, a parked conversation brought back) leaves the part of the first draft's window [n - 2047, resume) either overwritten by the later positions
// (the slots are position % 2064) or never written for this lineage.  The drafts are then poor until the window refills, and the engine said nothing for the
// first kind.  The K/V rows are a function of the quantized hidden rows (codes and block scales after hidden_norm) alone, so those rows are logged as the
// updates make them, per lineage, and a rebuild runs record_kv over them: the same kernels on the
// same bytes, so the rebuilt K/V rows are bitwise those of the original update.
bool Dflash2Drafter::Lineage::logged(int64_t pos) const {
    const size_t c = (size_t) (pos / kLogChunk);
    return pos >= 0 && c < chunks.size() && chunks[c] && chunks[c]->ok[(size_t) (pos % kLogChunk)] != 0;
}

uint64_t Dflash2Drafter::Lineage::bytes() const {
    uint64_t b = (uint64_t) hist.capacity() * 4;
    for (const auto& c : chunks)
        if (c) b += c->q.size() + c->d.size() * 4 + c->ok.size();
    return b;
}

Dflash2Drafter::LogChunk& Dflash2Drafter::Lineage::writable(size_t chunk, int width) {
    if (chunks.size() <= chunk) chunks.resize(chunk + 1);
    if (!chunks[chunk]) {
        auto c = std::make_shared<LogChunk>();
        c->q.assign((size_t) kLogChunk * width, 0);
        c->d.assign((size_t) kLogChunk * (width / 32), 0.0f);
        c->ok.assign((size_t) kLogChunk, 0);
        chunks[chunk] = std::move(c);
    } else if (chunks[chunk].use_count() > 1) {
        chunks[chunk] = std::make_shared<LogChunk>(*chunks[chunk]);   // copy on write: a stashed copy keeps the old rows
    }
    return *chunks[chunk];
}

void Dflash2Drafter::Lineage::truncate(int64_t keep, int width) {
    keep = std::max<int64_t>(0, keep);
    const size_t c0 = (size_t) (keep / kLogChunk);
    for (size_t c = c0 + 1; c < chunks.size(); ++c) chunks[c].reset();
    if (chunks.size() > c0 + 1) chunks.resize(c0 + 1);
    if (c0 < chunks.size() && chunks[c0]) {
        if (keep % kLogChunk == 0) {
            chunks[c0].reset();
        } else {
            LogChunk& ch = writable(c0, width);
            for (int i = (int) (keep % kLogChunk); i < kLogChunk; ++i) ch.ok[(size_t) i] = 0;
        }
    }
}

uint64_t Dflash2Drafter::ring_log_bytes() const { return cur_.bytes(); }
uint64_t Dflash2Drafter::ring_stash_bytes() const {
    uint64_t b = 0;
    for (const Lineage& l : stash_) b += l.bytes();
    return b;
}

// The log is OFF until this has allocated its pinned staging: a drafter that never ran alloc() (a --parallel slot's clone) keeps the old behaviour instead of
// copying into a null staging buffer. Callable again by a clone's allocation, on the drafter's device.
void Dflash2Drafter::init_ring_log() {
    const OnDevice on_device(device_);
    for (int64_t& t : slot_pos_) t = -1;
    const char* off = std::getenv("STRATA_DF2_RING_LOG");
    if (off && off[0] == '0') { log_on_ = false; return; }
    if (const char* e = std::getenv("STRATA_DF2_LOG_MIB"); e && e[0]) stash_budget_ = (uint64_t) std::max(0, std::atoi(e)) << 20;
    if (h_logq_ == nullptr && cudaHostAlloc((void**) &h_logq_, (size_t) kRows * N_, cudaHostAllocDefault) != cudaSuccess) h_logq_ = nullptr;
    if (h_logd_ == nullptr && cudaHostAlloc((void**) &h_logd_, (size_t) kRows * (N_ / 32) * 4, cudaHostAllocDefault) != cudaSuccess) h_logd_ = nullptr;
    log_on_ = h_logq_ != nullptr && h_logd_ != nullptr;
    if (!log_on_) {
        (void) cudaGetLastError();
        std::fprintf(stderr, "strata dflash2: the ring log's staging does not fit in pinned memory: the log is off\n");
    }
}

void Dflash2Drafter::reset() {
    clear_deferred();
    have_ctx_ = 0;
    cur_ = Lineage{};
    stash_.clear();
    invalidate_ring();
}

void Dflash2Drafter::copy_log_state_from(const Dflash2Drafter& src) {
    cur_.hist = src.cur_.hist;
    cur_.chunks = src.cur_.chunks;
    std::memcpy(slot_pos_, src.slot_pos_, sizeof(slot_pos_));
    epoch_ = src.epoch_;
    ring_hi_ = src.ring_hi_;
    have_ctx_ = src.have_ctx_;
}

void Dflash2Drafter::invalidate_ring() {
    ++epoch_;
    ring_hi_ = 0;
    for (int64_t& t : slot_pos_) t = -1;
}

void Dflash2Drafter::stash_push(Lineage&& l) {
    if (!log_on_ || stash_budget_ == 0 || l.hist.size() < 128 || l.chunks.empty()) return;
    stash_.push_back(std::move(l));
    ++ring_stats.stash_stores;
    uint64_t total = ring_stash_bytes();
    while (!stash_.empty() && total > stash_budget_) {
        total -= std::min(total, stash_.front().bytes());
        stash_.pop_front();
        ++ring_stats.stash_evictions;
    }
}

void Dflash2Drafter::log_stage(int64_t pos0, int n) {
    if (!log_on_) return;
    pend_pos0_ = pos0;
    pend_n_ = n;
    for (int i = 0; i < n; ++i) slot_pos_[(size_t) ((pos0 + i) % kRing)] = ((int64_t) epoch_ << 32) | (pos0 + i);
}

void Dflash2Drafter::log_flush(const Dflash2Drafter& staging, int offset) {
    if (!log_on_ || pend_pos0_ < 0) return;
    log_rows(pend_pos0_, pend_n_, staging.h_logq_ + (size_t) offset * N_, staging.h_logd_ + (size_t) offset * (N_ / 32));
    pend_pos0_ = -1;
}

void Dflash2Drafter::log_rows(int64_t pos0, int n, const int8_t* q, const float* d) {
    const size_t blocks = N_ / 32;
    for (int i = 0; i < n; ++i) {
        const int64_t pos = pos0 + i;
        LogChunk& ch = cur_.writable((size_t) (pos / kLogChunk), N_);
        const size_t r = (size_t) (pos % kLogChunk);
        std::memcpy(&ch.q[r * N_], q + (size_t) i * N_, N_);
        std::memcpy(&ch.d[r * blocks], d + (size_t) i * blocks, blocks * sizeof(float));
        ch.ok[r] = 1;
    }
}

bool Dflash2Drafter::rebuild(int64_t lo, int64_t hi, int64_t* rebuilt, int64_t* missing, std::string& err) {
    *rebuilt = 0;
    *missing = 0;
    std::vector<int32_t> pos;
    for (int64_t p = lo; p < hi; ++p) {
        if (slot_pos_[(size_t) (p % kRing)] == (((int64_t) epoch_ << 32) | p)) continue;   // the ring already holds this row
        if (cur_.logged(p)) pos.push_back((int32_t) p);
        else {
            if (++*missing <= 8 && std::getenv("STRATA_DF2_RING_STATS") != nullptr) std::fprintf(stderr, "strata dflash2 ring: position %lld was never logged (hist %zu)\n", (long long) p, cur_.hist.size());
        }
    }
    if (pos.empty()) return true;
    const OnDevice on_device(device_);
    const size_t rows = pos.size();
    const size_t blocks = N_ / 32;
    const size_t cap = (size_t) kRing;   // a window is at most 2048 rows
    if (rb_q_ == nullptr) {
        if (cudaMalloc((void**) &rb_q_, (cap + kRows) * N_) != cudaSuccess || cudaMalloc((void**) &rb_d_, (cap + kRows) * blocks * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void**) &rb_pos_, (cap + kRows) * sizeof(int32_t)) != cudaSuccess) {
            if (rb_q_) cudaFree(rb_q_);
            if (rb_d_) cudaFree(rb_d_);
            rb_q_ = nullptr; rb_d_ = nullptr; rb_pos_ = nullptr;
            (void) cudaGetLastError();
            err = "dflash2: the ring rebuild's scratch does not fit";
            return false;
        }
        cudaMemsetAsync(rb_q_, 0, (cap + kRows) * N_, cs_);
        cudaMemsetAsync(rb_d_, 0, (cap + kRows) * blocks * sizeof(float), cs_);
        rb_bytes_ = (cap + kRows) * (N_ + blocks * sizeof(float) + sizeof(int32_t));
        vram_ += rb_bytes_;
    }
    std::vector<int8_t> q(rows * N_);
    std::vector<float> d(rows * blocks);
    for (size_t i = 0; i < rows; ++i) {
        const int64_t p = pos[i];
        const LogChunk& ch = *cur_.chunks[(size_t) (p / kLogChunk)];
        const size_t r = (size_t) (p % kLogChunk);
        std::memcpy(&q[i * N_], &ch.q[r * N_], N_);
        std::memcpy(&d[i * blocks], &ch.d[r * blocks], blocks * sizeof(float));
    }
    h_meta_[18] = epoch_;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    kernels::copy_i32_from_mapped(d_meta_, m_meta_, 32, cs_);
    cudaMemcpyAsync(rb_q_, q.data(), q.size(), cudaMemcpyHostToDevice, cs_);
    cudaMemcpyAsync(rb_d_, d.data(), d.size() * sizeof(float), cudaMemcpyHostToDevice, cs_);
    cudaMemcpyAsync(rb_pos_, pos.data(), rows * sizeof(int32_t), cudaMemcpyHostToDevice, cs_);
    // (the host vectors die with this scope: wait for the copies)
    if (cudaStreamSynchronize(cs_) != cudaSuccess) { err = std::string("dflash2: ring rebuild: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    static const bool batch_on = [] {
        const char* e = std::getenv("STRATA_DF2_CTX_BATCH");
        return !(e && e[0] == '0');
    }();
    const bool was_fork = fork_;
    fork_ = false;
    bool ok = true;
    if (batch_on && rows > (size_t) kRows && prof_ == nullptr && ensure_ctx_batch(err)) {
        auto* cb = ctx_batch_;
        constexpr size_t B = (size_t) CtxBatch::kB;
        try {
            for (size_t r0 = 0; r0 < rows; r0 += B) {
                const int m = (int) std::min<size_t>(B, rows - r0);
                const uint8_t* xq_r = reinterpret_cast<const uint8_t*>(rb_q_) + r0 * N_;
                const float* xd_r = rb_d_ + r0 * blocks;
                const int32_t* pos_r = rb_pos_ + r0;
                kernels::df2_rope_table_inv(pos_r, m, rope_inv_, cb->rt, cs_);
                for (int l = 0; l < L_; ++l) {
                    const std::string p = "layers." + std::to_string(l) + ".";
                    const std::string kp = p + "self_attn.k_proj.weight", vp = p + "self_attn.v_proj.weight";
                    gemm({kp.c_str(), vp.c_str()}, {cb->kc, cb->vc}, m, cs_, xq_r, xd_r, /*prefer_tc=*/true);
                    if (ring_bf16_)
                        kernels::df2_kv_ring_bf16(cb->kc, cb->vc, f32(p + "self_attn.k_norm.weight"), pos_r, cb->rt,
                                                  static_cast<uint16_t*>(kring_[l]), static_cast<uint16_t*>(vring_[l]), kRing, m, NKV_, eps_, cs_, tag_, d_meta_ + 18);
                    else
                        kernels::df2_kv_ring(cb->kc, cb->vc, f32(p + "self_attn.k_norm.weight"), pos_r, cb->rt,
                                             static_cast<float*>(kring_[l]), static_cast<float*>(vring_[l]), kRing, m, NKV_, eps_, cs_, tag_, d_meta_ + 18);
                }
            }
        } catch (const std::exception& e) {
            err = e.what();
            ok = false;
        }
    } else {
        for (size_t r0 = 0; ok && r0 < rows; r0 += kRows) {
            const int m = (int) std::min<size_t>(kRows, rows - r0);
            try { kernels::df2_rope_table_inv(rb_pos_ + r0, m, rope_inv_, rt_ctx_, cs_); } catch (const std::exception& e) { err = e.what(); ok = false; break; }
            ok = record_kv(m, cs_, reinterpret_cast<const uint8_t*>(rb_q_) + r0 * N_, rb_d_ + r0 * blocks, rb_pos_ + r0, err);
        }
    }
    fork_ = was_fork;
    if (!ok) return false;
    if (cudaStreamSynchronize(cs_) != cudaSuccess) { err = std::string("dflash2: ring rebuild: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    for (int32_t p : pos) slot_pos_[(size_t) (p % kRing)] = ((int64_t) epoch_ << 32) | p;
    *rebuilt = (int64_t) rows;
    return true;
}

bool Dflash2Drafter::begin_request(const int32_t* ids, int64_t n, int64_t resume, bool* cold) {
    resume = std::max<int64_t>(0, std::min(resume, n));
    if (cold) *cold = false;
    ++ring_stats.requests;
    last_rebuilt = last_missing = 0;
    last_ms = 0;
    last_swapped = false;
    std::string err;
    (void) context_wait(err);
    have_ctx_ = 0;  // no context from this request has been committed yet
    const Clock::time_point t0 = Clock::now();
    auto lcp_of = [&](const std::vector<int32_t>& h) {
        int64_t l = 0;
        const int64_t lim = std::min<int64_t>((int64_t) h.size(), resume);
        while (l < lim && h[(size_t) l] == ids[l]) ++l;
        return l;
    };
    if (!log_on_) {   // the pre-log rule: a history that does not cover the resumed prefix starts the ring over
        const int64_t lcp = lcp_of(cur_.hist);
        const bool stale = ring_hi_ > lcp && lcp < resume;
        if (stale) { ++epoch_; ring_hi_ = 0; }
        if (cold) *cold = stale;
        cur_.hist.assign(ids, ids + resume);
        return true;
    }
    bool covered = lcp_of(cur_.hist) >= resume;
    bool swapped = false;
    if (!covered) {   // a parked lineage may be the one this request resumes
        for (size_t i = stash_.size(); i-- > 0;) {
            if (lcp_of(stash_[i].hist) < resume) continue;
            Lineage got = std::move(stash_[i]);
            stash_.erase(stash_.begin() + (std::ptrdiff_t) i);
            stash_push(std::move(cur_));
            cur_ = std::move(got);
            invalidate_ring();
            covered = swapped = true;
            ++ring_stats.stash_hits;
            break;
        }
    }
    if (!covered) {   // another conversation: the live lineage is parked, this one starts empty
        stash_push(std::move(cur_));
        cur_ = Lineage{};
        invalidate_ring();
        ++ring_stats.cold_starts;
    } else if ((int64_t) cur_.hist.size() >= resume + 128) {
        // the rows past `resume` are about to be rewritten (a rewound or branching request): keep the old branch as it is, sharing the log's chunks
        Lineage copy;
        copy.hist = cur_.hist;
        copy.chunks = cur_.chunks;
        stash_push(std::move(copy));
    }
    if ((int64_t) cur_.hist.size() > resume) { cur_.hist.resize((size_t) resume); cur_.truncate(resume, N_); }
    if (!covered) cur_.hist.assign(ids, ids + resume);
    // the window the first draft reads, below `resume` (the prompt's own taps cover [resume, n)): every slot that does not hold its row is rebuilt from the log
    int64_t rebuilt = 0, missing = 0;
    const int64_t lo = std::max<int64_t>(0, n - (window_ - 1)), hi = resume;
    if (hi > lo) {
        if (!rebuild(lo, hi, &rebuilt, &missing, err)) {
            std::fprintf(stderr, "strata dflash2: %s: the ring starts over for this request\n", err.c_str());
            invalidate_ring();
            missing = hi - lo;
            rebuilt = 0;
        }
    }
    static const bool verbose = std::getenv("STRATA_DF2_RING_STATS") != nullptr;
    if (verbose)
        std::fprintf(stderr, "strata dflash2 ring: request %lld resume %lld of %lld: live log %.1f MiB (%lld positions), parked %zu lineages %.1f MiB, rebuilt %lld rows (missing %lld) in %.2f ms%s\n",
                     (long long) ring_stats.requests, (long long) resume, (long long) n, (double) cur_.bytes() / 1048576.0, (long long) cur_.hist.size(), stash_.size(),
                     (double) ring_stash_bytes() / 1048576.0, (long long) rebuilt, (long long) missing, ms_since(t0), swapped ? " (swapped in)" : "");
    ring_stats.rows_rebuilt += rebuilt;
    ring_stats.rows_missing += missing;
    if (rebuilt > 0) ++ring_stats.rebuilds;
    const double ms = ms_since(t0);
    if (rebuilt > 0) ring_stats.ms_rebuild += ms;
    if (swapped) ring_stats.ms_swap += ms;
    if (cold) *cold = missing > 0;
    last_rebuilt = rebuilt;
    last_missing = missing;
    last_ms = ms;
    last_swapped = swapped;
    return true;
}

void Dflash2Drafter::note_rows(const int32_t* toks, int64_t n, int64_t pos0) {
    if (pos0 < 0) return;
    if ((int64_t) cur_.hist.size() > pos0) { cur_.hist.resize((size_t) pos0); if (log_on_) cur_.truncate(pos0, N_); }
    if ((int64_t) cur_.hist.size() < pos0) return;   // a gap: the history stops being a prefix, so it stays where it is (the next begin_request starts over)
    cur_.hist.insert(cur_.hist.end(), toks, toks + n);
}

bool Dflash2Drafter::context(const float* taps, int64_t n, int64_t pos0, std::string& err) {
    if (!context_wait(err)) return false;
    const OnDevice on_device(device_);
    const int tap_n = (int) taps_.size() * N_;
    static const bool batch_on = [] {
        const char* e = std::getenv("STRATA_DF2_CTX_BATCH");
        return !(e && e[0] == '0');
    }();
    if (batch_on && n > kRows && prof_ == nullptr && ensure_ctx_batch(err)) {
        auto* cb = ctx_batch_;
        constexpr int B = CtxBatch::kB;
        h_meta_[18] = epoch_;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        kernels::copy_i32_from_mapped(d_meta_, m_meta_, 32, cs_);

        bool slot_pend[2] = {false, false};
        int64_t slot_p0[2] = {-1, -1};
        int slot_cnt[2] = {0, 0};
        auto flush_slot = [&](int s) -> bool {
            if (!slot_pend[s]) return true;
            slot_pend[s] = false;
            if (cudaEventSynchronize(cb->ev[s]) != cudaSuccess) {
                err = std::string("dflash2: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            if (log_on_) log_rows(slot_p0[s], slot_cnt[s], cb->h_logq[s], cb->h_logd[s]);
            return true;
        };

        try {
            int b_idx = 0;
            for (int64_t r0 = 0; r0 < n; r0 += B, ++b_idx) {
                const int m = (int) std::min<int64_t>(B, n - r0);
                const bool need_kv = (r0 + m) > (n - kRing);
                if (!log_on_ && !need_kv) continue;
                const int s = b_idx & 1;
                if (log_on_ && !flush_slot(s)) return false;

                kernels::df2_iota_pos(cb->pos, (int32_t) (pos0 + r0), m, cs_);
                kernels::df2_quant_rows(taps + (size_t) r0 * (size_t) tap_n, tap_n, m, cb->xqc, cb->xdc, cs_);
                gemm({"fc.weight"}, {cb->fcy}, m, cs_, cb->xqc, cb->xdc, /*prefer_tc=*/true);
                kernels::df2_rms_quant(cb->fcy, f32("hidden_norm.weight"), nullptr, m, N_, eps_, cb->xqc, cb->xdc, cs_);
                if (log_on_) {
                    cudaMemcpyAsync(cb->h_logq[s], cb->xqc, (size_t) m * N_, cudaMemcpyDeviceToHost, cs_);
                    cudaMemcpyAsync(cb->h_logd[s], cb->xdc, (size_t) m * (N_ / 32) * sizeof(float), cudaMemcpyDeviceToHost, cs_);
                    cudaEventRecord(cb->ev[s], cs_);
                    slot_pend[s] = true;
                    slot_p0[s] = pos0 + r0;
                    slot_cnt[s] = m;
                }
                if (need_kv) {
                    kernels::df2_rope_table_inv(cb->pos, m, rope_inv_, cb->rt, cs_);
                    for (int l = 0; l < L_; ++l) {
                        const std::string p = "layers." + std::to_string(l) + ".";
                        const std::string kp = p + "self_attn.k_proj.weight", vp = p + "self_attn.v_proj.weight";
                        gemm({kp.c_str(), vp.c_str()}, {cb->kc, cb->vc}, m, cs_, cb->xqc, cb->xdc, /*prefer_tc=*/true);
                        if (ring_bf16_)
                            kernels::df2_kv_ring_bf16(cb->kc, cb->vc, f32(p + "self_attn.k_norm.weight"), cb->pos, cb->rt,
                                                      static_cast<uint16_t*>(kring_[l]), static_cast<uint16_t*>(vring_[l]), kRing, m, NKV_, eps_, cs_, tag_, d_meta_ + 18);
                        else
                            kernels::df2_kv_ring(cb->kc, cb->vc, f32(p + "self_attn.k_norm.weight"), cb->pos, cb->rt,
                                                 static_cast<float*>(kring_[l]), static_cast<float*>(vring_[l]), kRing, m, NKV_, eps_, cs_, tag_, d_meta_ + 18);
                    }
                    for (int i = 0; i < m; ++i)
                        slot_pos_[(size_t) ((pos0 + r0 + i) % kRing)] = ((int64_t) epoch_ << 32) | (pos0 + r0 + i);
                }
            }
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = std::string("dflash2: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        if (log_on_ && (!flush_slot(0) || !flush_slot(1))) return false;
        have_ctx_ = pos0 + n;
        ring_hi_ = std::max<int64_t>(ring_hi_, pos0 + n);
        return true;
    }
    for (int64_t r0 = 0; r0 < n; r0 += kRows) {
        const int m = (int) std::min<int64_t>(kRows, n - r0);
        for (int i = 0; i < m; ++i) h_meta_[i] = (int32_t) (pos0 + r0 + i);
        h_meta_[18] = epoch_;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        kernels::copy_i32_from_mapped(d_meta_, m_meta_, 32, cs_);
        log_stage(pos0 + r0, m);
        if (!record_context(taps + (size_t) r0 * (size_t) tap_n, m, cs_, err)) return false;
        if (cudaStreamSynchronize(cs_) != cudaSuccess) { err = std::string("dflash2: ") + cudaGetErrorString(cudaGetLastError()); return false; }
        log_flush();
    }
    have_ctx_ = pos0 + n;
    ring_hi_ = std::max<int64_t>(ring_hi_, pos0 + n);
    return true;
}

bool Dflash2Drafter::context_async(const float* taps, int64_t n, int64_t pos0, std::string& err) {
    if (n < 1) { err = "dflash2: context_async rows out of range"; return false; }
    if (n > kRows) return context(taps, n, pos0, err);
    if (!context_wait(err)) return false;   // h_meta_ is read by the queued copy: the previous call must be done
    const OnDevice on_device(device_);
    for (int i = 0; i < (int) n; ++i) h_meta_[i] = (int32_t) (pos0 + i);
    h_meta_[18] = epoch_;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    kernels::copy_i32_from_mapped(d_meta_, m_meta_, 32, cs_);
    log_stage(pos0, (int) n);
    if (!record_context(taps, (int) n, cs_, err)) return false;
    ctx_pending_ = true;
    have_ctx_ = pos0 + n;
    ring_hi_ = std::max<int64_t>(ring_hi_, pos0 + n);
    return true;
}

bool Dflash2Drafter::context_wait(std::string& err) {
    if (!ctx_pending_) return true;
    ctx_pending_ = false;
    const OnDevice on_device(device_);
    if (cudaStreamSynchronize(cs_) != cudaSuccess) { err = std::string("dflash2: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    log_flush();
    return true;
}

bool Dflash2Drafter::draft(const float* taps, int n_new, int64_t pos0, int32_t anchor, int32_t* drafts, float* probs, std::string& err) {
    return draft_launch(taps, n_new, pos0, anchor, err) && draft_finish(drafts, probs, err);
}

void Dflash2Drafter::stage_round(int n, int64_t pos, int32_t anchor) {
    launch_n_ = n;
    launch_pos0_ = pos;
    for (int i = 0; i < kRows; ++i) {
        h_meta_[i] = (int32_t) (pos + std::min(i, n - 1));
        h_meta_[8 + i] = (int32_t) (pos + n + i);
    }
    h_meta_[16] = anchor;
    h_meta_[17] = (int32_t) (pos + n);
    h_meta_[18] = epoch_;
    h_meta_[24] = anchor;
    for (int i = 1; i < kRows; ++i) h_meta_[24 + i] = mask_token_;
    for (int i = 0; i < kDrafts; ++i) ((volatile int32_t*) h_out_)[i] = -1;
}

bool Dflash2Drafter::draft_launch(const float* taps, int n_new, int64_t pos0, int32_t anchor, std::string& err) {
    if (n_new < 1) { err = "dflash2: draft rows out of range"; return false; }
    return launch_round(taps, n_new, pos0, anchor, err);
}

bool Dflash2Drafter::launch_round(const float* taps, int n_new, int64_t pos0, int32_t anchor, std::string& err) {
    if (!bound_ || launched_) { err = "dflash2: drafter is unbound or already running"; return false; }
    if (!context_wait(err)) return false;
    const OnDevice on_device(device_);
    const Clock::time_point t0 = Clock::now();
    const bool wide = n_new > kRows;
    if (wide) {
        // Wide commit (e.g. --lookup-max-t 12/16 accepting > kRows tokens): flush all n_new context rows into
        // the KV ring + ring log first (bitwise identical to chunked record_context), then run block-only exec_[0].
        if (!context(taps, n_new, pos0, err)) return false;
    } else if (n_new && graph_taps_ != nullptr && graph_taps_ != taps) {
        err = "dflash2: the taps buffer moved after capture";
        return false;
    }
    const int g_idx = wide ? 0 : n_new;
    cudaGraphExec_t& ex = tree_mode_ ? exec_tree_[g_idx] : exec_[g_idx];
    if (!prof_ && !ex && !graph_oom_) {
        // the staging must hold valid positions while the capture runs the (empty) kernels' parameter checks
        for (int i = 0; i < 8; ++i) { h_meta_[i] = (int32_t) (pos0 + i); h_meta_[8 + i] = (int32_t) (pos0 + n_new + i); }
        if (!capture(ex, g_idx, taps, err)) return false;
    }
    stage_round(n_new, pos0, anchor);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (g_idx) log_stage(pos0, n_new);
    if (timing_) cudaEventRecord(ev_a_, cs_);
    if (prof_) {   // the same round without its graph, an event after every stage
        cudaStreamSynchronize(cs_);
        for (cudaEvent_t e : prof_->ev) cudaEventDestroy(e);   // the stamps of context() calls are not a round
        prof_->ev.clear();
        prof_->name.clear();
    }
    if (!prof_ && ex) {
        const auto status = cudaGraphLaunch(ex, cs_);
        if (status == cudaErrorMemoryAllocation && pack_owner_ != this) {
            cudaGraphExecDestroy(ex);
            ex = nullptr;
            graph_oom();
        } else if (status != cudaSuccess) {
            err = std::string("dflash2 draft: ") + cudaGetErrorString(status);
            return false;
        }
    }
    if (prof_ || !ex) {
        kernels::copy_i32_from_mapped(d_meta_, m_meta_, 32, cs_);
        stamp("start");
        if ((g_idx && !record_context(taps, n_new, cs_, err)) || !record_block(cs_, err)) return false;
        prof_collect();
    }
    if (timing_) cudaEventRecord(ev_b_, cs_);
    (void) cudaStreamQuery(cs_);
    launch_t0_ = t0;
    launched_ = true;
    return true;
}

bool Dflash2Drafter::draft_finish(int32_t* drafts, float* probs, std::string& err) {
    if (!launched_) { err = "dflash2: draft_finish without draft_launch"; return false; }
    launched_ = false;
    const OnDevice on_device(device_);
    if (cudaStreamSynchronize(cs_) != cudaSuccess) { err = std::string("dflash2 draft: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    read_round(drafts, probs, *this, 0);
    return true;
}

void Dflash2Drafter::read_round(int32_t* drafts, float* probs, const Dflash2Drafter& staging, int offset) {
    log_flush(staging, offset);
    for (int i = 0; i < kDrafts; ++i) {
        const bool made = i < ndraft_;
        drafts[i] = made ? ((volatile int32_t*) h_out_)[i] : 0;
        if (probs) probs[i] = made ? ((volatile float*) h_out_)[16 + i] : 0.0f;
    }
    if (timing_) {
        float ms = 0;
        if (cudaEventElapsedTime(&ms, ev_a_, ev_b_) == cudaSuccess) ms_gpu += ms;
    }
    const int64_t end = launch_pos0_ + launch_n_;
    have_ctx_ = end;
    ring_hi_ = std::max(ring_hi_, end);
    ms_draft += ms_since(launch_t0_);
    ++rounds;
}

#if !defined(STRATA_USE_HIP)
bool Dflash2Drafter::context_group(const float* taps, const ContextInput* inputs, int count, std::string& err) {
    using namespace kernels;
    static_assert(kVerifyMaxT <= kDf2ContextRows && kDf2ContextRows <= CtxBatch::kB);
    if (count == 0) return true;
    if (!taps || !inputs || count < 0 || count > kVerifyMaxT || !inputs[0].drafter) {
        err = "dflash2: invalid context group";
        return false;
    }
    auto& first = *inputs[0].drafter;
    auto& owner = *first.pack_owner_;
    Df2ContextRows layout{};
    int rows = 0;
    bool log = false;
    for (int i = 0; i < count; ++i) {
        const auto& in = inputs[i];
        auto* d = in.drafter;
        if (!d || !d->tag_ || d->pack_owner_ != &owner || d->ring_bf16_ != first.ring_bf16_ ||
            d->launched_ || d->has_deferred() || in.first < 0 || in.count < 1 || in.count > kVerifyMaxT - rows ||
            in.first > kVerifyMaxT - in.count || in.pos < 0 || in.pos > INT_MAX - in.count) {
            err = "dflash2: invalid context group range or drafter";
            return false;
        }
        for (int j = 0; j < i; ++j) {
            if (inputs[j].drafter == d) { err = "dflash2: duplicate context group drafter"; return false; }
        }
        if (!d->context_wait(err)) return false;
        log |= d->log_on_;
        for (int r = 0; r < in.count; ++r, ++rows) {
            layout.src[rows] = in.first + r;
            layout.pos[rows] = (int32_t) in.pos + r;
        }
    }

    const OnDevice on_device(first.device_);
    const int width = first.n_taps() * first.N_;
    if (count == 1 && rows <= kRows)
        return first.context(taps + (size_t) inputs[0].first * width, rows, inputs[0].pos, err);

    // The pack owner outlives rotating group leaders. Its prompt scratch is idle between
    // synchronous calls, even while a different slot runs its own draft graph.
    if (!owner.group_scratch_failed_ && !owner.ensure_ctx_batch(err)) {
        owner.group_scratch_failed_ = true;
        std::fprintf(stderr, "strata dflash2: group context scratch does not fit; updating rings independently\n");
    }
    if (!owner.ctx_batch_ || (log && !owner.log_on_)) {
        // A failed scratch allocation must not strand an admitted request. Use only the
        // eight-row buffers already reserved by each clone, without deferring any taps.
        for (int i = 0; i < count; ++i) {
            const auto& in = inputs[i];
            for (int r = 0; r < in.count; r += kRows) {
                if (!in.drafter->context(taps + (size_t) (in.first + r) * width, std::min(kRows, in.count - r), in.pos + r, err))
                    return false;
            }
        }
        return true;
    }
    auto& cb = *owner.ctx_batch_;
    const auto cs = first.cs_;
    const int N = first.N_;
    try {
        df2_quant_group(taps, layout, width, rows, cb.xqc, cb.xdc, cb.pos, cs);
        first.gemm({"fc.weight"}, {cb.fcy}, rows, cs, cb.xqc, cb.xdc, true);
        df2_rms_quant(cb.fcy, first.f32("hidden_norm.weight"), nullptr, rows, N, first.eps_, cb.xqc, cb.xdc, cs);
        df2_rope_table_inv(cb.pos, rows, first.rope_inv_, cb.rt, cs);
        Df2RingRows rings{};
        for (int l = 0; l < first.L_; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".self_attn.";
            first.gemm({(p + "k_proj.weight").c_str(), (p + "v_proj.weight").c_str()}, {cb.kc, cb.vc},
                       rows, cs, cb.xqc, cb.xdc, true);
            int offset = 0;
            for (int i = 0; i < count; ++i) {
                auto& d = *inputs[i].drafter;
                std::fill_n(rings.dst + offset, inputs[i].count, Df2RingRows::Row{d.kring_[l], d.vring_[l], d.tag_, d.epoch_});
                offset += inputs[i].count;
            }
            df2_kv_ring_group(cb.kc, cb.vc, first.f32(p + "k_norm.weight"), cb.pos, cb.rt,
                              rings, first.ring_bf16_, kRing, rows, first.NKV_, first.eps_, cs);
        }
        // Only the optional compressed rewind log leaves the device, once for the entire group.
        if (log && (cudaMemcpyAsync(cb.h_logq[0], cb.xqc, (size_t) rows * N, cudaMemcpyDeviceToHost, cs) != cudaSuccess ||
                    cudaMemcpyAsync(cb.h_logd[0], cb.xdc, (size_t) rows * (N / 32) * sizeof(float), cudaMemcpyDeviceToHost, cs) != cudaSuccess))
            throw std::runtime_error("dflash2: context group log copy");
    } catch (const std::exception& e) {
        cudaStreamSynchronize(cs);
        err = e.what();
        return false;
    }
    if (const auto status = cudaStreamSynchronize(cs); status != cudaSuccess) {
        err = std::string("dflash2: context group: ") + cudaGetErrorString(status);
        return false;
    }
    int offset = 0;
    for (int i = 0; i < count; ++i) {
        const auto& in = inputs[i];
        auto& d = *in.drafter;
        if (d.log_on_) {
            d.log_rows(in.pos, in.count, cb.h_logq[0] + (size_t) offset * N, cb.h_logd[0] + (size_t) offset * (N / 32));
            for (int r = 0; r < in.count; ++r)
                d.slot_pos_[(in.pos + r) % kRing] = ((int64_t) d.epoch_ << 32) | (in.pos + r);
        }
        d.have_ctx_ = in.pos + in.count;
        d.ring_hi_ = std::max(d.ring_hi_, d.have_ctx_);
        offset += in.count;
    }
    return true;
}

bool Dflash2Drafter::draft_current(int64_t pos, int32_t anchor, int32_t* drafts, float* probs, std::string& err) {
    if (!can_draft_current(pos)) { err = "dflash2: draft position does not follow committed context"; return false; }
    return launch_round(nullptr, 0, pos, anchor, err) && draft_finish(drafts, probs, err);
}

// The grouped block kernel uses the DP4A reduction, not the optional block Tensor Core path.
static bool df2_group_dp4a() {
    static const bool enabled = [] {
        const char* e = std::getenv("STRATA_DF2_GEMM_TC");
        return !e || !e[0] || e[0] == '0';
    }();
    return enabled;
}

bool Dflash2Drafter::supports_draft_group(const DraftInput* inputs, int count) {
    if (!inputs || count < 2 || count > kernels::kVerifyMaxT || !df2_group_dp4a()) return false;
    for (int i = 0; i < count; ++i) {
        const auto* d = inputs[i].drafter;
        if (!d || !d->bound_ || !d->ring_bf16_ || d->launched_ || d->prof_ || d->tree_mode_ ||
            d->pack_owner_ != inputs[0].drafter->pack_owner_ || inputs[i].pos > INT_MAX - (kRows - 1) ||
            !d->can_draft_current(inputs[i].pos)) return false;
        for (int j = 0; j < i; ++j) if (inputs[j].drafter == d) return false;
    }
    return true;
}

void Dflash2Drafter::invalidate_draft_group() {
    auto& owner = *pack_owner_;
    auto& lanes = owner.draft_group_lanes_;
    if (this != &owner && std::find(lanes.begin(), lanes.end(), this) == lanes.end()) return;
    if (owner.draft_group_graph_) cudaGraphExecDestroy(owner.draft_group_graph_);
    owner.draft_group_graph_ = nullptr;
    owner.draft_group_graph_oom_ = false;
    lanes.clear();
}

bool Dflash2Drafter::draft_group(const DraftInput* inputs, int count, std::string& err) {
    if (!supports_draft_group(inputs, count)) { err = "dflash2: unsupported draft group"; return false; }
    Dflash2Drafter* lanes[kernels::kVerifyMaxT];
    for (int i = 0; i < count; ++i) {
        if (!inputs[i].drafts) { err = "dflash2: missing group draft output"; return false; }
        lanes[i] = inputs[i].drafter;
    }
    std::sort(lanes, lanes + count, std::less<Dflash2Drafter*>{});
    auto& first = *lanes[0];
    auto& owner = *first.pack_owner_;
    const OnDevice on_device(first.device_);
    for (int i = 0; i < count; ++i) if (!lanes[i]->context_wait(err)) return false;

    const auto cs = first.cs_;
    const auto t0 = Clock::now();
    for (int i = 0; i < count; ++i) inputs[i].drafter->stage_round(0, inputs[i].pos, inputs[i].anchor);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    auto record = [&]() {
        try {
            for (int i = 0; i < count; ++i)
                kernels::copy_i32_from_mapped(lanes[i]->d_meta_, lanes[i]->m_meta_, 32, cs);
            return first.record_block(cs, err, true, lanes, count, true);
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
    };
    auto& graph = owner.draft_group_graph_;
    auto& cached = owner.draft_group_lanes_;
    cudaError_t status = cudaSuccess;
    if (!std::equal(lanes, lanes + count, cached.begin(), cached.end())) {
        // A transient layout gets one direct packed launch. Capture only when this set recurs.
        owner.invalidate_draft_group();
        cached.assign(lanes, lanes + count);
    } else if (!graph && !owner.draft_group_graph_oom_) {
        cudaGraph_t capture = nullptr;
        status = cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal);
        if (status == cudaSuccess) {
            const bool ok = record();
            status = cudaStreamEndCapture(cs, &capture);
            if (ok && status == cudaSuccess) status = cudaGraphInstantiate(&graph, capture, 0);
            if (capture) cudaGraphDestroy(capture);
            if (!ok) return false;
        }
    }
    for (int i = 0; i < count; ++i) if (lanes[i]->timing_) cudaEventRecord(lanes[i]->ev_a_, cs);
    if (status == cudaSuccess && graph) status = cudaGraphLaunch(graph, cs);
    if (status == cudaErrorMemoryAllocation) {
        // The admitted slots have all the scratch needed to execute exactly the same grouped work.
        if (graph) cudaGraphExecDestroy(graph);
        graph = nullptr;
        (void) cudaGetLastError();
        owner.draft_group_graph_oom_ = true;
        status = cudaSuccess;
    }
    if (status == cudaSuccess && !graph && !record()) {
        cudaStreamSynchronize(cs);
        return false;
    }
    for (int i = 0; i < count; ++i) if (lanes[i]->timing_) cudaEventRecord(lanes[i]->ev_b_, cs);
    if (status == cudaSuccess) status = cudaStreamSynchronize(cs);
    if (status != cudaSuccess) { err = std::string("dflash2: draft group: ") + cudaGetErrorString(status); return false; }
    for (int i = 0; i < count; ++i) {
        auto& d = *inputs[i].drafter;
        d.launch_t0_ = t0;
        d.read_round(inputs[i].drafts, inputs[i].probs, d, 0);
    }
    return true;
}

Dflash2Drafter::Pair::~Pair() {
    const OnDevice on_device(a_.device_);
    if (pending_) cudaStreamSynchronize(a_.cs_);
    for (auto graph : graphs_) if (graph) cudaGraphExecDestroy(graph);
}

bool Dflash2Drafter::Pair::supported() const {
    return taps_ && &a_ != &b_ && a_.bound_ && b_.bound_ && a_.device_ == b_.device_ && a_.blob_ == b_.blob_ &&
           a_.ring_bf16_ && b_.ring_bf16_ && a_.log_on_ == b_.log_on_ && df2_group_dp4a() &&
           !a_.prof_ && !b_.prof_ && !a_.tree_mode_ && !b_.tree_mode_;
}

bool Dflash2Drafter::Pair::launch(Input a, Input b, std::string& err) {
    if (!supported() || a_.launched_ || b_.launched_ || a.count < 1 || b.count < 1 || a.count > kRows - b.count ||
        a.first < 0 || b.first < 0 || a.first > kernels::kVerifyMaxT - a.count || b.first > kernels::kVerifyMaxT - b.count) {
        err = "dflash2: invalid draft pair";
        return false;
    }
    if (!a_.context_wait(err) || !b_.context_wait(err)) return false;
    const OnDevice on_device(a_.device_);
    a_.launch_t0_ = b_.launch_t0_ = Clock::now();
    a_.stage_round(a.count, a.pos, a.anchor);
    b_.stage_round(b.count, b.pos, b.anchor);
    // One packed context, two independent block positions and epochs. The split and
    // verifier offsets change even when the total count (the graph shape) stays fixed.
    std::copy_n(b_.h_meta_, b.count, a_.h_meta_ + a.count);
    a_.h_meta_[19] = a.count;
    a_.h_meta_[20] = a.first;
    a_.h_meta_[21] = b.first;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const int n = a.count + b.count;
    auto& graph = graphs_[n];
    if (!graph && !a_.capture(graph, n, taps_, err, &b_)) return false;
    if (a_.timing_) cudaEventRecord(a_.ev_a_, a_.cs_);
    if (b_.timing_) cudaEventRecord(b_.ev_a_, a_.cs_);
    const auto status = cudaGraphLaunch(graph, a_.cs_);
    if (status != cudaSuccess) {
        err = std::string("dflash2 draft pair: ") + cudaGetErrorString(status);
        return false;
    }
    if (a_.timing_) cudaEventRecord(a_.ev_b_, a_.cs_);
    if (b_.timing_) cudaEventRecord(b_.ev_b_, a_.cs_);
    a_.log_stage(a.pos, a.count);
    b_.log_stage(b.pos, b.count);
    pending_ = a_.launched_ = b_.launched_ = true;
    return true;
}

bool Dflash2Drafter::Pair::finish(int32_t* drafts_a, float* probs_a, int32_t* drafts_b, float* probs_b, std::string& err) {
    if (!pending_) { err = "dflash2: pair finish without launch"; return false; }
    const OnDevice on_device(a_.device_);
    const auto status = cudaStreamSynchronize(a_.cs_);
    pending_ = a_.launched_ = b_.launched_ = false;
    if (status != cudaSuccess) {
        err = std::string("dflash2 draft pair: ") + cudaGetErrorString(status);
        return false;
    }
    a_.read_round(drafts_a, probs_a, a_, 0);
    b_.read_round(drafts_b, probs_b, a_, a_.launch_n_);
    return true;
}
#endif

bool Dflash2Drafter::debug_ring(std::vector<float>& kv, std::vector<int64_t>& tags, std::string& err) {
    const OnDevice on_device(device_);
    if (!context_wait(err)) return false;
    const size_t per = (size_t) kRing * NKV_ * HD_;
    kv.resize((size_t) L_ * 2 * per);
    tags.resize((size_t) kRing);
    if (cudaDeviceSynchronize() != cudaSuccess) { err = "dflash2: debug ring sync"; return false; }
    if (ring_bf16_) {
        std::vector<uint16_t> tmp(per);
        auto expand = [&](const void* src, float* dst) -> bool {
            if (cudaMemcpy(tmp.data(), src, per * 2, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
            for (size_t i = 0; i < per; ++i) {
                const uint32_t u = (uint32_t) tmp[i] << 16;
                std::memcpy(dst + i, &u, 4);
            }
            return true;
        };
        for (int l = 0; l < L_; ++l) {
            if (!expand(kring_[l], kv.data() + ((size_t) l * 2) * per) ||
                !expand(vring_[l], kv.data() + ((size_t) l * 2 + 1) * per)) { err = "dflash2: debug ring copy"; return false; }
        }
    } else {
        for (int l = 0; l < L_; ++l) {
            if (cudaMemcpy(kv.data() + ((size_t) l * 2) * per, kring_[l], per * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMemcpy(kv.data() + ((size_t) l * 2 + 1) * per, vring_[l], per * 4, cudaMemcpyDeviceToHost) != cudaSuccess) { err = "dflash2: debug ring copy"; return false; }
        }
    }
    if (cudaMemcpy(tags.data(), tag_, (size_t) kRing * 8, cudaMemcpyDeviceToHost) != cudaSuccess) { err = "dflash2: debug tag copy"; return false; }
    return true;
}

bool Dflash2Drafter::debug_rows(std::vector<float>& rows, std::string& err) {
    rows.resize((size_t) kRows * (size_t) N_);
    if (cudaMemcpy(rows.data(), fn_, rows.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) { err = "dflash2: debug copy"; return false; }
    return true;
}

}  // namespace strata::core
