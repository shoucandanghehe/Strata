#include "strata/core/qwen4_dmtp.hpp"

#include "strata/core/mtp.hpp"
#include "strata/core/native_head.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/weights.hpp"
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <mma.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace strata::core {
namespace {

using Bf = __nv_bfloat16;
constexpr int kHidden = 2048, kHc = 4, kHyper = kHc * kHidden, kRank = 256, kInter = 512;
constexpr int kHeads = 16, kKvHeads = 2, kDim = 256, kQWidth = kHeads * kDim, kKvWidth = kKvHeads * kDim;
constexpr int kRotary = 64, kHalfRope = kRotary / 2, kTapsWidth = 5 * kHidden;
constexpr int kWindow = 2048, kLayers = 5, kFull = 4, kRows = 8, kTail = 6;
constexpr int kQueriesPerKv = kRows * (kHeads / kKvHeads);
constexpr int kGroup = 16, kConvGroups = kHidden / kGroup, kConvWidth = 4 * kConvGroups;
constexpr int kVocab = 248320, kMask = 248280, kCtxBatch = 64, kThreads = 256, kTile = 256;
constexpr int kSlideTile = 64;
constexpr size_t kGraphBlasWorkspace = 4 << 20;  // Matches cuBLAS's standard workspace on Ampere.
constexpr int kTop = kernels::kDf2TopK;
constexpr float kEps = 1e-6f, kTheta = 10000000.0f;
static_assert(kTop == 16);

void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error("qwen4 dmtp: " + message);
}
void check(cudaError_t status, const char* at) {
    if (status != cudaSuccess) throw std::runtime_error(std::string("qwen4 dmtp: ") + at + ": " + cudaGetErrorString(status));
}
void check(cublasStatus_t status, const char* at) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string("qwen4 dmtp: ") + at + ": cuBLAS status " + std::to_string(status));
}
constexpr int blocks(int n) { return (n + kThreads - 1) / kThreads; }
constexpr int tiles(int n) { return (n + kTile - 1) / kTile; }
constexpr int sliding_tiles(int pos) { return (std::min(pos, kWindow) + kRows + kSlideTile - 1) / kSlideTile; }
constexpr int graph_keys(int pos) { return tiles(pos + kRows) * kTile; }
bool enabled(const char* name) {
    const char* value = std::getenv(name);
    return value && std::strcmp(value, "1") == 0;
}

__device__ float f32(Bf x) { return __bfloat162float(x); }
__device__ Bf bf(float x) { return __float2bfloat16_rn(x); }
__device__ float rounded(float x) { return f32(bf(x)); }
__device__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

__global__ void to_bf(const float* in, Bf* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = bf(in[i]);
}
__global__ void to_float(const Bf* in, float* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = f32(in[i]);
}

// Vector batches share gamma except in HC, where each of the four branches has its own.
__global__ void rms(const Bf* in, const Bf* gamma, Bf* out, int width, int gamma_groups, bool centered) {
    __shared__ float sum[kThreads];
    const int t = threadIdx.x, row = blockIdx.x;
    in += row * width;
    out += row * width;
    gamma += (row % gamma_groups) * width;
    float square = 0;
    for (int d = t; d < width; d += blockDim.x) {
        const float x = f32(in[d]);
        square = fmaf(x, x, square);
    }
    sum[t] = square;
    for (int stride = blockDim.x / 2; stride; stride /= 2) {
        __syncthreads();
        if (t < stride) sum[t] += sum[t + stride];
    }
    __syncthreads();
    const float inv = rsqrtf(sum[0] / width + kEps);
    for (int d = t; d < width; d += blockDim.x)
        out[d] = bf(f32(in[d]) * inv * (f32(gamma[d]) + (centered ? 1.0f : 0.0f)));
}

// For text every MRoPE axis has the same absolute position. NeoX rotates adjacent
// halves of the first 64 channels, leaving the other 192 untouched.
__global__ void rope(Bf* x, const float* inv_freq, int pos, int heads, const int32_t* pos_dev = nullptr) {
    if (pos_dev) pos = *pos_dev;
    const int head_row = blockIdx.x, i = threadIdx.x;
    x += head_row * kDim;
    float s, c;
    sincosf((pos + head_row / heads) * inv_freq[i], &s, &c);
    const float a = f32(x[i]), b = f32(x[i + kHalfRope]);
    x[i] = bf(a * c - b * s);
    x[i + kHalfRope] = bf(b * c + a * s);
}
__global__ void cache_store(const Bf* k, const Bf* v, Bf* ck, Bf* cv, int n, int pos, int slots) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * kKvWidth) return;
    const int to = ((pos + i / kKvWidth) % slots) * kKvWidth + i % kKvWidth;
    ck[to] = k[i];
    cv[to] = v[i];
}

__global__ void seed_hc(const Bf* embedding, const Bf* t1_residual, Bf* streams) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = i / kHyper, d = i % kHidden;
    const Bf x = embedding[row * kHidden + d];
    streams[i] = row == 1 ? bf(f32(x) + f32(t1_residual[d])) : x;
}
__global__ void hc_silu(Bf* down) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float x = rounded(f32(down[i]) / kHc);
    down[i] = bf(x * sigmoid(x));
}
__global__ void hc_mix(const Bf* norm, const Bf* up, Bf* mixed) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = i / kHidden, d = i % kHidden;
    float sum = 0;
    for (int branch = 0; branch < kHc; ++branch) {
        const int j = row * kHyper + branch * kHidden + d;
        sum += rounded(f32(norm[j]) * rounded(sigmoid(f32(up[j]))));
    }
    mixed[i] = bf(sum / kHc);
}
// One CTA per (token, branch). The norm allocation and pack tensor offsets
// are 16-byte aligned, and both row strides are multiples of 16 bytes.
__global__ void hc_inject_bf16(const Bf* norm, const Bf* weights, Bf* inject) {
    constexpr int vectors = kHyper * sizeof(Bf) / sizeof(uint4);
    static_assert(kHyper * sizeof(Bf) % sizeof(uint4) == 0 && vectors % kThreads == 0);
    __shared__ float warp_sums[kThreads / 32];
    const int output = blockIdx.x, t = threadIdx.x;
    const auto* x = reinterpret_cast<const uint4*>(norm + (output / kHc) * kHyper);
    const auto* w = reinterpret_cast<const uint4*>(weights + (output % kHc) * kHyper);
    float lo = 0, hi = 0;
    #pragma unroll
    for (int i = 0; i < vectors / kThreads; ++i) {
        const uint4 xv = x[i * kThreads + t], wv = w[i * kThreads + t];
        const uint32_t xp[] = {xv.x, xv.y, xv.z, xv.w}, wp[] = {wv.x, wv.y, wv.z, wv.w};
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            lo = fmaf(__uint_as_float(xp[p] << 16), __uint_as_float(wp[p] << 16), lo);
            hi = fmaf(__uint_as_float(xp[p] & 0xffff0000u), __uint_as_float(wp[p] & 0xffff0000u), hi);
        }
    }
    float sum = lo + hi;
    for (int step = 16; step; step /= 2) sum += __shfl_down_sync(0xffffffff, sum, step);
    if (t % 32 == 0) warp_sums[t / 32] = sum;
    __syncthreads();
    if (t < 32) {
        sum = t < kThreads / 32 ? warp_sums[t] : 0.0f;
        for (int step = kThreads / 64; step; step /= 2) sum += __shfl_down_sync(0xffffffff, sum, step);
        if (t == 0) inject[output] = bf(sum);
    }
}

__global__ void hc_combine(Bf* streams, const Bf* output, const Bf* inject) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = i / kHyper, branch = (i / kHidden) % kHc;
    const float scale = 2 * rounded(sigmoid(rounded(f32(inject[row * kHc + branch]) / kHc)));
    streams[i] = bf(f32(streams[i]) + rounded(f32(output[row * kHidden + i % kHidden]) * scale));
}

// Dynamic coefficients belong to the output row (not the source row). The checkpoint
// has already folded the identity into base[0]; do not add another residual here.
__global__ void grouped_conv(const Bf* x, const Bf* delta, const Bf* base, Bf* out, int side, float clip) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = i / kHidden, d = i % kHidden;
    const int coeff = row * kConvWidth + side * 2 * kConvGroups + d / kGroup;
    base += side * 2 * kHidden;
    float y = (f32(base[d]) + f32(delta[coeff])) * f32(x[i]);
    if (row != 0)
        y = fmaf(f32(base[kHidden + d]) + f32(delta[coeff + kConvGroups]), f32(x[i - kHidden]), y);
    if (clip != 0) y = fminf(clip, fmaxf(-clip, y));
    out[i] = bf(y);
}
__global__ void attention_gate(Bf* value, const Bf* gate) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    value[i] = bf(f32(value[i]) * rounded(sigmoid(f32(gate[i]))));
}
__global__ void swiglu(Bf* gate, const Bf* up) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float g = f32(gate[i]);
    gate[i] = bf(g * sigmoid(g) * f32(up[i]));
}

__device__ const Bf* kv_at(const Bf* cache, const Bf* block, int committed, int slots, int head, int key) {
    const Bf* row = key < committed ? cache + (key % slots) * kKvWidth : block + (key - committed) * kKvWidth;
    return row + head * kDim;
}

// Each (query, head, key tile) produces an unnormalized V sum and its softmax
// statistics. The merge below uses the same normalization for committed and draft K/V.
__global__ void attention_tiles(const Bf* q, const Bf* ck, const Bf* cv, const Bf* bk, const Bf* bv,
                                int committed, int slots, bool sliding, float* partial, const int32_t* pos_dev = nullptr) {
    if (pos_dev) committed = *pos_dev;
    __shared__ float score[kTile];
    __shared__ float stat[kThreads];
    __shared__ float query[kDim];
    const int t = threadIdx.x, qh = blockIdx.y, qrow = qh / kHeads, kvh = (qh % kHeads) / (kHeads / kKvHeads);
    const int tile = blockIdx.x, lane = t % 32, warp = t / 32;
    // The lower bound moves with the query; the whole eight-row block is bidirectional.
    const int lo = sliding ? max(0, committed + qrow - kWindow) : 0;
    const int first = lo + tile * kTile, len = max(0, min(kTile, committed + kRows - first));
    float* result = partial + (qh * gridDim.x + tile) * (kDim + 2);
    if (len == 0) {
        if (t == 0) { result[kDim] = -CUDART_INF_F; result[kDim + 1] = 0; }
        result[t] = 0;
        return;
    }
    query[t] = f32(q[qh * kDim + t]);
    __syncthreads();
    for (int i = warp; i < len; i += kThreads / 32) {
        const Bf* k = kv_at(ck, bk, committed, slots, kvh, first + i);
        float dot = 0;
        for (int d = lane; d < kDim; d += 32) dot = fmaf(query[d], f32(k[d]), dot);
        for (int step = 16; step; step /= 2) dot += __shfl_down_sync(0xffffffff, dot, step);
        if (lane == 0) score[i] = dot * (1.0f / 16.0f);
    }
    __syncthreads();
    const float s = t < len ? score[t] : -CUDART_INF_F;
    stat[t] = s;
    for (int stride = kThreads / 2; stride; stride /= 2) {
        __syncthreads();
        if (t < stride) stat[t] = fmaxf(stat[t], stat[t + stride]);
    }
    __syncthreads();
    const float m = stat[0];
    const float w = expf(s - m);
    __syncthreads();
    stat[t] = score[t] = w;
    for (int stride = kThreads / 2; stride; stride /= 2) {
        __syncthreads();
        if (t < stride) stat[t] += stat[t + stride];
    }
    __syncthreads();
    if (t == 0) { result[kDim] = m; result[kDim + 1] = stat[0]; }
    float value = 0;
    for (int i = 0; i < len; ++i)
        value = fmaf(score[i], f32(kv_at(cv, bv, committed, slots, kvh, first + i)[t]), value);
    result[t] = value;
}
__global__ void attention_merge(const float* partial, Bf* out, int count) {
    extern __shared__ float scale[];
    __shared__ float stat[kThreads];
    const int t = threadIdx.x, qh = blockIdx.x;
    const float* parts = partial + qh * count * (kDim + 2);
    float m = -CUDART_INF_F;
    for (int i = t; i < count; i += kThreads) m = fmaxf(m, parts[i * (kDim + 2) + kDim]);
    stat[t] = m;
    for (int stride = kThreads / 2; stride; stride /= 2) {
        __syncthreads();
        if (t < stride) stat[t] = fmaxf(stat[t], stat[t + stride]);
    }
    __syncthreads();
    m = stat[0];
    float z = 0;
    for (int i = t; i < count; i += kThreads) {
        const float* part = parts + i * (kDim + 2);
        scale[i] = expf(part[kDim] - m);
        z += scale[i] * part[kDim + 1];
    }
    __syncthreads();
    stat[t] = z;
    for (int stride = kThreads / 2; stride; stride /= 2) {
        __syncthreads();
        if (t < stride) stat[t] += stat[t + stride];
    }
    __syncthreads();
    float v = 0;
    for (int i = 0; i < count; ++i) v = fmaf(scale[i], parts[i * (kDim + 2) + t], v);
    out[qh * kDim + t] = bf(v / stat[0]);
}

template <bool Sliding>
__device__ const Bf* tensor_kv_at(const Bf* cache, const Bf* block, int committed, int kv, int key) {
    const Bf* row = key < committed ? cache + size_t(Sliding ? key % kWindow : key) * kKvWidth :
                                     block + (key - committed) * kKvWidth;
    return row + kv * kDim;
}

// One split per (KV head, key tile); all 64 queries share its K/V loads.
// WMMA computes KQ and V^T P with 8 queries (one draft row) per warp.
template <bool Sliding>
__global__ __launch_bounds__(kThreads, 2)
void tensor_attention_tiles(const Bf* q, const Bf* ck, const Bf* cv, const Bf* bk, const Bf* bv,
                            int committed, const int32_t* pos_dev, float* partial) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    namespace wmma = nvcuda::wmma;
    constexpr int m = 32, n = kHeads / kKvHeads, step = 16, staged = 2 * step, vec = 8;
    constexpr int keys = Sliding ? kSlideTile : kTile, p_stride = keys + 8;
    static_assert(n == 8 && kRows * 32 == kThreads && kDim % staged == 0 && keys % m == 0);
    using ARow = wmma::fragment<wmma::matrix_a, m, n, step, Bf, wmma::row_major>;
    using ACol = wmma::fragment<wmma::matrix_a, m, n, step, Bf, wmma::col_major>;
    using BCol = wmma::fragment<wmma::matrix_b, m, n, step, Bf, wmma::col_major>;
    using Acc = wmma::fragment<wmma::accumulator, m, n, step, float>;
    __shared__ union alignas(32) {
        struct {
            Bf k[keys][staged + 8];
            Bf q[kQueriesPerKv][staged + 8];
        } qk;
        struct {
            Bf p[kQueriesPerKv][p_stride];
            union {
                float tile[kRows][m * n];  // One WMMA result per warp during softmax/output.
                Bf v[step][kDim];
            };
        } pv;
    } shared;

    if (pos_dev) committed = *pos_dev;
    const int kv = blockIdx.y, first = (Sliding ? max(0, committed - kWindow) : 0) + blockIdx.x * keys;
    const int valid = min(keys, committed + kRows - first);
    const int t = threadIdx.x, warp = t / 32, lane = t % 32, head = lane % n;
    const int qh_base = warp * kHeads + kv * n;
    if constexpr (Sliding) {
        // The fixed graph grid can extend past a short context. Overwrite every
        // partial with the merge identity, including on replay after a longer context.
        if (valid <= 0) {
            for (int i = lane; i < n * (kDim + 2); i += 32) {
                const int qh = qh_base + i / (kDim + 2), col = i % (kDim + 2);
                partial[(qh * gridDim.x + blockIdx.x) * (kDim + 2) + col] = col == kDim ? -CUDART_INF_F : 0.0f;
            }
            return;
        }
    }
    // Only the first tile can lose keys to a row's lower bound (at most seven).
    // If it does, it still has a full tile, so every row in a nonempty tile has a finite max.
    const int skip = Sliding ? max(0, committed + warp - kWindow - first) : 0;
    float* result = partial + ((qh_base + head) * gridDim.x + blockIdx.x) * (kDim + 2);
    float* tile = shared.pv.tile[warp];

    {
        Acc scores[keys / m];
        #pragma unroll
        for (auto& score : scores) wmma::fill_fragment(score, 0.0f);
        for (int d = 0; d < kDim; d += staged) {
            const int col = (t % (staged / vec)) * vec;
            for (int key = t / (staged / vec); key < keys; key += kThreads / (staged / vec)) {
                const int absolute = first + key;
                const uint4 data = key >= valid ? make_uint4(0, 0, 0, 0) :
                    *reinterpret_cast<const uint4*>(tensor_kv_at<Sliding>(ck, bk, committed, kv, absolute) + d + col);
                *reinterpret_cast<uint4*>(&shared.qk.k[key][col]) = data;
            }
            const int query = t / (staged / vec);  // 256 threads load 64 queries x 32 channels.
            const int qh = (query / n) * kHeads + kv * n + query % n;
            *reinterpret_cast<uint4*>(&shared.qk.q[query][col]) =
                *reinterpret_cast<const uint4*>(q + qh * kDim + d + col);
            __syncthreads();
            #pragma unroll
            for (int j = 0; j < staged; j += step) {
                BCol q_frag;
                wmma::load_matrix_sync(q_frag, &shared.qk.q[warp * n][j], staged + 8);
                #pragma unroll
                for (int s = 0; s < keys / m; ++s) {
                    ARow k_frag;
                    wmma::load_matrix_sync(k_frag, &shared.qk.k[s * m][j], staged + 8);
                    wmma::mma_sync(scores[s], k_frag, q_frag, scores[s]);
                }
            }
            __syncthreads();
        }

        // Keep FP32 logits in registers across the per-query max. Each group of
        // four lanes spans all keys for one query, without any inter-warp reduction.
        float logits[keys / m][m / (32 / n)];
        float max_score = -CUDART_INF_F;
        #pragma unroll
        for (int s = 0; s < keys / m; ++s) {
            wmma::store_matrix_sync(tile, scores[s], n, wmma::mem_row_major);
            __syncwarp();
            #pragma unroll
            for (int i = 0; i < m / (32 / n); ++i) {
                const int key = i * (32 / n) + lane / n;
                const int column = s * m + key;
                const float logit = column >= skip && column < valid ? tile[key * n + head] * (1.0f / 16.0f) : -CUDART_INF_F;
                logits[s][i] = logit;
                max_score = fmaxf(max_score, logit);
            }
            __syncwarp();
        }
        max_score = fmaxf(max_score, __shfl_xor_sync(0xffffffff, max_score, n));
        max_score = fmaxf(max_score, __shfl_xor_sync(0xffffffff, max_score, 2 * n));

        float denom = 0.0f;
        #pragma unroll
        for (int s = 0; s < keys / m; ++s) {
            #pragma unroll
            for (int i = 0; i < m / (32 / n); ++i) {
                const float weight = __expf(logits[s][i] - max_score);
                denom += weight;
                // Round only the Tensor Core operand, not the softmax denominator.
                shared.pv.p[warp * n + head][s * m + i * (32 / n) + lane / n] = bf(weight);
            }
        }
        denom += __shfl_xor_sync(0xffffffff, denom, n);
        denom += __shfl_xor_sync(0xffffffff, denom, 2 * n);
        if (lane < n) {
            result[kDim] = max_score;
            result[kDim + 1] = denom;
        }
    }
    __syncthreads();

    Acc value[kDim / m];
    #pragma unroll
    for (auto& fragment : value) wmma::fill_fragment(fragment, 0.0f);
    for (int s = 0; s < valid; s += step) {
        for (int i = t; i < step * (kDim / vec); i += kThreads) {
            const int key = s + i / (kDim / vec), col = (i % (kDim / vec)) * vec;
            const int absolute = first + key;
            const uint4 data = key >= valid ? make_uint4(0, 0, 0, 0) :
                *reinterpret_cast<const uint4*>(tensor_kv_at<Sliding>(cv, bv, committed, kv, absolute) + col);
            *reinterpret_cast<uint4*>(&shared.pv.v[i / (kDim / vec)][col]) = data;
        }
        __syncthreads();
        BCol p_frag;
        wmma::load_matrix_sync(p_frag, &shared.pv.p[warp * n][s], p_stride);
        #pragma unroll
        for (int d = 0; d < kDim / m; ++d) {
            ACol v_frag;
            wmma::load_matrix_sync(v_frag, &shared.pv.v[0][d * m], kDim);
            wmma::mma_sync(value[d], v_frag, p_frag, value[d]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int d = 0; d < kDim / m; ++d) {
        wmma::store_matrix_sync(tile, value[d], m, wmma::mem_col_major);
        __syncwarp();
        #pragma unroll
        for (int h = 0; h < n; ++h) {
            float* out = partial + ((qh_base + h) * gridDim.x + blockIdx.x) * (kDim + 2);
            out[d * m + lane] = tile[h * m + lane];
        }
        __syncwarp();
    }
#else
    asm volatile("trap;");
#endif
}

// The packed column order within each KV head is (row, query head within group).
__device__ int query_major_index(int packed) {
    constexpr int heads_per_kv = kHeads / kKvHeads;
    const int column = packed / kDim;
    const int kv = column / kQueriesPerKv;
    const int row = (column % kQueriesPerKv) / heads_per_kv;
    const int head = kv * heads_per_kv + column % heads_per_kv;
    return (row * kHeads + head) * kDim + packed % kDim;
}
__global__ void pack_queries(const Bf* q, Bf* packed) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    packed[i] = q[query_major_index(i)];
}
__global__ void unpack_attention(const float* packed, Bf* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    out[query_major_index(i)] = bf(packed[i]);
}
__global__ void store_full_gemm_kv(const Bf* k, const Bf* v, Bf* ck, float* cv, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * kKvWidth) return;
    ck[i] = k[i];
    cv[i] = f32(v[i]);
}
// Only real scores take part in the FP32 reduction. Padded V columns get zero weights.
__global__ void full_softmax(float* scores, int keys, const int32_t* pos_dev) {
    __shared__ float stat[kThreads];
    const int t = threadIdx.x;
    scores += size_t(blockIdx.x) * keys;
    const int valid = pos_dev ? *pos_dev + kRows : keys;
    float m = -CUDART_INF_F;
    for (int i = t; i < valid; i += kThreads) m = fmaxf(m, scores[i]);
    stat[t] = m;
    for (int stride = kThreads / 2; stride; stride /= 2) {
        __syncthreads();
        if (t < stride) stat[t] = fmaxf(stat[t], stat[t + stride]);
    }
    __syncthreads();
    m = stat[0];
    __syncthreads();
    float z = 0;
    for (int i = t; i < valid; i += kThreads) {
        const float w = expf(scores[i] - m);
        scores[i] = w;
        z += w;
    }
    stat[t] = z;
    for (int stride = kThreads / 2; stride; stride /= 2) {
        __syncthreads();
        if (t < stride) stat[t] += stat[t + stride];
    }
    __syncthreads();
    const float inv = 1.0f / stat[0];
    for (int i = t; i < valid; i += kThreads) scores[i] *= inv;
    for (int i = valid + t; i < keys; i += kThreads) scores[i] = 0;
}

// The append lives in the full KV arena but never overwrites committed rows.
// Clear the bucket tail on each replay: it may contain a previous request's KV.
__global__ void store_graph_kv(const Bf* k, const Bf* v, Bf* ck, float* cv, const int32_t* pos_dev, int keys) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int pos = *pos_dev;
    if (i >= (keys - pos) * kKvWidth) return;
    const int dst = pos * kKvWidth + i;
    const bool valid = i < kRows * kKvWidth;
    ck[dst] = valid ? k[i] : bf(0);
    cv[dst] = valid ? f32(v[i]) : 0;
}

// Same greedy walk as DF2, but preserve BF16 rounding on predecessor * hidden
// and the edge dot product, before addition to the native head's FP32 unary.
__global__ void select_tail(const Bf* h, const Bf* pred, const Bf* succ, const int32_t* candidates,
                            const float* unary, const int32_t* t1, int32_t* result, float* prob) {
    __shared__ float scores[kTop];
    __shared__ int prev;
    const int lane = threadIdx.x % 32, i = threadIdx.x / 32;
    if (threadIdx.x == 0) prev = *t1;
    __syncthreads();
    for (int row = 0; row < kTail; ++row) {
        const int32_t id = candidates[row * kTop + i];
        const Bf* a = pred + prev * kRank;
        const Bf* b = succ + id * kRank;
        float dot = 0;
        for (int d = lane; d < kRank; d += 32)
            dot = fmaf(rounded(f32(a[d]) * f32(h[row * kRank + d])), f32(b[d]), dot);
        for (int step = 16; step; step /= 2) dot += __shfl_down_sync(0xffffffff, dot, step);
        if (lane == 0) scores[i] = unary[row * kTop + i] + rounded(dot);
        __syncthreads();
        if (threadIdx.x == 0) {
            int best = 0;
            for (int j = 1; j < kTop; ++j) if (scores[j] > scores[best]) best = j;
            prev = candidates[row * kTop + best];
            result[row] = prev;
            float z = 0;
            for (int j = 0; j < kTop; ++j) z += expf(scores[j] - scores[best]);
            prob[row] = 1.0f / z;
        }
        __syncthreads();
    }
}

struct Projection { const void* weights; bool q4; };
struct ProjectionOutput { const Projection& projection; Bf* output; int width; };
struct HcWeights { const Bf* norm; Projection down, up, inject; };
struct ConvWeights { const Bf* base; Projection projection; };
struct Layer {
    HcWeights attn_hc, mlp_hc;
    ConvWeights attn_conv, mlp_conv;
    Projection q, k, v, o;
    const Bf *qnorm, *knorm;
    Projection output_gate, gate, up, down;
};

}  // namespace

struct Qwen4DmtpDraft::Impl {
    explicit Impl(int d) : device(d) {}
    ~Impl() {
        const OnDevice guard(device);
        if (stream) cudaStreamSynchronize(stream);
        report_graph_launches();
        clear_graphs();
        if (graph_inputs) cudaFreeHost(graph_inputs);
        if (blas) cublasDestroy(blas);
        for (void* p : allocations) cudaFree(p);
        cudaFree(full_kv);
        cudaFree(full_gemm_scratch);
        cudaFree(partial);
        if (stream) cudaStreamDestroy(stream);
    }

    int device;
    cudaStream_t stream = nullptr;
    cublasHandle_t blas = nullptr;
    std::vector<void*> allocations;
    MtpDrafter::DraftHeadView draft_head;
    const NativeEmbed* embed = nullptr;
    const WeightRef* embed_weight = nullptr;
    Projection fc, t1_down, t1_up, sel_proj;
    const Bf *hidden_norm, *t1_norm;
    const uint8_t *sel_pred, *sel_succ;
    int q4_projections = 0;
    bool q4_codebooks = false;
    HcWeights mixer;
    std::array<Layer, kLayers> layers;
    std::array<Bf*, kFull> slide_k, slide_v;
    Bf* full_kv = nullptr;
    bool full_gemm = false, full_flash = false, sliding_flash = false;
    bool fast_inject = false;
    bool fused_kernels = false, graph_enabled = false;
    int draft_window = 0;  // Zero keeps all committed rows in the fifth draft layer.
    Bf* packed_q = nullptr;
    float* packed_a = nullptr;
    float* full_gemm_scratch = nullptr;  // FP32 V followed by scores; each sized for full_slots incl. padding.
    float* partial = nullptr;
    int full_slots = 0, partial_tiles = 0, capacity = 0, committed = 0;

    Bf *taps, *ctx, *ctx_k, *ctx_v, *embedding, *streams, *norm, *low, *up, *inject;
    Bf *mixed, *conv, *dyn, *q, *k, *v, *a, *gate, *ff_gate, *ff_up, *out, *finished;
    float *inv_freq, *activation, *logits, *unary, *confidence;
    float *projection_f32, *projection_d;
    int8_t* projection_q;
    uint8_t* head_q;
    uint8_t* head_q_il = nullptr;
    bool head_use_il = false;
    uint32_t* top_scratch;
    int32_t *ids, *candidates, *selected;

    // All execs borrow the same arena and scratch and only run on this stream.
    std::vector<cudaGraphExec_t> graphs;
    int first_graph_keys = 0, graph_launches = 0;
    int graph_prompt_cells = -1;
    int32_t* graph_inputs = nullptr;  // Pinned input staging: eight embedding IDs followed by the position.
    float* graph_mtp = nullptr;
    uint8_t* graph_workspace = nullptr;

    void clear_graphs() {
        for (auto graph : graphs) cudaGraphExecDestroy(graph);
        graphs.clear();
        first_graph_keys = 0;
    }

    void report_graph_launches() {
        if (graph_prompt_cells >= 0)
            std::fprintf(stderr, "strata dmtp: draft graph launches for request: %d\n", graph_launches);
        graph_launches = 0;
        graph_prompt_cells = -1;
    }

    template <class T> T* alloc(size_t n) {
        T* p = nullptr;
        check(cudaMalloc(&p, n * sizeof(T)), "allocating draft buffer");
        // Reserve before the first allocation, so ownership is recorded without throwing.
        allocations.push_back(p);
        return p;
    }

    void read_pack(const std::string& path) {
        std::ifstream file(path, std::ios::binary);
        std::array<uint32_t, 3> hdr{};
        require(bool(file.read(reinterpret_cast<char*>(hdr.data()), 12)) &&
                std::memcmp(hdr.data(), "DF2P", 4) == 0 && hdr[1] == 1 && hdr[2] <= (1u << 20),
                "expected a DF2P v1 pack: " + path);
        std::string index(hdr[2], '\0');
        require(bool(file.read(index.data(), index.size())), "truncated pack index");
        const auto base = file.tellg();
        file.seekg(0, std::ios::end);
        const auto payload = file.tellg() - base;
        require(payload > 0, "empty pack payload");
        file.seekg(base);

        struct Tensor { int rows, cols; uint64_t off, bytes; bool q4; };
        std::map<std::string, Tensor> tensors;
        std::map<std::string, std::string> cfg;
        std::vector<std::pair<uint64_t, uint64_t>> spans;
        std::istringstream lines(index);
        bool ended = false;
        for (std::string line; std::getline(lines, line);) {
            std::istringstream record(line);
            std::string kind, name, value, extra;
            if (!(record >> kind)) continue;
            require(!ended, "records after end of pack index");
            if (kind == "end") { ended = true; continue; }
            require(bool(record >> name >> value), "invalid pack index record");
            if (kind == "cfg") {
                require(!(record >> extra) && cfg.emplace(name, value).second, "invalid or duplicate cfg " + name);
                continue;
            }
            Tensor t{};
            require(kind == "t" && (value == "bf16" || value == "q4_0"), "unsupported tensor type for " + name + ": " + value);
            t.q4 = value == "q4_0";
            require(bool(record >> t.rows >> t.cols >> t.off >> t.bytes) && !(record >> extra) &&
                    t.rows > 0 && t.cols > 0 && t.off % 16 == 0 && t.bytes <= uint64_t(payload) &&
                    t.off <= uint64_t(payload) - t.bytes, "invalid tensor record: " + name);
            const uint64_t elements = uint64_t(t.rows) * t.cols;
            require(t.q4 ? t.cols % 32 == 0 && t.bytes == elements / 32 * 18 : t.bytes == elements * sizeof(Bf),
                    "invalid " + value + " tensor size or row width: " + name);
            require(tensors.emplace(name, t).second, "duplicate tensor " + name);
            spans.emplace_back(t.off, t.off + t.bytes);
        }
        require(ended && cfg["arch"] == "qwen4_dmtp" && tensors.size() == 121, "expected the public Qwen4 dMTP checkpoint");
        // This path implements only the released recipe, not arbitrary draft architectures.
        for (auto [name, value] : {std::pair{"hidden", "2048"}, {"layers", "5"}, {"heads", "16"}, {"kv_heads", "2"},
                                  {"head_dim", "256"}, {"inter", "512"}, {"window", "2048"}, {"rotary_dim", "64"},
                                  {"conv_kernel", "2"}, {"conv_group", "16"}, {"block", "8"}, {"rank", "256"},
                                  {"top_k", "16"}, {"mask_token", "248280"}, {"vocab", "248320"}, {"taps", "0,10,20,30,39"}})
            require(cfg[name] == value, std::string("incompatible cfg ") + name);
        require(std::stof(cfg["rope_theta"]) == kTheta && std::stof(cfg["eps"]) == kEps, "incompatible RoPE theta or RMS epsilon");
        std::sort(spans.begin(), spans.end());
        for (size_t i = 1; i < spans.size(); ++i)
            require(spans[i - 1].second <= spans[i].first, "overlapping pack tensors");
        auto* blob = alloc<uint8_t>(spans.back().second);
        auto get = [&](const std::string& name, int rows, int cols) -> const Tensor& {
            const auto it = tensors.find(name);
            require(it != tensors.end() && it->second.rows == rows && it->second.cols == cols,
                    "missing or mismatched tensor: " + name);
            return it->second;
        };
        auto bf16 = [&](const std::string& name, int rows, int cols = 1) -> const Bf* {
            const auto& t = get(name, rows, cols);
            require(!t.q4, "expected BF16 tensor: " + name);
            return reinterpret_cast<const Bf*>(blob + t.off);
        };
        std::vector<const Tensor*> quantized;
        auto projection = [&](const std::string& name, int rows, int cols) {
            const auto& t = get(name, rows, cols);
            if (t.q4) {
                require(rows % 16 == 0 && cols % 512 == 0, "unsupported Q4_0 projection shape: " + name);
                quantized.push_back(&t);
            }
            return Projection{blob + t.off, t.q4};
        };
        auto hc = [&](const std::string& p, bool combine) {
            return HcWeights{bf16(p + "hc_norm.weight", kHyper),
                             projection(p + "input_mix_weight_down.weight", kRank, kHyper),
                             projection(p + "input_mix_weight_up.weight", kHyper, kRank),
                             combine ? projection(p + "block_inject_weight.weight", kHc, kHyper) : Projection{}};
        };
        auto cv = [&](const std::string& p) {
            return ConvWeights{bf16(p + "base_kernel", 4, kHidden), projection(p + "kernel_projection.weight", kConvWidth, kHidden)};
        };
        fc = projection("fc.weight", kHidden, kTapsWidth);
        hidden_norm = bf16("hidden_norm.weight", kHidden);
        t1_norm = bf16("mtp_prefix_conditioner.norm.weight", kHidden);
        t1_down = {bf16("mtp_prefix_conditioner.down_proj.weight", kRank, kHidden), false};
        t1_up = {bf16("mtp_prefix_conditioner.proj.weight", kHidden, kRank), false};
        mixer = hc("hc_mixer.", false);
        sel_proj = projection("candidate_selector.hidden_projection.weight", kRank, kHidden);
        const auto& pred = get("candidate_selector.predecessor_codebook", kVocab, kRank);
        const auto& succ = get("candidate_selector.successor_codebook", kVocab, kRank);
        require(pred.q4 == succ.q4, "predecessor and successor codebooks must use the same dtype");
        q4_codebooks = pred.q4;
        sel_pred = blob + pred.off;
        sel_succ = blob + succ.off;
        for (int i = 0; i < kLayers; ++i) {
            const auto p = "layers." + std::to_string(i) + ".";
            const auto a = p + "self_attn.";
            layers[i] = {hc(p + "attn_hc.", true), hc(p + "mlp_hc.", true), cv(p + "attention_conv."), cv(p + "mlp_conv."),
                         projection(a + "q_proj.weight", kQWidth, kHidden), projection(a + "k_proj.weight", kKvWidth, kHidden),
                         projection(a + "v_proj.weight", kKvWidth, kHidden), projection(a + "o_proj.weight", kHidden, kQWidth),
                         bf16(a + "q_norm.weight", kDim), bf16(a + "k_norm.weight", kDim),
                         projection(a + "output_gate_proj.weight", kQWidth, kHidden),
                         projection(p + "mlp.gate_proj.weight", kInter, kHidden),
                         projection(p + "mlp.up_proj.weight", kInter, kHidden),
                         projection(p + "mlp.down_proj.weight", kHidden, kInter)};
        }
        // Stage one bounded chunk at a time, not a second full copy of the checkpoint on the host.
        std::vector<char> staging(8 << 20);
        const size_t bytes = spans.back().second;
        for (size_t off = 0; off < bytes;) {
            const size_t n = std::min(staging.size(), bytes - off);
            require(bool(file.read(staging.data(), n)), "truncated pack payload");
            check(cudaMemcpy(blob + off, staging.data(), n, cudaMemcpyHostToDevice), "uploading draft weights");
            off += n;
        }
        q4_projections = int(quantized.size());
        if (q4_projections) {
            size_t scratch_bytes = 0;
            for (const Tensor* t : quantized) scratch_bytes = std::max(scratch_bytes, size_t(t->bytes));
            uint8_t* scratch = nullptr;
            check(cudaMalloc(&scratch, scratch_bytes), "allocating Q4_0 tiling scratch");
            const std::unique_ptr<uint8_t, decltype(&cudaFree)> scratch_owner(scratch, cudaFree);
            for (const Tensor* t : quantized) {
                auto* weights = blob + t->off;
                const size_t elements = size_t(t->rows) * t->cols;
                check(cudaMemcpyAsync(scratch, weights, t->bytes, cudaMemcpyDeviceToDevice, nullptr), "staging Q4_0 projection");
                kernels::df2_q4_tile(scratch, weights, weights + elements / 2, t->cols, elements / 32, nullptr);
            }
            // Upload, scratch reuse and tiling all run on the default stream.
            check(cudaStreamSynchronize(nullptr), "tiling Q4_0 projections");
        } else {
            check(cudaStreamSynchronize(nullptr), "uploading draft weights");
        }
    }

    void init() {
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "creating draft stream");
        check(cublasCreate(&blas), "creating draft cuBLAS handle");
        check(cublasSetStream(blas, stream), "setting draft cuBLAS stream");
        check(cublasSetMathMode(blas, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION), "setting cuBLAS math mode");
        full_flash = enabled("STRATA_DMTP_FLASH_FULL");
        full_gemm = !full_flash && enabled("STRATA_DMTP_FULL_GEMM");
        sliding_flash = enabled("STRATA_DMTP_FLASH_SLIDING");
        fast_inject = enabled("STRATA_DMTP_FAST_INJECT");
        if (fast_inject)
            std::fprintf(stderr, "strata dmtp: block inject uses parallel BF16 dot products\n");
        fused_kernels = enabled("STRATA_DMTP_FUSED_KERNELS");
        graph_enabled = enabled("STRATA_DMTP_GRAPH");
        const char* limit = std::getenv("STRATA_DMTP_DRAFT_WINDOW");
        require(!full_flash || !limit, "STRATA_DMTP_FLASH_FULL=1 cannot be used with STRATA_DMTP_DRAFT_WINDOW");
        require(!graph_enabled || ((full_gemm || full_flash) && !limit),
                "STRATA_DMTP_GRAPH=1 needs full grouped or fused attention and no STRATA_DMTP_DRAFT_WINDOW");
        if (full_flash || sliding_flash) {
            int major = 0;
            check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device), "checking draft Tensor Cores");
            require(major >= 8, full_flash ? "STRATA_DMTP_FLASH_FULL=1 needs SM80 or newer" :
                                            "STRATA_DMTP_FLASH_SLIDING=1 needs SM80 or newer");
        }
        if (sliding_flash)
            std::fprintf(stderr, "strata dmtp: sliding draft attention uses fused tensor cores\n");
        if (full_flash) {
            std::fprintf(stderr, "strata dmtp: full draft attention uses fused tensor cores\n");
        } else if (full_gemm) {
            packed_q = alloc<Bf>(kRows * kQWidth);
            packed_a = alloc<float>(kRows * kQWidth);
            std::fprintf(stderr, "strata dmtp: full draft attention uses grouped GEMMs\n");
        }
        if (limit) {
            char* end = nullptr;
            const long cells = std::strtol(limit, &end, 10);
            require(full_gemm && end != limit && *end == '\0' && cells > 0 && cells <= 262144,
                    "STRATA_DMTP_DRAFT_WINDOW needs grouped GEMMs and a positive token count up to 262144");
            draft_window = int(cells);
            std::fprintf(stderr, "strata dmtp: the fifth draft layer reads the most recent %d committed tokens\n", draft_window);
        }
        for (int i = 0; i < kFull; ++i) {
            slide_k[i] = alloc<Bf>(kWindow * kKvWidth);
            slide_v[i] = alloc<Bf>(kWindow * kKvWidth);
        }
        taps = alloc<Bf>(kCtxBatch * kTapsWidth);
        ctx = alloc<Bf>(kCtxBatch * kHidden);
        ctx_k = alloc<Bf>(kCtxBatch * kKvWidth);
        ctx_v = alloc<Bf>(kCtxBatch * kKvWidth);
        embedding = alloc<Bf>(kRows * kHidden);
        streams = alloc<Bf>(kRows * kHyper);
        norm = alloc<Bf>(kRows * kHyper);
        low = alloc<Bf>(kRows * kRank);
        up = alloc<Bf>(kRows * kHyper);
        inject = alloc<Bf>(kRows * kHc);
        mixed = alloc<Bf>(kRows * kHidden);
        conv = alloc<Bf>(kRows * kHidden);
        dyn = alloc<Bf>(kRows * kConvWidth);
        q = alloc<Bf>(kRows * kQWidth);
        k = alloc<Bf>(kRows * kKvWidth);
        v = alloc<Bf>(kRows * kKvWidth);
        a = alloc<Bf>(kRows * kQWidth);
        gate = alloc<Bf>(kRows * kQWidth);
        ff_gate = alloc<Bf>(kRows * kInter);
        ff_up = alloc<Bf>(kRows * kInter);
        out = alloc<Bf>(kRows * kHidden);
        finished = alloc<Bf>(kRows * kHidden);
        inv_freq = alloc<float>(kHalfRope);
        activation = alloc<float>(kRows * kHidden);
        if (q4_projections) {
            // Projection scratch is reused in stream order; the 64-row taps input
            // is larger than any padded input or group of outputs.
            constexpr int elements = kCtxBatch * kTapsWidth;
            projection_f32 = alloc<float>(elements);
            projection_q = alloc<int8_t>(elements);
            projection_d = alloc<float>(elements / 32);
        }
        logits = alloc<float>(kTail * kVocab);
        unary = alloc<float>(kTail * kTop);
        confidence = alloc<float>(kTail);
        head_q = alloc<uint8_t>(kernels::native_q8_1_bytes(kHidden, kTail));
        top_scratch = alloc<uint32_t>(kTail * kernels::kDf2TopBlocks * kTop * 2);
        ids = alloc<int32_t>(kRows + int(graph_enabled));
        if (graph_enabled) {
            check(cudaMallocHost(&graph_inputs, (kRows + 1) * sizeof(int32_t)), "allocating draft graph input staging");
            graph_mtp = alloc<float>(kHidden);
            graph_workspace = alloc<uint8_t>(kGraphBlasWorkspace);
        }
        candidates = alloc<int32_t>(kTail * kTop);
        selected = alloc<int32_t>(kTail);
        float inv[kHalfRope];
        for (int i = 0; i < kHalfRope; ++i) inv[i] = std::pow(kTheta, -float(i) / kHalfRope);
        check(cudaMemcpyAsync(inv_freq, inv, sizeof(inv), cudaMemcpyHostToDevice, stream), "uploading RoPE frequencies");
        check(cudaStreamSynchronize(stream), "uploading RoPE frequencies");
    }

    template <size_t N>
    void linear_q4(const Bf* x, int in, int rows, const ProjectionOutput (&outputs)[N]) {
        static_assert(N <= 3);
        // The legacy GEMM reads all eight columns of the final group, even
        // when only some are stored. Pad only the input, not the GEMM row count.
        const int padded = ((rows + 7) / 8) * 8;
        if (fused_kernels) {
            kernels::df2_quant_rows_bf16(reinterpret_cast<const uint16_t*>(x), in, rows, padded,
                                       projection_q, projection_d, stream);
        } else {
            const int count = rows * in;
            to_float<<<blocks(count), kThreads, 0, stream>>>(x, projection_f32, count);
            if (padded != rows)
                check(cudaMemsetAsync(projection_f32 + count, 0, size_t(padded - rows) * in * sizeof(float), stream),
                      "padding Q4_0 projection");
            kernels::df2_quant_rows(projection_f32, in, padded, projection_q, projection_d, stream);
        }
        std::array<kernels::Df2Mat, N> mats;
        float* next = projection_f32;
        for (size_t i = 0; i < N; ++i) {
            const auto& out = outputs[i];
            mats[i] = {out.projection.weights, next, out.width, true};
            next += rows * out.width;
        }
        kernels::df2_gemm(mats.data(), N, projection_q, projection_d, in, rows, stream);
        for (size_t i = 0; i < N; ++i) {
            const int n = rows * outputs[i].width;
            to_bf<<<blocks(n), kThreads, 0, stream>>>(mats[i].y, outputs[i].output, n);
        }
    }

    void linear(const Projection& w, const Bf* x, Bf* y, int in, int out_width, int rows) {
        if (w.q4) {
            linear_q4(x, in, rows, {{w, y, out_width}});
            return;
        }
        const float one = 1.0f, zero = 0.0f;
        // Checkpoint W and activations are row-major. Interpret W as (in, out)
        // column-major and transpose it; every token is one activation column.
        check(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, out_width, rows, in, &one, w.weights, CUDA_R_16BF, in,
                           x, CUDA_R_16BF, in, &zero, y, CUDA_R_16BF, out_width, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
              "BF16 projection");
    }

    template <size_t N>
    void linear_group(const Bf* x, int in, int rows, const ProjectionOutput (&outputs)[N]) {
        if (std::all_of(outputs, outputs + N, [](const auto& out) { return out.projection.q4; })) {
            linear_q4(x, in, rows, outputs);
        } else {
            for (const auto& out : outputs) linear(out.projection, x, out.output, in, out.width, rows);
        }
    }

    void reserve_context(int requested, bool use_graph) {
        // Only grouped GEMM appends the uncommitted block into the full KV arena.
        const int slots = use_graph ? graph_keys(requested - 1) : requested + (full_gemm ? kRows : 0);
        const int sliding_cells = use_graph ? kWindow : requested;
        // All layers and graph execs reuse this scratch on the same stream.
        const int sliding_count = sliding_flash ? sliding_tiles(sliding_cells) : tiles(std::min(sliding_cells, kWindow) + kRows);
        const int full_count = full_gemm ? 0 : use_graph ? tiles(slots) : tiles(requested + kRows);
        const int count = std::max(sliding_count, full_count);
        if (slots > full_slots || count > partial_tiles) clear_graphs();
        if (slots > full_slots) {
            cudaFree(std::exchange(full_kv, nullptr));
            cudaFree(std::exchange(full_gemm_scratch, nullptr));
            full_slots = 0;
            check(cudaMalloc(&full_kv, size_t(slots) * kKvWidth * (full_gemm ? 1 : 2) * sizeof(Bf)),
                  "allocating full-context draft KV");
            if (full_gemm)
                check(cudaMalloc(&full_gemm_scratch, size_t(slots) * (kKvWidth + kRows * kHeads) * sizeof(float)),
                      "allocating full-context draft FP32 V and scores");
            full_slots = slots;
        }
        if (count > partial_tiles) {
            cudaFree(std::exchange(partial, nullptr));
            partial_tiles = 0;
            check(cudaMalloc(&partial, size_t(count) * kRows * kHeads * (kDim + 2) * sizeof(float)),
                  "allocating draft attention reduction scratch");
            partial_tiles = count;
        }
    }

    void context_batch(const float* source, int n, int pos) {
        to_bf<<<blocks(n * kTapsWidth), kThreads, 0, stream>>>(source, taps, n * kTapsWidth);
        linear(fc, taps, ctx, kTapsWidth, kHidden, n);
        rms<<<n, kThreads, 0, stream>>>(ctx, hidden_norm, ctx, kHidden, 1, true);
        for (int l = 0; l < kLayers; ++l) {
            const auto& w = layers[l];
            linear_group(ctx, kHidden, n, {{w.k, ctx_k, kKvWidth}, {w.v, ctx_v, kKvWidth}});
            if (fused_kernels) {
                kernels::df2_norm_rope_bf16_qk(nullptr, reinterpret_cast<uint16_t*>(ctx_k), nullptr,
                                              reinterpret_cast<const uint16_t*>(w.knorm), inv_freq,
                                              n, 0, kKvHeads, pos, nullptr, kEps, stream);
            } else {
                rms<<<n * kKvHeads, kThreads, 0, stream>>>(ctx_k, w.knorm, ctx_k, kDim, 1, true);
                rope<<<n * kKvHeads, kHalfRope, 0, stream>>>(ctx_k, inv_freq, pos, kKvHeads);
            }
            const bool full = l == kFull;
            if (full && full_gemm) {
                const size_t offset = size_t(pos) * kKvWidth;
                store_full_gemm_kv<<<blocks(n * kKvWidth), kThreads, 0, stream>>>(
                    ctx_k, ctx_v, full_kv + offset, full_gemm_scratch + offset, n);
                continue;
            }
            cache_store<<<blocks(n * kKvWidth), kThreads, 0, stream>>>(
                ctx_k, ctx_v, full ? full_kv : slide_k[l], full ? full_kv + size_t(full_slots) * kKvWidth : slide_v[l],
                n, pos, full ? full_slots : kWindow);
        }
    }

    void mix(const HcWeights& w) {
        rms<<<kRows * kHc, kThreads, 0, stream>>>(streams, w.norm, norm, kHidden, kHc, true);
        linear(w.down, norm, low, kHyper, kRank, kRows);
        hc_silu<<<blocks(kRows * kRank), kThreads, 0, stream>>>(low);
        linear(w.up, low, up, kRank, kHyper, kRows);
        hc_mix<<<blocks(kRows * kHidden), kThreads, 0, stream>>>(norm, up, mixed);
        if (w.inject.weights) {
            if (fast_inject && !w.inject.q4)
                hc_inject_bf16<<<kRows * kHc, kThreads, 0, stream>>>(
                    norm, static_cast<const Bf*>(w.inject.weights), inject);
            else
                linear(w.inject, norm, inject, kHyper, kHc, kRows);
        }
    }

    void prepare(const HcWeights& hc, const ConvWeights& cv) {
        mix(hc);
        linear(cv.projection, mixed, dyn, kHidden, kConvWidth, kRows);
        grouped_conv<<<blocks(kRows * kHidden), kThreads, 0, stream>>>(mixed, dyn, cv.base, conv, 0, 0);
    }
    void combine(const ConvWeights& cv, float clip) {
        grouped_conv<<<blocks(kRows * kHidden), kThreads, 0, stream>>>(out, dyn, cv.base, finished, 1, clip);
        hc_combine<<<blocks(kRows * kHyper), kThreads, 0, stream>>>(streams, finished, inject);
    }

    void full_attention_gemm(int pos, int bucket_keys, const int32_t* pos_dev) {
        const int first = draft_window ? std::max(0, pos - draft_window) : 0;
        const int keys = pos_dev ? bucket_keys : pos - first + kRows;
        const size_t start = size_t(first) * kKvWidth;
        if (pos_dev) {
            // A 256-key bucket contains at most 255 padding rows after the eight draft rows.
            store_graph_kv<<<blocks((kTile - 1 + kRows) * kKvWidth), kThreads, 0, stream>>>(
                k, v, full_kv, full_gemm_scratch, pos_dev, keys);
        } else {
            const size_t tail = size_t(pos) * kKvWidth;
            store_full_gemm_kv<<<blocks(kRows * kKvWidth), kThreads, 0, stream>>>(
                k, v, full_kv + tail, full_gemm_scratch + tail, kRows);
        }
        float* scores = full_gemm_scratch + size_t(full_slots) * kKvWidth;
        pack_queries<<<blocks(kRows * kQWidth), kThreads, 0, stream>>>(q, packed_q);

        constexpr int query_stride = kQueriesPerKv * kDim;
        const long long score_stride = static_cast<long long>(keys) * kQueriesPerKv;
        const float scale = 1.0f / 16.0f, one = 1.0f, zero = 0.0f;
        // Column-major: K^T [keys, dim] x Q [dim, 64] per KV head.
        // Adjacent K/V columns start 512 elements apart; adjacent heads start 256 apart.
        check(cublasGemmStridedBatchedEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, keys, kQueriesPerKv, kDim,
                                       &scale, full_kv + start, CUDA_R_16BF, kKvWidth, kDim,
                                       packed_q, CUDA_R_16BF, kDim, query_stride,
                                       &zero, scores, CUDA_R_32F, keys, score_stride, kKvHeads,
                                       CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "full draft KQ GEMM");
        full_softmax<<<kRows * kHeads, kThreads, 0, stream>>>(scores, keys, pos_dev);
        // V [dim, keys] x P [keys, 64]. FP32 pedantic excludes TF32.
        check(cublasGemmStridedBatchedEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, kDim, kQueriesPerKv, keys,
                                       &one, full_gemm_scratch + start, CUDA_R_32F, kKvWidth, kDim,
                                       scores, CUDA_R_32F, keys, score_stride,
                                       &zero, packed_a, CUDA_R_32F, kDim, query_stride, kKvHeads,
                                       CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT), "full draft VP GEMM");
        unpack_attention<<<blocks(kRows * kQWidth), kThreads, 0, stream>>>(packed_a, a);
    }

    void draft_block(int pos, const float* mtp, int bucket_keys = 0) {
        const int32_t* pos_dev = bucket_keys ? ids + kRows : nullptr;
        if (embed) {
            embed->gather_dev(ids, kRows, activation, stream);
        } else {
            const auto& w = *embed_weight;
            const auto* codes = static_cast<const uint8_t*>(w.data);
            const auto* scales = reinterpret_cast<const float*>(codes + w.codes_bytes);
            const auto* offsets = w.has_offset ? reinterpret_cast<const float*>(codes + w.codes_bytes + w.scales_bytes) : nullptr;
            kernels::embedding_gather_dev(codes, scales, offsets, ids, kRows, kHidden, w.code_bits, w.code_bias, w.group_elems,
                                          kHidden / (8 / w.code_bits), kHidden / w.group_elems, activation, stream);
        }
        to_bf<<<blocks(kRows * kHidden), kThreads, 0, stream>>>(activation, embedding, kRows * kHidden);
        to_bf<<<blocks(kHidden), kThreads, 0, stream>>>(mtp, conv, kHidden);
        rms<<<1, kThreads, 0, stream>>>(conv, t1_norm, conv, kHidden, 1, false);
        linear(t1_down, conv, low, kHidden, kRank, 1);
        linear(t1_up, low, out, kRank, kHidden, 1);
        seed_hc<<<blocks(kRows * kHyper), kThreads, 0, stream>>>(embedding, out, streams);

        for (int l = 0; l < kLayers; ++l) {
            const auto& w = layers[l];
            prepare(w.attn_hc, w.attn_conv);
            linear_group(conv, kHidden, kRows, {{w.q, q, kQWidth}, {w.k, k, kKvWidth}, {w.v, v, kKvWidth}});
            if (fused_kernels) {
                kernels::df2_norm_rope_bf16_qk(reinterpret_cast<uint16_t*>(q), reinterpret_cast<uint16_t*>(k),
                                              reinterpret_cast<const uint16_t*>(w.qnorm), reinterpret_cast<const uint16_t*>(w.knorm),
                                              inv_freq, kRows, kHeads, kKvHeads, pos, pos_dev, kEps, stream);
            } else {
                rms<<<kRows * kHeads, kThreads, 0, stream>>>(q, w.qnorm, q, kDim, 1, true);
                rms<<<kRows * kKvHeads, kThreads, 0, stream>>>(k, w.knorm, k, kDim, 1, true);
                rope<<<kRows * kHeads, kHalfRope, 0, stream>>>(q, inv_freq, pos, kHeads, pos_dev);
                rope<<<kRows * kKvHeads, kHalfRope, 0, stream>>>(k, inv_freq, pos, kKvHeads, pos_dev);
            }
            const bool full = l == kFull;
            if (full && full_gemm) {
                full_attention_gemm(pos, bucket_keys, pos_dev);
            } else {
                int count;
                if (full && full_flash) {
                    count = pos_dev ? bucket_keys / kTile : tiles(pos + kRows);
                    tensor_attention_tiles<false><<<dim3(count, kKvHeads), kThreads, 0, stream>>>(
                        q, full_kv, full_kv + size_t(full_slots) * kKvWidth, k, v, pos, pos_dev, partial);
                } else if (!full && sliding_flash) {
                    count = sliding_tiles(pos_dev ? kWindow : pos);
                    tensor_attention_tiles<true><<<dim3(count, kKvHeads), kThreads, 0, stream>>>(
                        q, slide_k[l], slide_v[l], k, v, pos, pos_dev, partial);
                } else {
                    count = pos_dev ? tiles(kWindow + kRows) : tiles((full ? pos : std::min(pos, kWindow)) + kRows);
                    attention_tiles<<<dim3(count, kRows * kHeads), kThreads, 0, stream>>>(
                        q, full ? full_kv : slide_k[l], full ? full_kv + size_t(full_slots) * kKvWidth : slide_v[l],
                        k, v, pos, full ? full_slots : kWindow, !full, partial, pos_dev);
                }
                attention_merge<<<kRows * kHeads, kThreads, count * sizeof(float), stream>>>(partial, a, count);
            }
            linear(w.output_gate, conv, gate, kHidden, kQWidth, kRows);
            attention_gate<<<blocks(kRows * kQWidth), kThreads, 0, stream>>>(a, gate);
            linear(w.o, a, out, kQWidth, kHidden, kRows);
            combine(w.attn_conv, 0);

            prepare(w.mlp_hc, w.mlp_conv);
            linear_group(conv, kHidden, kRows, {{w.gate, ff_gate, kInter}, {w.up, ff_up, kInter}});
            swiglu<<<blocks(kRows * kInter), kThreads, 0, stream>>>(ff_gate, ff_up);
            linear(w.down, ff_gate, out, kInter, kHidden, kRows);
            combine(w.mlp_conv, 1000);
        }
        mix(mixer);
    }

    void select() {
        const Bf* scored = mixed + kHidden;  // Scored slots 1..6, never A or the last mask.
        to_float<<<blocks(kTail * kHidden), kThreads, 0, stream>>>(scored, activation, kTail * kHidden);
        kernels::native_quantize_q8_1(activation, head_q, kHidden, kTail, stream);
        const int rows = int(draft_head.n);
        if (head_use_il) {
            // The fused quantize + interleave helper only supports up to four columns.
            kernels::native_q8_1_interleave(head_q, head_q_il, kHidden, kTail, stream);
            kernels::native_mmvq_il(draft_head.type, draft_head.rows, head_q, head_q_il, logits, kHidden, rows, kTail, stream);
        } else {
            kernels::native_mmvq(draft_head.type, draft_head.rows, head_q, logits, kHidden, rows, kTail, stream);
        }
        kernels::df2_topk(logits, rows, draft_head.vocab_dev, kTail, top_scratch, unary, candidates, stream);
        linear(sel_proj, scored, low, kHidden, kRank, kTail);
        if (q4_codebooks) {
            // Top-k has already mapped subset columns back to full token IDs.
            to_float<<<blocks(kTail * kRank), kThreads, 0, stream>>>(low, activation, kTail * kRank);
            kernels::df2_select(activation, unary, candidates, reinterpret_cast<const uint16_t*>(sel_pred),
                                reinterpret_cast<const uint16_t*>(sel_succ), kRank, kTail, ids + 1, selected, confidence, stream, true);
        } else {
            select_tail<<<1, 32 * kTop, 0, stream>>>(low, reinterpret_cast<const Bf*>(sel_pred),
                                                   reinterpret_cast<const Bf*>(sel_succ), candidates, unary, ids + 1, selected, confidence);
        }
    }

    cudaGraphExec_t capture_graph(int keys) {
        cudaGraph_t graph = nullptr;
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "starting draft graph capture");
        try {
            draft_block(0, graph_mtp, keys);
            select();
            check(cudaGetLastError(), "capturing draft block and selector");
        } catch (...) {
            cudaStreamEndCapture(stream, &graph);
            if (graph) cudaGraphDestroy(graph);
            throw;
        }
        const auto status = cudaStreamEndCapture(stream, &graph);
        const std::unique_ptr<std::remove_pointer_t<cudaGraph_t>, decltype(&cudaGraphDestroy)> owned_graph(graph, cudaGraphDestroy);
        check(status, "ending draft graph capture");
        cudaGraphExec_t exec = nullptr;
        check(cudaGraphInstantiateWithFlags(&exec, graph, 0), "instantiating draft graph");
        std::unique_ptr<std::remove_pointer_t<cudaGraphExec_t>, decltype(&cudaGraphExecDestroy)> owned_exec(exec, cudaGraphExecDestroy);
        check(cudaGraphUpload(exec, stream), "uploading draft graph");
        return owned_exec.release();
    }

    void warm_graphs(int prompt_cells, int requested) {
        const int first = graph_keys(prompt_cells), last = graph_keys(requested - 1);
        if (first >= first_graph_keys && !graphs.empty() &&
            last <= first_graph_keys + int(graphs.size() - 1) * kTile) return;

        clear_graphs();
        graphs.reserve((last - first) / kTile + 1);
        // Supply fixed workspace during capture so cuBLAS need not introduce graph
        // allocations. Context projection still uses the original cuBLAS workspace.
        check(cublasSetWorkspace(blas, graph_workspace, kGraphBlasWorkspace), "setting draft graph cuBLAS workspace");
        int keys = first;
        try {
            for (; keys <= last; keys += kTile) graphs.push_back(capture_graph(keys));
            synchronize();  // Finish all uploads before the first possible proposal.
            check(cublasSetStream(blas, stream), "restoring draft cuBLAS workspace");
        } catch (const std::exception& e) {
            cudaStreamSynchronize(stream);
            cublasSetStream(blas, stream);
            clear_graphs();
            throw std::runtime_error(std::string(e.what()) + " while warming draft graphs, next bucket " + std::to_string(keys));
        }
        first_graph_keys = first;
        std::fprintf(stderr, "strata dmtp: preloaded %zu draft graphs (%d..%d keys)\n", graphs.size(), first, last);
    }

    void launch_graph(int pos, const int32_t (&tokens)[kRows], const float* mtp) {
        const int keys = graph_keys(pos);
        const int index = (keys - first_graph_keys) / kTile;
        require(pos >= graph_prompt_cells && index >= 0 && size_t(index) < graphs.size(),
                "proposal is outside the preloaded draft graph range");
        std::copy_n(tokens, kRows, graph_inputs);
        graph_inputs[kRows] = pos;
        check(cudaMemcpyAsync(ids, graph_inputs, (kRows + 1) * sizeof(*ids), cudaMemcpyHostToDevice, stream),
              "uploading draft graph IDs and position");
        check(cudaMemcpyAsync(graph_mtp, mtp, kHidden * sizeof(*mtp), cudaMemcpyDeviceToDevice, stream),
              "copying T1 hidden input for draft graph");
        check(cudaGraphLaunch(graphs[index], stream), "launching preloaded draft graph");
        ++graph_launches;
    }

    void synchronize() {
        check(cudaStreamSynchronize(stream), "running draft kernels");
    }
};

Qwen4DmtpDraft::Qwen4DmtpDraft() = default;
Qwen4DmtpDraft::~Qwen4DmtpDraft() = default;

bool Qwen4DmtpDraft::load(const std::string& pack, int device, std::string& err) {
    try {
        const OnDevice guard(device);
        auto impl = std::make_unique<Impl>(device);
        impl->allocations.reserve(48);
        impl->read_pack(pack);
        impl->init();
        std::fprintf(stderr, "strata dmtp: %d Q4_0 projections, %d Q4_0 selector codebooks\n",
                     impl->q4_projections, impl->q4_codebooks ? 2 : 0);
        impl_ = std::move(impl);
        return true;
    } catch (const std::exception& e) { err = e.what(); return false; }
}

bool Qwen4DmtpDraft::bind(const WeightTable& weights, const NativeHead* head, std::string& err,
                        const MtpDrafter* mtp, const std::string& vocab_path) {
    try {
        require(impl_ != nullptr, "load the draft before binding it");
        require(head && head->loaded() && !head->is_split() && head->device() == impl_->device && head->row_bytes() != 0 &&
                head->weight_bytes() / head->row_bytes() == kVocab &&
                kernels::native_mmvq_weight_bytes(head->type(), kHidden, 1) == head->row_bytes(),
                "single-device native head does not match the draft hidden width/vocabulary");
        const auto* embed = native_embed();
        const auto* w = weights.find("token_embd.weight");
        require(embed || (w && w->data && w->ne0 == kHidden && w->ne1 == kVocab && w->code_bits && w->group_elems),
                "target embedding does not match the draft hidden width/vocabulary");
        MtpDrafter::DraftHeadView draft_head{static_cast<const uint8_t*>(head->weights()), nullptr, nullptr, kVocab,
                                           head->type()};
        if (mtp) {
            require(mtp->draft_head_view(head, vocab_path, draft_head) && draft_head.n >= kTop && draft_head.n < kVocab,
                    "requested shared MTP draft head is unavailable or incompatible");
            const auto& ids = *draft_head.vocab_host;
            require(std::all_of(ids.begin(), ids.end(), [](int32_t id) { return id >= 0 && id < kVocab; }),
                    "shared MTP draft vocabulary contains out-of-range token IDs");
            std::fprintf(stderr, "strata dmtp: sharing MTP draft head over %d tokens\n", int(draft_head.n));
        }
        if (!impl_->graphs.empty()) {
            const OnDevice guard(impl_->device);
            impl_->synchronize();
            impl_->report_graph_launches();
            impl_->clear_graphs();
            impl_->capacity = 0;
        }
        bool head_use_il = false;
        if (enabled("STRATA_DMTP_HEAD_IL") && draft_head.type == 14) {  // GGML Q6_K
            const OnDevice guard(impl_->device);
            head_use_il = kernels::native_mmvq_il_supported(draft_head.type, kTail, int(draft_head.n));
            if (head_use_il && !impl_->head_q_il) {
                impl_->allocations.reserve(impl_->allocations.size() + 1);
                impl_->head_q_il = impl_->alloc<uint8_t>(kernels::native_q8_1_il_bytes(kHidden, kTail));
                std::fprintf(stderr, "strata dmtp: tail head uses interleaved Q6\n");
            }
        }
        impl_->head_use_il = head_use_il;
        impl_->draft_head = draft_head;
        impl_->embed = embed;
        impl_->embed_weight = w;
        return true;
    } catch (const std::exception& e) { err = e.what(); return false; }
}

bool Qwen4DmtpDraft::begin_request(int64_t capacity, std::string& err, int64_t prompt_cells) {
    try {
        require(impl_ && impl_->draft_head.rows, "bind the draft before beginning a request");
        require(capacity > 0 && capacity <= 262144, "request capacity is outside the draft's text position range");
        require(prompt_cells == -1 || (prompt_cells >= 0 && prompt_cells < capacity),
                "prompt_cells must leave room for a proposal within request capacity");
        const OnDevice guard(impl_->device);
        impl_->capacity = 0;
        const bool use_graph = impl_->graph_enabled && prompt_cells >= 0;
        if (impl_->graph_enabled) {
            impl_->report_graph_launches();
            impl_->synchronize();
        }
        impl_->reserve_context(int(capacity), use_graph);
        if (use_graph) {
            impl_->warm_graphs(int(prompt_cells), int(capacity));
            impl_->graph_prompt_cells = int(prompt_cells);
        }
        impl_->capacity = int(capacity);
        impl_->committed = 0;
        return true;
    } catch (const std::exception& e) { err = e.what(); return false; }
}

bool Qwen4DmtpDraft::context(const float* taps_dev, int n, int64_t pos0, std::string& err, bool sync) {
    if (!impl_ || impl_->capacity <= 0 || pos0 != impl_->committed || n < 0 ||
        n > impl_->capacity - impl_->committed || (n && !taps_dev)) {
        err = "qwen4 dmtp: context must append contiguous committed taps within request capacity";
        return false;
    }
    const OnDevice guard(impl_->device);
    try {
        for (int i = 0; i < n;) {
            const int count = std::min(n - i, kCtxBatch);
            impl_->context_batch(taps_dev + size_t(i) * kTapsWidth, count, int(pos0) + i);
            i += count;
        }
        check(cudaGetLastError(), "launching draft context kernels");
        if (sync) impl_->synchronize();
        impl_->committed += n;
        return true;
    } catch (const std::exception& e) {
        cudaStreamSynchronize(impl_->stream);
        impl_->capacity = 0;
        err = e.what();
        return false;
    }
}

bool Qwen4DmtpDraft::wait(std::string& err) {
    try {
        require(impl_ != nullptr, "load the draft before waiting for its stream");
        const OnDevice guard(impl_->device);
        impl_->synchronize();
        return true;
    } catch (const std::exception& e) {
        if (impl_) impl_->capacity = 0;
        err = e.what();
        return false;
    }
}

bool Qwen4DmtpDraft::propose(int64_t pos, int32_t anchor, int32_t t1, const float* mtp_hidden_dev,
                            int32_t* tail, float* prob, std::string& err, int32_t* top16) {
    if (!impl_ || pos != impl_->committed || pos >= impl_->capacity || anchor < 0 || anchor >= kVocab || t1 < 0 || t1 >= kVocab ||
        !mtp_hidden_dev || !tail || !prob) {
        err = "qwen4 dmtp: proposal needs a contiguous context and valid T1 input";
        return false;
    }
    const OnDevice guard(impl_->device);
    const int32_t tokens[kRows] = {anchor, t1, kMask + 1, kMask + 2, kMask + 3, kMask + 4, kMask + 5, kMask + 6};
    try {
        const bool use_graph = impl_->graph_prompt_cells >= 0;
        if (use_graph) {
            impl_->launch_graph(int(pos), tokens, mtp_hidden_dev);
        } else {
            check(cudaMemcpyAsync(impl_->ids, tokens, sizeof(tokens), cudaMemcpyHostToDevice, impl_->stream), "uploading draft tokens");
            impl_->draft_block(int(pos), mtp_hidden_dev);
            impl_->select();
        }
        check(cudaMemcpyAsync(tail, impl_->selected, kTail * sizeof(*tail), cudaMemcpyDeviceToHost, impl_->stream), "copying draft tokens");
        check(cudaMemcpyAsync(prob, impl_->confidence, kTail * sizeof(*prob), cudaMemcpyDeviceToHost, impl_->stream), "copying draft confidence");
        if (top16) {
            check(cudaMemcpyAsync(top16, impl_->candidates, kTail * kTop * sizeof(*top16), cudaMemcpyDeviceToHost, impl_->stream),
                  "copying draft top-16 candidates");
        }
        check(cudaGetLastError(), "launching draft kernels");
        impl_->synchronize();
        if (use_graph && impl_->graph_launches == 1)
            std::fprintf(stderr, "strata dmtp: first preloaded draft graph replay at pos %lld (%d keys)\n",
                         static_cast<long long>(pos), graph_keys(int(pos)));
        return true;
    } catch (const std::exception& e) {
        cudaStreamSynchronize(impl_->stream);
        impl_->capacity = 0;
        err = e.what();
        return false;
    }
}

}  // namespace strata::core
