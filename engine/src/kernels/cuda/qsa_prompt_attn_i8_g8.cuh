// Included inside qsa_prompt_attn.cu's anonymous namespace. One warp per (query, KV head): put the eight
// query heads on the N axis of both products, not in half of an M tile. Neighbouring queries can hit in L1
// but never have to agree on the selection, its order or even the number of chunks.
#if STRATA_PA_SM80
__device__ __forceinline__ void imma16832_su(int* c, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void split3x4(const float* x, float up, uint32_t& h, uint32_t& l, uint32_t& m) {
    int hh[4], ll[4], mm[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) split3(x[e] * up, hh[e], ll[e], mm[e]);
    h = pack4(hh[0], hh[1], hh[2], hh[3]);
    l = pack4(ll[0], ll[1], ll[2], ll[3]);
    m = pack4(mm[0], mm[1], mm[2], mm[3]);
}

#endif

struct I8G8Warp {
    // One 32-cell slab for each 64-dim group. V replaces K after its MMA, then the following K replaces V.
    __align__(16) int8_t kv[4][CH2][64];
    __align__(8) __half sc[2][CH2][4];
    float4 prob[8][8];
};

__global__ void __launch_bounds__(128, 2)
prompt_attn_i8v3_g8_kernel(const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids,
                           const int32_t* __restrict__ steps, int n_kv_heads, int page_size, float scale_log2,
                           float* __restrict__ attn, int cap, int n_q) {
#if STRATA_PA_SM80
    if constexpr (G != 8) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    const int qi = blockIdx.x * (blockDim.x >> 5) + warp, kvh = blockIdx.y;
    if (qi >= n_q) return;
    const size_t off = ((size_t) qi * n_kv_heads + kvh) * G * HD;
    q += off;
    attn += off;
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    extern __shared__ __align__(16) unsigned char smem_raw[];
    I8G8Warp& S = reinterpret_cast<I8G8Warp*>(smem_raw)[warp];
    const uint32_t base = (uint32_t) __cvta_generic_to_shared(S.kv);
    const int shift = __ffs(page_size) - 1;
    auto row_of = [&](int cell) -> long long {
        if (cell < 0) return -1;
        const int page = __ldg(p.page_table + (cell >> shift));
        return page < 0 ? -1 : ((long long) page * n_kv_heads + kvh) * page_size + (cell & (page_size - 1));
    };
    auto cell_of = [&](int c) { return c < n ? __ldg(ids + c) : -1; };
    auto issue = [&](long long row, int kv, int g) {
        if (g == 0) {
            // A lane loads the four scales for one cell. Permute so the four-cell runs used by each lane
            // of the softmax and P quantizer are independent shared-memory broadcasts.
            const int r = (lane >> 2) + (lane & 3) * 8;
            const uint32_t dst = (uint32_t) __cvta_generic_to_shared(&S.sc[kv][r][0]);
            const uint16_t* src = (kv ? p.v_scale : p.k_scale) + (row < 0 ? 0 : row * 4);
            asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                         :: "r"(dst), "l"(src), "r"(row < 0 ? 0 : 8) : "memory");
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = gid + 8 * j;
            const long long rr = __shfl_sync(0xffffffffu, row, c);
            const int8_t* src = (kv ? p.v_q : p.k_q) + (rr < 0 ? 0 : rr * HD + g * 64 + tig * 16);
            // K: MMA rows gid, gid+8 of tiles 0,1 yield cells 4*gid+[0,1,2,3]. The XOR keeps
            // adjacent stores on opposite banks. V: matrix 0/1 gives cells 4*tig+[0,1]/[2,3].
            const int kr = ((c >> 2) ^ (c & 1)) + (c & 3) * 8;
            const int vr = (c & 16) + (c & 2) * 4 + ((c & 12) >> 1) + (c & 1);
            cp_async16_ca(base + g * CH2 * 64 + swz(kv ? vr : kr, tig * 16), src, rr >= 0);
        }
        cp_async_commit_v3();
    };
    auto wait_slab = [] {
        asm volatile("cp.async.wait_group 3;\n" ::: "memory");
        __syncwarp();
    };

    long long row = row_of(cell_of(lane));
    int next = cell_of(CH2 + lane);
#pragma unroll
    for (int g = 0; g < 4; ++g) issue(row, 0, g);

    // B fragments are one query head per four lanes. The output fragments have heads 2*tig and 2*tig+1.
    uint32_t qb[4][2][3][2];
    float qinv[4][2];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        float v[4][4], mx = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float4 x = *reinterpret_cast<const float4*>(q + gid * HD + g * 64 + j * 16 + tig * 4);
            v[j][0] = x.x; v[j][1] = x.y; v[j][2] = x.z; v[j][3] = x.w;
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w))));
        }
#pragma unroll
        for (int o = 1; o < 4; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        const float up = mx > 0.0f ? 127.0f / mx : 0.0f;
#pragma unroll
        for (int h = 0; h < 2; ++h) qinv[g][h] = __shfl_sync(0xffffffffu, mx * (1.0f / 127.0f), 8 * tig + 4 * h);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            auto& b = qb[g][j >> 1];
            split3x4(v[j], up, b[0][j & 1], b[1][j & 1], b[2][j & 1]);
        }
    }
    float acc[4][4][4] = {};
    float mrow[2] = {-INFINITY, -INFINITY}, lsum[2] = {};
    const int mat = lane >> 3, mr = lane & 7;
    for (int c0 = 0; c0 < n; c0 += CH2) {
        const long long row_next = row_of(next);
        next = cell_of(c0 + 2 * CH2 + lane);
        float score[2][4] = {};
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            wait_slab();
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                int hi[4] = {}, lo[4] = {}, mid[4] = {};
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    uint32_t k[4];
                    const int r = mt * 16 + (mat & 1) * 8 + (mr ^ (mat & 1));
                    ldmatrix_x4_v3(k, base + g * CH2 * 64 + swz(r, ks * 32 + (mat >> 1) * 16));
                    const auto& b = qb[g][ks];
                    imma16832(hi, k, b[0]);
                    imma16832(lo, k, b[1]);
                    imma16832_su(mid, k, b[2]);
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int e = mt * 2 + (j >> 1), h = j & 1;
                    const float ks = __half2float(S.sc[0][gid + e * 8][g]);
                    // Round the group's product before adding the next one, as in v3's shared partials.
                    score[h][e] += __fmul_rn(join3(hi[j], lo[j], mid[j]) * qinv[g][h], ks);
                }
            }
            __syncwarp();
            issue(row, 1, g);
        }

        // Exactly v3's softmax: four consecutive cells per lane, then xor among eight lanes per head.
        float alpha[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                score[h][j] = c0 + gid * 4 + j < n ? score[h][j] * scale_log2 : -INFINITY;
                mx = fmaxf(mx, score[h][j]);
            }
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float old = mrow[h];
            mrow[h] = fmaxf(old, mx);
            alpha[h] = old == -INFINITY ? 0.0f : exp2f(old - mrow[h]);
            float sum = 0.0f, e[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                e[j] = score[h][j] == -INFINITY ? 0.0f : exp2f(score[h][j] - mrow[h]);
                sum += e[j];
            }
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            lsum[h] = fmaf(lsum[h], alpha[h], sum);
            const int head = 2 * tig + h;
            S.prob[head][gid ^ (head & 6) ^ (h * 4)] = make_float4(e[0], e[1], e[2], e[3]);
        }
        __syncwarp();
        float4 prob[2];
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) prob[kh] = S.prob[gid][(tig + kh * 4) ^ (gid & 6) ^ ((gid & 1) * 4)];
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            wait_slab();
            float v[2][4], mx = 0.0f;
#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                const float pp[4] = {prob[kh].x, prob[kh].y, prob[kh].z, prob[kh].w};
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    v[kh][e] = pp[e] * __half2float(S.sc[1][tig + kh * 4 + e * 8][g]);
                    mx = fmaxf(mx, v[kh][e]);
                }
            }
#pragma unroll
            for (int o = 1; o < 4; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float up = mx > 0.0f ? 127.0f / mx : 0.0f;
            float pinv[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) pinv[h] = __shfl_sync(0xffffffffu, mx * (1.0f / 127.0f), 8 * tig + 4 * h);
            uint32_t b[3][2];
#pragma unroll
            for (int kh = 0; kh < 2; ++kh) split3x4(v[kh], up, b[0][kh], b[1][kh], b[2][kh]);
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                // Each transposed b16 element holds two adjacent dimensions. Gather the even/odd bytes
                // of two matrices to form the four cells of each s8 MMA register.
                uint32_t a[4], raw[4];
                ldmatrix_x4_trans_v3(raw, base + g * CH2 * 64 + swz(lane, mt * 16));
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    a[2 * kh] = __byte_perm(raw[2 * kh], raw[2 * kh + 1], 0x6420);
                    a[2 * kh + 1] = __byte_perm(raw[2 * kh], raw[2 * kh + 1], 0x7531);
                }
                int hi[4] = {}, lo[4] = {}, mid[4] = {};
                imma16832(hi, a, b[0]);
                imma16832(lo, a, b[1]);
                imma16832_su(mid, a, b[2]);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float x = join3(hi[j], lo[j], mid[j]) * pinv[j & 1];
                    acc[g][mt][j] = fmaf(acc[g][mt][j], alpha[j & 1], x);
                }
            }
            __syncwarp();
            if (c0 + CH2 < n) issue(row_next, 0, g);
            else cp_async_commit_v3();
        }
        row = row_next;
    }
    cp_async_wait0_v3();
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const float inv = lsum[h] > 0.0f ? 1.0f / lsum[h] : 0.0f;
#pragma unroll
        for (int g = 0; g < 4; ++g)
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                const int d = g * 64 + mt * 16 + gid * 2;
                *reinterpret_cast<float2*>(attn + (2 * tig + h) * HD + d) =
                    make_float2(acc[g][mt][h] * inv, acc[g][mt][h + 2] * inv);
            }
    }
#endif
}

bool launch_i8v3_g8(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                    int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st, int warps) {
    const int64_t max_q = 65535LL * warps;
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    for (int64_t q0 = 0; q0 < n_q; q0 += max_q) {
        const int nb = (int) std::min(max_q, n_q - q0);
        const dim3 grid((nb + warps - 1) / warps, (unsigned) s.n_head_kv);
        prompt_attn_i8v3_g8_kernel<<<grid, warps * 32, warps * sizeof(I8G8Warp), st>>>(
            q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
            (int) s.page_size, scale_log2, attn + q0 * s.n_head * HD, (int) cap, nb);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_batch (v3 G8): %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}
