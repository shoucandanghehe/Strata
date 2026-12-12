// Every IQ3_S grid byte is odd: flipping bits 1..7 negates it exactly.
// Keep this mask local to IQ3_S; the other codebooks include even values.
__device__ __forceinline__ void iq3_stage(uint32_t* grid, int tid) {
    grid[tid] = iq3s_grid[tid];
    grid[tid + 256] = iq3s_grid[tid + 256];
    if (tid < 16) grid[512 + tid] = (uint32_t) nib_mask(tid) & 0xfefefefeu;
}

// Read both rows before either dot. Look up the next 16 weights while the current
// half feeds DP4A. The activation is shared; each row keeps its own integer sum.
// LaneX: x already points at this lane's one q8_1 block per entry, in registers.
template<int Stride, bool LaneX = false, class X, int N>
__device__ __forceinline__ void iq3_pair(const uint8_t* a, const uint8_t* b, int k, const X* x,
                                         const uint32_t* grid, float (&sa)[N], float (&sb)[N]) {
    const int i = k & 7, xk = LaneX ? 0 : k;
    struct Block { uint32_t codes[2], signs, high; int scale; float d; };
    auto fetch = [&](const uint8_t* row) {
        const auto& w = ((const block_iq3_s*) row)[k >> 3];
        return Block{{(uint32_t) get_int_b2(w.qs, 2 * i), (uint32_t) get_int_b2(w.qs, 2 * i + 1)},
                     (uint32_t) get_int_b2(w.signs, i), w.qh[i],
                     1 + 2 * ((w.scales[i >> 1] >> ((i & 1) * 4)) & 15), __half2float(w.d)};
    };
    struct Half { int v[4]; };
    auto unpack = [&](const Block& w, int h) {
        Half r;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int id = ((w.codes[h] >> (8 * j)) & 255) | ((w.high << (8 - 4 * h - j)) & 256);
            r.v[j] = grid[id] ^ grid[512 + ((w.signs >> (16 * h + 4 * j)) & 15)];
        }
        return r;
    };
    auto dot = [&](Half r, int h, int (&sum)[N]) {
#pragma unroll
        for (int m = 0; m < 4; ++m) {
#pragma unroll
            for (int j = 0; j < N; ++j)
                sum[j] = ggml_cuda_dp4a(r.v[m], get_int_b4(x[j * Stride + xk].qs, 4 * h + m), sum[j]);
        }
    };
    const Block u = fetch(a), v = fetch(b);
    int ia[N] = {}, ib[N] = {};
    const Half u0 = unpack(u, 0), u1 = unpack(u, 1);
    dot(u0, 0, ia);
    const Half v0 = unpack(v, 0);
    dot(u1, 1, ia);
    const Half v1 = unpack(v, 1);
    dot(v0, 0, ib);
#pragma unroll
    for (int j = 0; j < N; ++j) sa[j] += u.d * __low2float(x[j * Stride + xk].ds) * (ia[j] * u.scale);
    dot(v1, 1, ib);
#pragma unroll
    for (int j = 0; j < N; ++j) sb[j] += v.d * __low2float(x[j * Stride + xk].ds) * (ib[j] * v.scale);
}
