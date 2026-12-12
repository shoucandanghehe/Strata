// Qwen4 2048 x 512, mode 8. A lane owns the same complete 32-weight
// dot(s) as IQ3_PIPE. Most experts in a short window see one or two entries:
// keep their activation blocks live across this warp's output row pairs.
// Larger groups retain the four-entry shared-activation path.
template<bool GateUp>
__global__ void __launch_bounds__(256) iq3_sparse_kernel(const unsigned long long* grp_ptr, const int32_t* start,
                                                        const int32_t* n_groups, const int32_t* entry,
                                                        const block_q8_1* input, NativeExpertLayout L, void* output) {
    pdl_trigger();
    pdl_wait();
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int begin = start[g], end = start[g + 1];
    if (begin >= end) return;
    constexpr int NT = 256;
    constexpr int width = GateUp ? 32 : 16, stride = GateUp ? 64 : 16;
    constexpr int pairs = NT / width;
    constexpr size_t row_bytes = (GateUp ? 8 : 2) * sizeof(block_iq3_s);
    const int tid = threadIdx.x, lane = tid % width;
    const int row0 = blockIdx.x * (GateUp ? 32 : 64);
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    __shared__ uint32_t grid[528];
    __shared__ block_q8_1 sx[4 * stride];
    __shared__ float res[GateUp ? 4 : 1][GateUp ? 64 : 1];
    iq3_stage(grid, tid);
    for (int c = begin; c < end; c += 4) {
        const int n = min(4, end - c);
        if (n > 2) {
            for (int j = 0; j < n; ++j) {
                const int e = GateUp ? entry[c + j] : c + j;
                const int* src = (const int*) (input + (size_t) e * stride);
                for (int i = tid; i < 9 * stride; i += NT) ((int*) sx)[j * 9 * stride + i] = src[i];
            }
        }
        __syncthreads();
        auto rows = [&](auto count) {
            constexpr int N = decltype(count)::value;
            constexpr bool reg = N <= 2;
            struct LaneX { int qs[8]; half2 ds; };
            LaneX x0[N];
            [[maybe_unused]] LaneX x1[N];
            if constexpr (reg) {
#pragma unroll
                for (int j = 0; j < N; ++j) {
                    const int e = GateUp ? entry[c + j] : c + j;
                    const block_q8_1* x = input + (size_t) e * stride + lane;
                    x0[j].ds = x[0].ds;
                    if constexpr (GateUp) x1[j].ds = x[32].ds;
#pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        x0[j].qs[m] = get_int_b4(x[0].qs, m);
                        if constexpr (GateUp) x1[j].qs[m] = get_int_b4(x[32].qs, m);
                    }
                }
            }
            auto row = [&](int r) {
                if constexpr (GateUp) return blob + (r < 32 ? 0 : L.up_off) + (row0 + (r & 31)) * row_bytes;
                else return blob + L.down_off + (row0 + r) * row_bytes;
            };
            for (int r = tid / width; r < 64; r += 2 * pairs) {
                float a[N] = {}, b[N] = {};
                const uint8_t* w0 = row(r), *w1 = row(r + pairs);
                if constexpr (reg) {
                    iq3_pair<1, true>(w0, w1, lane, x0, grid, a, b);
                    if constexpr (GateUp) iq3_pair<1, true>(w0, w1, lane + 32, x1, grid, a, b);
                } else {
                    iq3_pair<stride>(w0, w1, lane, sx, grid, a, b);
                    if constexpr (GateUp) iq3_pair<stride>(w0, w1, lane + 32, sx, grid, a, b);
                }
#pragma unroll
                for (int j = 0; j < N; ++j) {
#pragma unroll
                    for (int o = width / 2; o; o >>= 1) {
                        a[j] += __shfl_xor_sync(0xffffffffu, a[j], o);
                        b[j] += __shfl_xor_sync(0xffffffffu, b[j], o);
                    }
                    if (!lane) {
                        if constexpr (GateUp) { res[j][r] = a[j]; res[j][r + pairs] = b[j]; }
                        else {
                            float* dst = (float*) output + (size_t) entry[c + j] * 2048 + row0 + r;
                            dst[0] = a[j]; dst[pairs] = b[j];
                        }
                    }
                }
            }
        };
        switch (n) {
            case 1: rows(std::integral_constant<int, 1>{}); break;
            case 2: rows(std::integral_constant<int, 2>{}); break;
            case 3: rows(std::integral_constant<int, 3>{}); break;
            default: rows(std::integral_constant<int, 4>{}); break;
        }
        if constexpr (GateUp) {
            __syncthreads();
            const int warp = tid >> 5;
            if (warp < n) {
                const float gval = res[warp][lane], u = res[warp][32 + lane];
                const float xi = rdna23_swiglu_prod(gval, u);
                float amax = fabsf(xi), sum = xi;
#pragma unroll
                for (int o = 16; o; o >>= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                    sum += __shfl_xor_sync(0xffffffffu, sum, o);
                }
                const float d = q8_1_finite(amax / 127.0f);
                auto* y = (block_q8_1*) output + (size_t) (c + warp) * 16 + blockIdx.x;
                y->qs[lane] = q8_1_quant(xi, d, amax);
                if (!lane) y->ds = q8_1_ds(d, sum);
            }
        }
        if (c + 4 < end) __syncthreads();
    }
}
