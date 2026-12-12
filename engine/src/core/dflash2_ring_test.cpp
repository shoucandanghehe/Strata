// src/core/dflash2_ring_test.cpp - the drafter's ring log and rebuild (Dflash2Drafter::begin_request), against the ring an uninterrupted update sequence left.
//
//     dflash2_ring_test PACK [device]
//
// Context rows are fed with deterministic pseudo-random taps (a function of the position, so any lineage can be refed), for lineage A up to a point P, the ring is
// copied out, then the update goes on far enough to wrap the ring (and, in the other scenarios, another lineage takes over).  begin_request must then rebuild the
// window the first draft reads, [n - 2047, resume), and the K/V bytes of every rebuilt slot must equal, bit for bit, those of the copy taken at P:
//   1 rewind     : A fed to P + 600, rewound to P (a repeated or rewound prefix)             -> rebuild from the live log
//   2 parked     : A fed to P, B fed (different tokens and taps), A resumed at P             -> swap from the stash, rebuild
//   3 branch     : A fed to P + 700, a request branches at P - 300 with other tokens, then A's old branch resumes at P -> stash copy (shared chunks, copy on write)
//   4 off        : STRATA_DF2_RING_LOG=0 (env set before the run): the same rewind finds the window blank (the old behaviour), reported not asserted
//   5 evicted    : a stash too small to keep A: the resume is cold (missing rows reported, *cold set)
//   6 runtime    : move committed state and wrapped deferred taps to a clone with an existing draft graph
//   7 pair       : two-slot graphs against independent slot graphs, including a changed row split on replay and log rebuild
//   8 group      : uneven context updates, reordered grouped drafts, then a solo draft without replay or deferred taps
// Exit 0 when every assertion holds.
#include "strata/core/dflash2.hpp"
#include "strata/kernels/window_limits.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using strata::core::Dflash2Drafter;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-100s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

// Tap width and KV geometry come from the loaded pack (n_taps * n_embd, n_layers, n_kv_heads).

float tap_value(uint32_t lineage, int64_t pos, int i) {
    uint32_t x = (uint32_t) pos * 2654435761u ^ (uint32_t) i * 40503u ^ lineage * 97531u;
    x ^= x >> 15; x *= 2246822519u; x ^= x >> 13; x *= 3266489917u; x ^= x >> 16;
    return ((float) (x & 0xFFFF) / 32768.0f - 1.0f) * (1.0f + 0.25f * (float) (i % 7));
}

// feeds the rows [from, to) of `lineage` (tokens: token_of(lineage, pos)) as context updates, 256 rows a call, and notes the tokens
int32_t token_of(uint32_t lineage, int64_t pos) { return (int32_t) (1000 + ((uint32_t) pos * 7919u + lineage * 104729u) % 50000u); }

bool feed(Dflash2Drafter& d, float* dev, uint32_t lineage, int64_t from, int64_t to, std::string& err) {
    const int tap_w = d.n_taps() * d.n_embd();
    std::vector<float> h((size_t) 256 * (size_t) tap_w);
    for (int64_t p0 = from; p0 < to; p0 += 256) {
        const int64_t n = std::min<int64_t>(256, to - p0);
        for (int64_t r = 0; r < n; ++r)
            for (int i = 0; i < tap_w; ++i) h[(size_t) r * (size_t) tap_w + (size_t) i] = tap_value(lineage, p0 + r, i);
        if (cudaMemcpyAsync(dev, h.data(), (size_t) n * (size_t) tap_w * 4, cudaMemcpyHostToDevice, d.stream()) != cudaSuccess) {
            err = "upload";
            return false;
        }
        if (!d.context(dev, n, p0, err)) return false;
        std::vector<int32_t> tk((size_t) n);
        for (int64_t r = 0; r < n; ++r) tk[(size_t) r] = token_of(lineage, p0 + r);
        d.note_rows(tk.data(), n, p0);
    }
    return true;
}

std::vector<int32_t> ids_of(uint32_t lineage, int64_t n) {
    std::vector<int32_t> v((size_t) n);
    for (int64_t p = 0; p < n; ++p) v[(size_t) p] = token_of(lineage, p);
    return v;
}

// bytes of slot s of layer l: K and V, n_kv_heads x 128 floats
bool slot_equal(const Dflash2Drafter& d, const std::vector<float>& a, const std::vector<float>& b, int slot) {
    const int nkv = d.n_kv_heads(), nl = d.n_layers();
    const size_t per = (size_t) Dflash2Drafter::kRing * (size_t) nkv * 128;
    for (int l = 0; l < nl; ++l)
        for (int kv = 0; kv < 2; ++kv)
            for (int h = 0; h < nkv; ++h) {
                const size_t off = ((size_t) l * 2 + (size_t) kv) * per + ((size_t) h * Dflash2Drafter::kRing + (size_t) slot) * 128;
                if (std::memcmp(&a[off], &b[off], 128 * 4) != 0) return false;
            }
    return true;
}

// every slot of the positions [lo, hi) holds the row `ref` has (same bytes), tagged with the drafter's current epoch and that position
int count_bad(Dflash2Drafter& d, const std::vector<float>& ref, int64_t lo, int64_t hi, int* wrong_tag) {
    std::vector<float> now;
    std::vector<int64_t> tags;
    std::string err;
    if (!d.debug_ring(now, tags, err)) { std::printf("debug_ring: %s\n", err.c_str()); return 1 << 20; }
    int bad = 0;
    *wrong_tag = 0;
    for (int64_t p = lo; p < hi; ++p) {
        const int slot = (int) (p % Dflash2Drafter::kRing);
        if ((tags[(size_t) slot] & 0xFFFFFFFFll) != p || tags[(size_t) slot] < 0) { ++*wrong_tag; ++bad; continue; }
        if (!slot_equal(d, now, ref, slot)) ++bad;
    }
    return bad;
}

#if !defined(STRATA_USE_HIP)
bool pair_test(Dflash2Drafter& a, Dflash2Drafter& b, float* dev, std::string& err) {
    using D = Dflash2Drafter;
    using Input = D::Pair::Input;
    D::Pair pair(a, b, dev);
    if (!pair.supported()) {
        const char* required = std::getenv("STRATA_V2_DRAFT");
        if (required && std::strcmp(required, "1") == 0) {
            err = "STRATA_V2_DRAFT=1 requires a supported pair in this test";
            return false;
        }
        std::printf("7 pair: skipped (requires CUDA BF16 rings, DP4A blocks and graphs)\n");
        return true;
    }
    std::printf("7 pair (two physical slots, independent single-graph references)\n");
    a.reset();
    b.reset();
    b.reset();  // distinct epochs and different starting positions
    if (!feed(b, dev, 2, 0, 5, err)) return false;
    D* slots[] = {&a, &b};
    D refs[2];
    for (int s = 0; s < 2; ++s) {
        if (!refs[s].clone_alloc(a, err) || !refs[s].clone_bind(a, err) || !refs[s].copy_state_from(*slots[s], err)) return false;
    }
    const int width = a.n_taps() * a.n_embd();
    std::vector<float> taps((size_t) D::kRows * width);
    const Input rounds[][2] = {
        {{0, 1, 0, 7}, {5, 3, 5, 19}},
        {{4, 3, 1, 11}, {0, 1, 8, 13}},  // same graph, reversed order and different rejected gaps
        {{0, 4, 4, 23}, {4, 4, 9, 5}},
    };
    for (const auto& inputs : rounds) {
        int32_t tokens[2][D::kDrafts], ref_tokens[2][D::kDrafts];
        float probs[2][D::kDrafts], ref_probs[2][D::kDrafts];
        std::fill(taps.begin(), taps.end(), -7.0f);  // poison rejected rows
        for (int s = 0; s < 2; ++s) {
            const auto& in = inputs[s];
            const auto ids = ids_of(s + 1, in.pos + in.count);
            slots[s]->note_rows(ids.data() + in.pos, in.count, in.pos);
            for (int r = 0; r < in.count; ++r)
                for (int i = 0; i < width; ++i)
                    taps[(size_t) (in.first + r) * width + i] = tap_value(s + 1, in.pos + r, i);
        }
        // Pageable H2D can return after staging. Both reference streams and the
        // paired graph must see the same completed upload, even after reordering.
        if (cudaMemcpy(dev, taps.data(), taps.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaStreamSynchronize(nullptr) != cudaSuccess) {
            err = "pair tap upload";
            return false;
        }
        for (int s = 0; s < 2; ++s) {
            const auto& in = inputs[s];
            auto& ref = refs[s];
            if (cudaMemcpyAsync(ref.landing(), dev + (size_t) in.first * width, (size_t) in.count * width * sizeof(float),
                                cudaMemcpyDeviceToDevice, ref.stream()) != cudaSuccess ||
                !ref.draft(ref.landing(), in.count, in.pos, in.anchor, ref_tokens[s], ref_probs[s], err)) return false;
        }
        if (!pair.launch(inputs[0], inputs[1], err) || !pair.finish(tokens[0], probs[0], tokens[1], probs[1], err)) return false;
        for (int s = 0; s < 2; ++s) {
            std::vector<float> rows, expected;
            if (!slots[s]->debug_rows(rows, err) || !refs[s].debug_rows(expected, err)) return false;
            check(slots[s]->ring_hi() == inputs[s].pos + inputs[s].count &&
                  std::memcmp(rows.data(), expected.data(), rows.size() * sizeof(float)) == 0 &&
                  std::memcmp(tokens[s], ref_tokens[s], sizeof(tokens[s])) == 0 &&
                  std::memcmp(probs[s], ref_probs[s], sizeof(probs[s])) == 0,
                  "pair matches independent slot graph: position, block rows, drafts and probabilities");
        }
    }
    for (int s = 0; s < 2; ++s) {
        auto& d = *slots[s];
        std::vector<float> kv, expected;
        std::vector<int64_t> tags, expected_tags;
        if (!d.debug_ring(kv, tags, err) || !refs[s].debug_ring(expected, expected_tags, err)) return false;
        check(tags == expected_tags && std::memcmp(kv.data(), expected.data(), kv.size() * sizeof(float)) == 0,
              "paired ring and every tag match the slot's independent graph");
        if (s == 0) {
            // The pair borrowed both block workspaces. A surviving slot replays its own earlier landing graph.
            int32_t tokens[D::kDrafts], reference[D::kDrafts];
            float probs[D::kDrafts], ref_probs[D::kDrafts];
            const int64_t pos = d.ring_hi();
            const int32_t token = token_of(1, pos);
            d.note_rows(&token, 1, pos);
            const auto solo = [&](D& slot, int32_t* output, float* prob) {
                return cudaMemcpyAsync(slot.landing(), dev, (size_t) width * sizeof(float), cudaMemcpyDeviceToDevice, slot.stream()) == cudaSuccess &&
                       slot.draft(slot.landing(), 1, pos, 3, output, prob, err);
            };
            if (!solo(d, tokens, probs) || !solo(refs[s], reference, ref_probs) || !refs[s].debug_ring(expected, expected_tags, err)) return false;
            check(std::memcmp(tokens, reference, sizeof(tokens)) == 0 && std::memcmp(probs, ref_probs, sizeof(probs)) == 0,
                  "single-slot graph still reads the correct landing buffer after a pair");
        }
        if (!d.ring_log_on()) continue;
        const auto ids = ids_of(s + 1, d.ring_hi());
        const int row = s == 0 ? 7 : 12;  // final paired row, not the subsequent solo update
        if (!d.context(dev, 1, D::kRing + row, err)) return false;
        bool cold = true;
        d.begin_request(ids.data(), ids.size(), ids.size(), &cold);
        if (!d.debug_ring(kv, tags, err)) return false;
        check(!cold && d.last_rebuilt == 1 && tags == expected_tags && slot_equal(d, kv, expected, row),
              "each slot rebuilds from its own slice of the paired activation log");
    }
    return true;
}

bool group_test(Dflash2Drafter& a, Dflash2Drafter& b, float* dev, std::string& err) {
    using D = Dflash2Drafter;
    constexpr int T = strata::kernels::kWindowMaxT;
    std::printf("8 context group (three slots, up to %d rows, back to one slot)\n", T);
    D c;
    if (!c.clone_alloc(b, err) || !c.clone_bind(b, err)) return false;  // a clone of an already active clone
    check(!c.clone_alloc(b, err) && !c.clone_bind(b, err), "cannot overwrite a live clone's allocations or binding");
    err.clear();
    D extra[2];
    for (auto& d : extra)
        if (!d.clone_alloc(a, err) || !d.clone_bind(a, err)) return false;
    D* slots[] = {&a, &b, &c, &extra[0], &extra[1]};
    D refs[5];
    const int64_t start[] = {0, D::kRing - 1, (1 << 20) - D::kRing - 1, 19, 2038};
    int64_t pos[5];
    for (int s = 0; s < 5; ++s) {
        pos[s] = start[s];
        auto& d = *slots[s];
        d.reset();
        if (s == 1) d.reset();
        const auto ids = ids_of(s + 1, start[s]);
        if (!ids.empty()) d.note_rows(ids.data(), start[s], 0);
        if (!refs[s].clone_alloc(a, err) || !refs[s].clone_bind(a, err) || !refs[s].copy_state_from(d, err)) return false;
    }
    const int width = a.n_taps() * a.n_embd();
    std::vector<float> taps((size_t) T * width);
    struct Range { int slot, first, count; };
    auto round = [&](std::initializer_list<Range> ranges, bool resume) {
        D::ContextInput group[5];
        int n = 0;
        std::fill(taps.begin(), taps.end(), -7.0f);  // rejected / unrelated verifier rows
        for (auto [s, first, count] : ranges) {
            group[n++] = {slots[s], first, count, pos[s]};
            for (int r = 0; r < count; ++r) {
                const int32_t token = token_of(s + 1, pos[s] + r);
                slots[s]->note_rows(&token, 1, pos[s] + r);
                for (int i = 0; i < width; ++i)
                    taps[(size_t) (first + r) * width + i] = tap_value(s + 1, pos[s] + r, i);
            }
        }
        if (cudaMemcpy(dev, taps.data(), taps.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaStreamSynchronize(nullptr) != cudaSuccess) { err = "group tap upload"; return false; }
        if (!D::context_group(dev, group, n, err)) return false;
        for (auto [s, first, count] : ranges) {
            auto& d = *slots[s];
            auto& ref = refs[s];
            const float* src = dev + (size_t) first * width;
            const int64_t end = pos[s] + count;
            check(d.ring_hi() == end && d.can_draft_current(end) && !d.can_draft_current(end + 1) && !d.has_deferred(),
                  "each committed range is ready at its own next position with no deferred taps");
            if (!resume) {
                if (!ref.context(src, count, pos[s], err)) return false;
            } else {
                int32_t tokens[D::kDrafts], expected_tokens[D::kDrafts];
                float probs[D::kDrafts], expected_probs[D::kDrafts];
                std::vector<float> rows, expected_rows;
                if (cudaMemcpyAsync(ref.landing(), src, (size_t) count * width * sizeof(float), cudaMemcpyDeviceToDevice, ref.stream()) != cudaSuccess ||
                    !ref.draft(ref.landing(), count, pos[s], 7, expected_tokens, expected_probs, err) ||
                    !d.draft_current(end, 7, tokens, probs, err) ||
                    !d.debug_rows(rows, err) || !ref.debug_rows(expected_rows, err)) return false;
                check(std::memcmp(rows.data(), expected_rows.data(), rows.size() * sizeof(float)) == 0 &&
                      std::memcmp(tokens, expected_tokens, sizeof(tokens)) == 0 && std::memcmp(probs, expected_probs, sizeof(probs)) == 0,
                      "block-only resume matches an independent context-plus-draft graph");
            }
            pos[s] = end;
        }
        if (n > 1 && D::Pair(a, b, dev).supported()) {
            D::DraftInput inputs[5];
            int32_t tokens[5][D::kDrafts];
            float probs[5][D::kDrafts];
            int i = 0;
            for (const auto& range : ranges) {
                const int s = range.slot;
                inputs[i++] = {slots[s], pos[s], (int32_t) (pos[s] % 17 + s), tokens[s], probs[s]};
            }
            if (!D::draft_group(inputs, n, err)) return false;
            for (const auto& range : ranges) {
                const int s = range.slot;
                int32_t expected[D::kDrafts];
                float expected_probs[D::kDrafts];
                std::vector<float> rows, expected_rows;
                if (!refs[s].draft_current(pos[s], (int32_t) (pos[s] % 17 + s), expected, expected_probs, err) ||
                    !slots[s]->debug_rows(rows, err) || !refs[s].debug_rows(expected_rows, err)) return false;
                check(rows == expected_rows && !std::memcmp(tokens[s], expected, sizeof(expected)) &&
                      !std::memcmp(probs[s], expected_probs, sizeof(expected_probs)),
                      "grouped block rows, draft IDs and probabilities match the independent slot");
            }
        }
        return true;
    };
    for (int rows = T; rows >= 4; rows /= 2)
        if (!round({{2, rows - 1, 1}, {0, 1, rows - 2}, {1, 0, 1}}, false)) return false;
    if (!round({{1, 4, 2}, {2, 0, 1}, {0, 7, 1}}, true) ||
        !round({{0, 6, 1}, {2, 2, 1}}, false) ||
        !round({{0, 0, 1}, {1, 1, 1}, {2, 2, 1}, {3, 3, 1}, {4, 4, 1}}, false) ||
        !round({{4, 4, 1}, {1, 0, 2}, {0, 2, 1}, {2, 3, 1}, {3, 5, 3}}, false) ||
        !round({{1, 1, 1}, {3, 3, 2}, {2, 2, 1}, {4, 5, 1}, {0, 0, 1}}, false) ||
        !round({{2, 5, 1}}, true)) return false;

    for (int s = 0; s < 5; ++s) {
        auto& d = *slots[s];
        std::vector<float> kv, expected;
        std::vector<int64_t> tags, expected_tags;
        if (!d.debug_ring(kv, tags, err) || !refs[s].debug_ring(expected, expected_tags, err)) return false;
        check(tags == expected_tags && std::memcmp(kv.data(), expected.data(), kv.size() * sizeof(float)) == 0,
              "group preserves every slot's ring and epoch across reordered rows and wrap");
        if (!d.ring_log_on()) continue;
        const auto ids = ids_of(s + 1, start[s] + 2047);
        if (!d.context(dev, 1, start[s] + D::kRing, err)) return false;
        bool cold = true;
        d.begin_request(ids.data(), ids.size(), pos[s], &cold);
        if (!d.debug_ring(kv, tags, err)) return false;
        check(!cold && d.last_rebuilt == 1 && tags == expected_tags && slot_equal(d, kv, expected, (int) (start[s] % D::kRing)),
              "each group member rebuilds its own overwritten row from the packed log");
    }
    return true;
}
#endif

bool runtime_image_test(const char* pack, int device, float* dev, std::string& err) {
    constexpr int head_rows = 32;
    constexpr int64_t first = Dflash2Drafter::kRing2048 - 2;
    constexpr int64_t next = first + 4;  // the held taps run wraps at kRing2048
    std::vector<uint8_t> head;
    std::vector<float> taps;
    std::unique_ptr<void, decltype(&cudaFree)> head_owner(nullptr, cudaFree);
    Dflash2Drafter src, dst;
    if (!src.load(pack, device, err)) return false;
    const int hidden = src.n_embd(), kTap = src.n_taps() * hidden;
    head.resize((size_t) head_rows * (hidden / 32) * 34);
    for (size_t i = 0; i < head.size(); i += 34) {
        head[i + 1] = 0x20; // a finite nonzero f16 Q8_0 scale
        for (size_t j = 2; j < 34; ++j) head[i + j] = (uint8_t) ((i + j * 13 + i / 34) % 127);
    }
    void* head_dev = nullptr;
    if (cudaMalloc(&head_dev, head.size()) != cudaSuccess) { err = "runtime fixture head allocation"; return false; }
    head_owner.reset(head_dev);
    const auto embed = [dev, hidden](const int32_t*, int n, float* out, cudaStream_t cs) {
        for (int i = 0; i < n; ++i)
            cudaMemcpyAsync(out + (size_t) i * hidden, dev, (size_t) hidden * sizeof(float), cudaMemcpyDeviceToDevice, cs);
    };
    if (cudaMemcpyAsync(head_dev, head.data(), head.size(), cudaMemcpyHostToDevice, src.stream()) != cudaSuccess) {
        err = "runtime fixture head upload";
        return false;
    }
    if (!src.bind_raw(embed, head_dev, 8, head_rows, {}, err) ||
        !dst.clone_alloc(src, err) || !dst.clone_bind(src, err)) return false;
    src.reset();
    dst.reset();
    dst.reset();  // a different epoch and a different draft window before restore
    taps.resize((next - first + 1) * kTap);
    for (int64_t p = first; p <= next; ++p)
        for (int i = 0; i < kTap; ++i)
            taps[(size_t) (p - first) * kTap + i] = tap_value(1, p, i);
    const auto row = [&](int64_t pos) { return taps.data() + (size_t) (pos - first) * kTap; };
    if (cudaMemcpyAsync(dev, row(first), kTap * sizeof(float), cudaMemcpyHostToDevice, src.stream()) != cudaSuccess) {
        err = "runtime fixture initial taps upload";
        return false;
    }
    const auto ids = ids_of(1, first + 2047);
    src.note_rows(ids.data(), next, 0);
    if (!src.context_async(dev, 1, first, err)) return false;
    for (int64_t p = first + 1; p < next; ++p) {
        float* pending = src.defer_rows(p, 1, err);
        if (pending == nullptr) return false;
        std::memcpy(pending, row(p), kTap * sizeof(float));
    }
    Dflash2Drafter::RuntimeImage image;
    if (!src.save_runtime(image, err)) return false;   // context_async must be waited and logged here
    std::vector<float> before, actual;
    std::vector<int64_t> before_tags, actual_tags;
    if (!src.debug_ring(before, before_tags, err)) return false;

    const auto upload = [&](Dflash2Drafter& d, int64_t pos) {
        if (cudaMemcpyAsync(d.landing(), row(pos), kTap * sizeof(float), cudaMemcpyHostToDevice, d.stream()) == cudaSuccess) return true;
        err = "runtime fixture draft taps upload";
        return false;
    };
    int32_t expected_tokens[Dflash2Drafter::kDrafts], tokens[Dflash2Drafter::kDrafts];
    float expected_probs[Dflash2Drafter::kDrafts], probs[Dflash2Drafter::kDrafts];
    const auto continue_draft = [&](Dflash2Drafter& d, int32_t* tok, float* prob) {
        d.note_rows(ids.data() + next, 1, next);
        return d.catch_up(next, err) && upload(d, next) && d.draft(d.landing(), 1, next, 7, tok, prob, err);
    };
    if (!continue_draft(src, expected_tokens, expected_probs)) return false;
    std::vector<float> expected_rows, rows;
    if (!src.debug_rows(expected_rows, err)) return false;
    // Change the saved lineage's logged row on the still-live source, forcing log COW.
    if (!src.context(src.landing(), 1, first, err)) return false;

    if (!upload(dst, next) || !dst.draft_launch(dst.landing(), 1, 0, 9, err)) return false;
    Dflash2Drafter::RuntimeImage parked(std::move(image));
    check(!image, "moving a runtime image empties its old owner");
    check(!dst.restore_runtime(parked, err) && parked, "restore during a launched draft fails without consuming the image");
    err.clear();
    if (!dst.draft_finish(tokens, probs, err) || !dst.restore_runtime(parked, err)) return false;
    check(!parked, "successful restore consumes the image");
    check(dst.ring_hi() == first + 1, "restore keeps the saved ring high-water mark");
    if (!dst.debug_ring(actual, actual_tags, err)) return false;
    check(actual_tags == before_tags && std::memcmp(actual.data(), before.data(), before.size() * sizeof(float)) == 0,
          "restore preserves every K/V ring cell and every device tag");
    bool deferred_equal = dst.deferred_count() == next - first - 1 && dst.deferred_hi() == next;
    for (int64_t p = first + 1; deferred_equal && p < next; ++p)
        deferred_equal = std::memcmp(dst.deferred_row(p), row(p), kTap * sizeof(float)) == 0;
    check(deferred_equal, "restore preserves deferred taps across the host ring wrap");

    if (!continue_draft(dst, tokens, probs) || !dst.debug_rows(rows, err)) return false;
    check(std::memcmp(tokens, expected_tokens, sizeof(tokens)) == 0 &&
          std::memcmp(probs, expected_probs, sizeof(probs)) == 0 &&
          std::memcmp(rows.data(), expected_rows.data(), rows.size() * sizeof(float)) == 0,
          "first draft after restore matches the uninterrupted source's tokens, probabilities and block rows");
    if (dst.ring_log_on()) {
        bool cold = true;
        dst.begin_request(ids.data(), (int64_t) ids.size(), next + 1, &cold);
        check(!cold && dst.last_rebuilt == 0, "restored history and host tags recognize the live window without a rebuild");
        // Overwrite the original slot, then rewind. Only the saved activation log can rebuild this row.
        if (!dst.context(dst.landing(), 1, first + Dflash2Drafter::kRing, err)) return false;
        dst.begin_request(ids.data(), (int64_t) ids.size(), next + 1, &cold);
        if (!dst.debug_ring(actual, actual_tags, err)) return false;
        check(!cold && dst.last_rebuilt == 1 && actual_tags[(size_t) first] == before_tags[(size_t) first] &&
              slot_equal(dst, actual, before, (int) first), "the saved COW log rebuilds the overwritten slot with its original bytes");
    }
#if !defined(STRATA_USE_HIP)
    return pair_test(src, dst, dev, err) && group_test(src, dst, dev, err);
#else
    return true;
#endif
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::printf("usage: dflash2_ring_test PACK [device]\n"); return 2; }
    const int device = argc > 2 ? std::atoi(argv[2]) : 0;
    const bool log_off_run = std::getenv("STRATA_DF2_RING_LOG") != nullptr && std::getenv("STRATA_DF2_RING_LOG")[0] == '0';
    cudaSetDevice(device);
    std::string err;
    const int64_t P = 4227, N = 4232;   // the resumed prefix and the prompt (the agent prompt's numbers)
    float* dev = nullptr;
    std::unique_ptr<float, decltype(&cudaFree)> dev_owner(nullptr, cudaFree);
    std::printf("dflash2_ring_test%s\n", log_off_run ? " (STRATA_DF2_RING_LOG=0)" : "");

    auto fresh = [&](Dflash2Drafter& d) -> bool {
        if (!d.load(argv[1], device, err)) { std::printf("load: %s\n", err.c_str()); return false; }
        if (dev == nullptr) {
            if (cudaMalloc((void**) &dev, (size_t) 256 * d.n_taps() * d.n_embd() * sizeof(float)) != cudaSuccess) {
                std::fprintf(stderr, "tap fixture allocation failed\n");
                return false;
            }
            dev_owner.reset(dev);
        }
        return true;
    };
    std::vector<float> ref;
    std::vector<int64_t> reftags;
    {   // ---- 1 rewind
        std::printf("1 rewind (fed to %lld + 600, rewound to %lld, prompt %lld)\n", (long long) P, (long long) P, (long long) N);
        Dflash2Drafter d;
        if (!fresh(d)) return 2;
        if (!feed(d, dev, 1, 0, P, err)) { std::printf("feed: %s\n", err.c_str()); return 2; }
        if (!d.debug_ring(ref, reftags, err)) return 2;
        if (!feed(d, dev, 1, P, P + 600, err)) return 2;
        const std::vector<int32_t> ids = ids_of(1, N);
        bool cold = false;
        d.begin_request(ids.data(), N, P, &cold);
        int wt = 0;
        const int bad = count_bad(d, ref, N - 2047, P, &wt);
        std::printf("    rebuilt %lld rows in %.1f ms, missing %lld, slots wrong %d (wrong tag %d), cold %d\n", (long long) d.last_rebuilt, d.last_ms, (long long) d.last_missing, bad, wt, (int) cold);
        if (log_off_run) {
            check(d.last_rebuilt == 0, "log off: nothing is rebuilt (the pre-log behaviour)");
            check(bad > 0, "log off: the overwritten part of the window is blank (the defect this fixes)");
        } else {
            check(bad == 0, "every slot of [n - 2047, resume) holds its row, bitwise the original update's");
            check(d.last_rebuilt == (P + 600 - Dflash2Drafter::kRing) - (N - 2047), "only the overwritten slots were rebuilt (the others were already right)");
            check(!cold, "not cold");
        }
        // the ring must go on working: feed the prompt's remaining rows and a decode row, no stray tags
        if (!feed(d, dev, 1, P, N, err)) return 2;
    }
    std::printf("6 runtime image (same-pack clone)\n");
    if (!runtime_image_test(argv[1], device, dev, err)) { std::fprintf(stderr, "runtime image: %s\n", err.c_str()); return 2; }
    if (log_off_run) {
        std::printf(g_fail == 0 ? "dflash2_ring_test: ok\n" : "dflash2_ring_test: FAILED\n");
        return g_fail == 0 ? 0 : 1;
    }
    {   // ---- 2 parked
        std::printf("2 parked (A to %lld, B to 3000, A resumed at %lld)\n", (long long) P, (long long) P);
        Dflash2Drafter d;
        if (!fresh(d)) return 2;
        if (!feed(d, dev, 1, 0, P, err)) return 2;
        {   // B takes over properly: a request for B from scratch
            const std::vector<int32_t> idsB = ids_of(2, 3000);
            bool cold = false;
            d.begin_request(idsB.data(), 3000, 0, &cold);
            if (!feed(d, dev, 2, 0, 3000, err)) return 2;
        }
        const std::vector<int32_t> ids = ids_of(1, N);
        bool cold = true;
        d.begin_request(ids.data(), N, P, &cold);
        int wt = 0;
        const int bad = count_bad(d, ref, N - 2047, P, &wt);
        std::printf("    stash hits %lld, rebuilt %lld rows in %.1f ms (swap %d), slots wrong %d (wrong tag %d), stash %.1f MiB\n", (long long) d.ring_stats.stash_hits,
                    (long long) d.last_rebuilt, d.last_ms, (int) d.last_swapped, bad, wt, (double) d.ring_stash_bytes() / 1048576.0);
        check(d.ring_stats.stash_hits == 1 && d.last_swapped, "the parked lineage came back from the stash");
        check(bad == 0, "every slot of [n - 2047, resume) holds its row, bitwise the original update's");
        check(d.last_rebuilt == P - (N - 2047), "the whole window below resume was rebuilt (a new epoch)");
        check(!cold, "not cold");
    }
    {   // ---- 3 branch
        std::printf("3 branch (A to %lld, a request at %lld with other tokens, the old branch resumed at %lld)\n", (long long) (P + 700), (long long) (P - 300), (long long) P);
        Dflash2Drafter d;
        if (!fresh(d)) return 2;
        if (!feed(d, dev, 1, 0, P + 700, err)) return 2;
        // reference at P: the ring of an uninterrupted feed to P is `ref` (same lineage, same taps)
        {   // a request that shares A up to P - 300 and then goes its own way (lineage 3 after that point)
            std::vector<int32_t> ids = ids_of(1, P - 300);
            for (int64_t p = P - 300; p < P - 300 + 400; ++p) ids.push_back(token_of(3, p));
            bool cold = false;
            d.begin_request(ids.data(), (int64_t) ids.size(), P - 300, &cold);
            if (!feed(d, dev, 3, P - 300, P - 300 + 400, err)) return 2;   // (rows after the branch point: lineage 3's taps)
        }
        const std::vector<int32_t> ids = ids_of(1, N);
        bool cold = true;
        d.begin_request(ids.data(), N, P, &cold);
        int wt = 0;
        const int bad = count_bad(d, ref, N - 2047, P, &wt);
        std::printf("    stash hits %lld, rebuilt %lld rows, missing %lld, slots wrong %d (wrong tag %d)\n", (long long) d.ring_stats.stash_hits, (long long) d.last_rebuilt,
                    (long long) d.last_missing, bad, wt);
        check(d.ring_stats.stash_hits >= 1, "the old branch was kept (copy on write) and came back");
        check(bad == 0, "the old branch's rows are bitwise the original update's, not the new branch's");
        check(!cold, "not cold");
    }
    {   // ---- 5 evicted
        std::printf("5 evicted (stash budget 0)\n");
        setenv("STRATA_DF2_LOG_MIB", "0", 1);
        Dflash2Drafter d;
        if (!fresh(d)) return 2;
        unsetenv("STRATA_DF2_LOG_MIB");
        if (!feed(d, dev, 1, 0, P, err)) return 2;
        const std::vector<int32_t> idsB = ids_of(2, 3000);
        bool cold = false;
        d.begin_request(idsB.data(), 3000, 0, &cold);
        if (!feed(d, dev, 2, 0, 3000, err)) return 2;
        const std::vector<int32_t> ids = ids_of(1, N);
        cold = false;
        d.begin_request(ids.data(), N, P, &cold);
        std::printf("    stash hits %lld, rebuilt %lld, missing %lld, cold %d\n", (long long) d.ring_stats.stash_hits, (long long) d.last_rebuilt, (long long) d.last_missing, (int) cold);
        check(cold && d.last_missing > 0 && d.last_rebuilt == 0, "no log of the lineage: cold, the missing rows are reported");
    }
    std::printf(g_fail == 0 ? "dflash2_ring_test: ok\n" : "dflash2_ring_test: FAILED\n");
    return g_fail == 0 ? 0 : 1;
}
