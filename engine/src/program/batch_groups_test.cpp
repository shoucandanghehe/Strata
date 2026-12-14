// src/program/batch_groups_test.cpp - how many pipelined slot groups --batch runs with (header-only, CPU).
//
//   1. `auto` picks the most groups, at most one per stage, that divide the slots;
//   2. a layer split with --batch >= 2 and no --batch-groups means `auto` (0.1.41);
//   3. --batch-mtp (or --adapt-async 1) turns that default into one group, and says which feature did it;
//      with STRATA_PIPED_MTP and one slot per group, --batch-mtp keeps the pipeline and drafts in it;
//   4. a number or `auto` given explicitly is honoured, with or without those features;
//   5. no layer split: the number given (1) stays;
//   6. STRATA_PIPE_ADAPT_EVERY: off unless a positive number; a round is due after N group windows, never with the tier
//      off, beside --adapt-async, while a prompt is read or while the last round's copies are in flight;
//   7. STRATA_PIPE_ADAPT_EVERY=auto: starts at kPipeAdaptStart; a round that moved nearly all it may halves the
//      interval, one that moved little doubles it, both within kPipeAdaptMin..kPipeAdaptMax.
#include "strata/program/batch_groups.hpp"
#include "strata/program/continuous_batch.hpp"
#include "strata/core/batch_rows.hpp"
#include "strata/core/serve_stop_bound.hpp"

#include <cstdio>

namespace bg = strata::program::batch_groups;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-78s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
bg::Input in(int batch, int stages) {
    bg::Input i;
    i.batch = batch;
    i.later_stages = stages;
    return i;
}
}  // namespace

int main() {
    std::printf("batch_groups_test\n");
    {
        using namespace strata::program;
        ContinuousBatch packed;
        packed.policy = PrefillPolicy::Packed;
        std::vector<BSlot> lanes(9);
        for (auto& r : lanes) {
            r.active = r.rd_on = true;
            r.rd.resize(8193);
            r.rd_at = 1;
        }
        auto group = packed.pack(lanes, 2048, 16);
        check(group.prompt_rows == 2048 && group.reads.size() == 1 &&
              group.reads[0].lane == 0 && group.reads[0].rows == 2048,
              "concentrate a pure prefill chunk on one of nine long readers");
        lanes.resize(9 + 3);
        for (auto& r : lanes) r.active = true;
        group = packed.pack(lanes, 2048, 16);
        check(group.decode.size() == 3 && packed.verify_limit(group, 2048, 16, 16) == 16,
              "three decoders can verify thirteen drafts alongside packed readers");
        packed.fit_verifier(group, 2048, 16);
        check(group.prompt_rows == 2032 && group.reads.size() == 1 &&
              group.reads[0].lane == 0 && group.reads[0].rows == 2032,
              "sixteen decode rows leave 2032 prompt rows for the first reader");
        packed.consumed(0, 2032, 959);
        lanes[0].p += 2032;
        lanes[0].rd_at += 2032;
        lanes[1].rd.resize(18);   // 17 body rows; the verifier samples the last token
        lanes[2].add_cut(9);
        lanes[3].add_cut(2006);   // the provisional budget spills 13 rows onto lane 4
        group = packed.pack(lanes, 2048, 16);
        check(group.reads.size() == 4 && group.reads[3].rows == 13,
              "reserve the maximum footprint before draft selection");
        packed.fit_verifier(group, 2048, 16);
        check(group.prompt_rows == 2032 && group.reads.size() == 3 &&
              group.reads[0].lane == 1 && group.reads[0].rows == 17 &&
              group.reads[1].lane == 2 && group.reads[1].rows == 9 &&
              group.reads[2].lane == 3 && group.reads[2].rows == 2006,
              "rotate past the long reader and spill across a short prompt and a checkpoint");
        group = packed.pack(lanes, 4, 16);
        check(group.prompt_rows == 1 && group.reads.size() == 1 && group.reads[0].rows == 1,
              "one free row still makes progress without emitting zero-length segments");
    }
    {
        using namespace strata::program;
        ContinuousBatch plan;
        check(plan.window_rows(1, 64, 8) == 8 && plan.window_rows(2, 64, 8) == 8,
              "light traffic keeps the single-stream draft budget");
        for (int width : {16, 32, 64})
            check(plan.window_rows(width, 64, 8) == width,
                  "independent requests expand the window past the draft budget");
        check(plan.window_rows(16, 8, 8) == 8 && plan.window_rows(3, 32, 16) == 16,
              "the verifier cap bounds busy turns and extra rows remain available under light load");
        plan.chunk_text = true;
        plan.short_read = 64;
        std::vector<BSlot> lanes(2);
        for (auto& s : lanes) {
            s.active = s.rd_on = s.checkpoint = true;
            s.rd.assign(8193, 7);
            s.rd_n = (int64_t) s.rd.size();
            s.rd_at = 1;
        }
        auto& a = lanes[0];
        auto& b = lanes[1];
        check(a.common_body(b) == 8192, "same prompt leaves each reader a private final row");
        b.rd[7000] = 3;
        check(a.common_body(b) == 7000, "publish only through the first divergent token");
        a.imgs = {{5050, 1}};
        b.imgs = {{5050, 2}};
        check(a.common_body(b) == 5050, "matching placeholder tokens stop at the first changed image");
        a.cvec = false;
        check(a.common_body(b) == 0, "steering modes cannot share a producer");
        a.cvec = true;
        b.stop = true;
        check(a.common_body(b) == 0, "cancelled readers cannot acquire followers");
        b.stop = false;
        a.pin = 128;
        a.plan_cuts(42, -1, 0, 3);
        a.add_cut(128);
        check(a.next_rd_cut() == 128 && a.rd_cuts.size() == 2 && plan.rows(lanes, 0, 512) == 128,
              "a pin that is also a requested fork is reached exactly once");
        plan.consumed(0, 128, 32);
        check(plan.reader(lanes) == 1 && plan.rows(lanes, 1, 512) == 512, "rotate bulk reads at full width");
        a.rd_on = false;
        plan.verified(32, false);   // the last prompt row sampled the first token
        const auto competing = plan.rows(lanes, 1, 512);
        check(competing == 128 && competing * 0.25 <= 32, "a useful slice fits a measured verifier window");
        plan.consumed(1, competing, 32);
        plan.verified(10, true);
        check(plan.rows(lanes, 1, 512) == 0, "one fast decode turn has not repaid the previous slice");
        plan.verified(10, true);
        plan.verified(10, true);
        check(plan.rows(lanes, 1, 512) == 0, "decode time accumulates across turns");
        plan.verified(10, true);
        check(plan.rows(lanes, 1, 512) == 64, "fast decode still leaves the bulk reader a useful slice");
        b.add_cut(8);
        check(plan.rows(lanes, 1, 512) == 8, "a nearby checkpoint still cuts a mixed slice");
        plan.consumed(1, 8, 48);
        b.rd_cuts.clear();
        plan.verified(48, true);
        check(plan.rows(lanes, 1, 512) == 128, "a short cut does not replace the measured bulk rate");
        b.add_cut(100);
        check(plan.rows(lanes, 1, 512) == 100, "a cut inside the time budget needs only one launch");
        b.rd_cuts.clear();
        plan.consumed(1, 128, 48);
        plan.verified(10, true);
        a.active = false;
        check(plan.rows(lanes, 1, 512) == 512, "last reader recovers full chunk size");
        a.active = a.rd_on = true;
        a.rd_at = a.rd.size();
        a.rd_cuts.clear();
        b.rd_at = b.rd.size() - 127;
        check(plan.finish_readers(lanes, 512) && plan.rows(lanes, 1, 512) == 127,
              "two short prompts finish together before the first verifier turn");
        a.rd_on = false;
        plan.verified(10, false);
        check(!plan.finish_readers(lanes, 512) && plan.rows(lanes, 1, 512) == 64,
              "a running decoder keeps its turn while the other slot finishes its read");
        a.active = false;
        b.rd_at = b.rd.size() - 1;
        check(!plan.bulk(b), "a short text tail can join verifier rows");
        b.vision = std::make_unique<SlotVision>();
        check(plan.bulk(b) && plan.rows(lanes, 1, 512) == 1, "the last embedding row stays in prefill");
        // Three readers compete with one decoder. A fixed per-slice cost used to pin
        // subsequent calls to eight rows until that decoder finished.
        ContinuousBatch mixed;
        mixed.chunk_text = true;
        mixed.short_read = 64;
        std::vector<BSlot> requests(4);
        requests[0].active = true;
        for (size_t i = 1; i < requests.size(); ++i) {
            auto& r = requests[i];
            r.active = r.rd_on = true;
            r.rd.resize(513);
            r.rd_at = 1;
        }
        int slices = 0;
        bool fair = true;
        for (int turn = 0; turn < 160; ++turn) {
            const auto lane = mixed.reader(requests);
            if (lane == requests.size()) break;
            const auto count = mixed.rows(requests, lane, 512);
            if (count) {
                fair &= lane == 1 + (size_t) slices % 3 && count >= 64 && count <= requests[lane].body_rows();
                requests[lane].rd_at += count;
                requests[lane].p += count;
                mixed.consumed(lane, count, 48 + count * 0.3);
                ++slices;
            }
            mixed.verified(10, true);
        }
        check(fair && mixed.reader(requests) == requests.size() && slices == 21,
              "a sustained fast decoder and three readers progress in bounded rotating slices");
        ContinuousBatch coalesced;
        coalesced.chunk_text = true;
        coalesced.short_read = 64;
        coalesced.pack_ms = 192;
        for (auto& s : requests) {
            s.active = s.rd_on = true;
            s.p = 0;
            s.rd_at = 1;
            s.rd.resize(2049);
        }
        auto group = coalesced.pack(requests, 2048, 16);
        check(group.reads.size() == 4 && group.prompt_rows == 2048 && group.decode.empty() &&
              std::all_of(group.reads.begin(), group.reads.end(), [](auto r) { return r.rows == 512; }),
              "four readers share one full prompt budget");
        requests[0].rd_on = false;
        requests[1].p = 4096;
        requests[1].add_cut(4105);
        group = coalesced.pack(requests, 2048, 16);
        check(group.decode == std::vector<size_t>{0} && group.reads.size() == 3 && group.reads[0].rows == 9 &&
              group.prompt_rows == 192 && group.reads[1].rows + group.reads[2].rows == 183,
              "reserve a real decode input and redistribute a checkpoint-limited reader's share");
        coalesced.consumed(1, group.prompt_rows, 96);
        coalesced.verified(32, true);
        check(coalesced.pack(requests, 2048, 16).reads.empty(), "a costly mixed pass yields to regular decoding");
        coalesced.verified(192, true);
        group = coalesced.pack(requests, 2048, 16);
        check(group.prompt_rows == 384 && group.reads.front().lane == 2, "the next mixed pass grows to fit measured decode time");
        coalesced.consumed(2, group.prompt_rows, 576);
        coalesced.verified(576, true);
        group = coalesced.pack(requests, 2048, 16);
        check(group.prompt_rows == 128, "a slow pass shrinks the shared budget even when all readers are still active");
        group = coalesced.pack(requests, 5, 16);
        check(group.prompt_rows == 4 && std::all_of(group.reads.begin(), group.reads.end(), [](auto r) { return r.rows > 0; }),
              "a non-divisible small budget still assigns each selected lane at least one row");
        const auto now = BSlot::Clock::now();
        requests[0].last_output = now - std::chrono::milliseconds(152);
        check(coalesced.pack(requests, 2048, 16, now).prompt_rows == 64,
              "time already spent waiting reduces the next mixed read");
        coalesced.measured(3, 1, 3, 10);
        coalesced.measured(3, 2, 6, 15);
        coalesced.measured(3, 3, 7, 20);
        check(coalesced.decode_depth(3, 3, 0) == 2 && coalesced.decode_depth(3, 3, 180) == 1,
              "choose accepted outputs per millisecond within the remaining wait budget");
        coalesced.measured(3, 2, 3, 20);
        check(coalesced.decode_depth(3, 3, 0) == 3 && coalesced.decode_depth(3, 1, 0) == 1,
              "rejections change the best window without exceeding a request's remaining output");
        requests[2].stop = true;
        check(coalesced.pack(requests, 2048, 16).reads.empty(), "process cancellation before collecting segment pointers");
        requests[2].stop = false;
        requests[2].rd_at = requests[2].rd.size();
        check(coalesced.pack(requests, 2048, 16).reads.empty(), "the verifier samples a final prompt row separately");
        check(backed_extent(77 + 64, 4096, 1048576) == 4096 &&
              backed_extent(4090 + 64, 4096, 1048576) == 8192 &&
              backed_extent(9999 + 64, 4096, 10000) == 10000,
              "back actual writes, grow before a crossing window, cap the final chunk at context");
    }
    {
        using namespace strata::program;
        ContinuousBatch full;
        full.policy = PrefillPolicy::Full;
        full.chunk_text = true;
        full.short_read = 64;
        std::vector<BSlot> lanes(9);
        const auto now = BSlot::Clock::now();
        for (size_t b = 0; b < lanes.size(); ++b) {
            auto& r = lanes[b];
            r.active = true;
            r.last_output = now - std::chrono::milliseconds(959);
            if (b < 3) continue;
            r.rd_on = true;
            r.rd.resize(8193);
            r.rd_at = 1;
        }
        bool sustained = true;
        for (int turn = 0; turn < 22; ++turn) {
            auto group = full.pack(lanes, 2048, 16, now);
            if (group.reads.size() != 6 || group.decode.size() != 3 ||
                full.verify_limit(group, 2048, 16, 16) != 16) {
                sustained = false;
                break;
            }
            full.fit_verifier(group, 2048, 16);
            sustained &= group.prompt_rows == 2032 && group.reads.front().lane == 3 + (size_t) turn % 6;
            for (const auto& part : group.reads) {
                auto& r = lanes[part.lane];
                sustained &= (part.rows == 338 || part.rows == 339) && part.rows <= r.body_rows();
                r.p += part.rows;
                r.rd_at += part.rows;
            }
            full.consumed(group.reads.front().lane, group.prompt_rows, 959);
        }
        check(sustained, "22 slow mixed windows share 2032 prompt rows without a pure decode repayment");
        lanes[3].add_cut(lanes[3].p + 9);
        auto group = full.pack(lanes, 2048, 16, now);
        full.fit_verifier(group, 2048, 7);
        check(group.prompt_rows == 2041 && std::any_of(group.reads.begin(), group.reads.end(),
              [](auto r) { return r.lane == 3 && r.rows == 9; }),
              "unused speculative rows return to readers without crossing a checkpoint");
        group = full.pack(lanes, 10, 16);
        check(full.verify_limit(group, 10, 16, 16) == 4 && full.verify_limit(group, 10, 16, 1) == 3,
              "a tiny tap budget still protects every selected reader and generating base");
        check(full.pack(lanes, 8, 16).reads.empty() && full.pack(lanes, 2048, 2).reads.empty() &&
              full.rows(lanes, 4, 512) == 512 && !full.finish_readers(lanes, 512),
              "oversubscribed windows fall back to a read followed by a rotating verifier turn");
        lanes[3].stop = true;
        check(full.pack(lanes, 2048, 16).reads.empty() && !full.rows(lanes, 4, 512),
              "cancelled readers yield immediately to the verifier");
        lanes[3].stop = false;
        lanes[3].rd_at = lanes[3].rd.size();
        check(full.pack(lanes, 2048, 16).reads.empty() && !full.rows(lanes, 4, 512),
              "ready tails sample before the next long read");
        for (auto& r : lanes) r.rd_on = false;
        check(full.reader(lanes) == lanes.size() && full.pack(lanes, 2048, 16).reads.empty(),
              "an empty prompt backlog resumes ordinary decoding");
    }
    check(bg::disable_default_self_commit("1", nullptr) && !bg::disable_default_self_commit("1", "1") &&
          !bg::disable_default_self_commit("1", "0") && !bg::disable_default_self_commit("0", nullptr),
          "pipeline request respects explicit self-commit");
    check(bg::mtp_fallback_rows(16, 2, 8, 16) == 16 && bg::mtp_fallback_rows(32, 2, 8, 16) == 16 &&
          bg::mtp_fallback_rows(4, 1, 8, 16) == 8, "fallback verifier capacity");
    int rows[16]; int64_t pos[16] = {};
    for (int i = 0; i < 16; ++i) rows[i] = i;
    const int fallback = bg::mtp_fallback_rows(16, 2, 8, 16);
    check(!strata::core::batch_rows_error(rows, 16, pos, 16, fallback, 0, true, 16) &&
          !strata::core::batch_rows_error(rows + 8, 8, pos, 16, fallback, 8, true, 16),
          "fallback verifier and handoff accept admissions and the second group");
    check(bg::wide_batch_rows(true, 8, 4, 16) == 16, "wide DF2: four slots can use all 16 rows");
    check(bg::wide_batch_rows(false, 8, 4, 16) == 8, "wide native MTP retains its prior reservation");
    check(bg::wide_batch_rows(true, 8, 4, 8) == 8, "narrow build stays at eight rows");
    for (int slot = 0; slot < 4; ++slot)
        check(bg::row_share(12, 4, slot) == 3, "T16 DF2: four slots share twelve spare rows equally");
    check(bg::row_share(0, 0, 0) == 0, "DF2 handles no active slots");
    check(bg::row_share(3, 2, 0) == 2 && bg::row_share(3, 2, 1) == 1, "odd spare row stays with the first slot");
    check(bg::df2_draft_limit(7, 1, 100, 100, 99) == 1, "DF2 cannot consume proposals its configured drafter did not make");
    check(bg::df2_draft_limit(7, 15, 100, 100, 99) == 7, "wide suffix window cannot extend DF2 past its block");
    check(bg::df2_draft_limit(7, 7, 2, 100, 99) == 2, "DF2 respects remaining output");
    check(bg::df2_draft_limit(7, 7, 100, 1, 99) == 1, "DF2 respects remaining context");
    check(bg::df2_draft_limit(7, 7, 100, 100, 0) == 0, "DF2 respects explicit cap");
    {
        const int32_t draft[] = {1, 2, 3, 4, 5, 6, 7};
        const float strong[] = {.9f, .9f, .9f, .9f, .9f, .9f, .9f};
        const float weak[] = {.75f, .75f, .75f, .75f, .75f, .75f, .75f};
        bg::Df2Chain pair[] = {{draft, weak, 7}, {draft, strong, 7}};
        bg::allocate_df2_rows(pair, 8, 0.35, {});
        // The six best prefixes are .90, .81, .75, .729, .6561 and .59049.
        check(pair[0].extra == 1 && pair[1].extra == 5,
              "DF2 shifts two rows by cumulative gain, not equal shares or per-token probability");
        bg::allocate_df2_rows(pair, 5, 0.35, {});
        check(pair[0].extra == 1 && pair[1].extra == 2, "a smaller retry recomputes the split from the same drafts");

        const int64_t eos[] = {9, 3};
        const float half[] = {.5f, .5f, .5f};
        bg::Df2Chain cuts[] = {{draft, strong, 7}, {draft + 3, half, 3}};
        bg::allocate_df2_rows(cuts, 8, 0.25, eos);
        check(cuts[0].extra == 2 && cuts[1].extra == 2,
              "DF2 stops before EOS and below (not at) the confidence floor, leaving spare rows unused");

        const auto hold = strata::core::slot_hold_from(12, 42, true);
        const int limit = bg::df2_draft_limit(7, 7, strata::core::slot_cap(100, hold) - 10 - 1, 100, 99);
        bg::Df2Chain capped[] = {{draft, strong, limit}, {nullptr, nullptr, 0}, {draft, weak, 7}};
        bg::allocate_df2_rows(capped, 8, 0.0, {});
        check(capped[0].extra == 1 && capped[1].extra == 0 && capped[2].extra == 4,
              "DF2 retains base rows for a held and an unavailable chain, reallocating the balance");

        bg::Df2Chain full[] = {{draft, weak, 7}, {draft, strong, 7}, {draft, weak, 7}};
        bg::allocate_df2_rows(full, 3, 0.0, {});
        check(full[0].extra == 0 && full[1].extra == 0 && full[2].extra == 0,
              "DF2 leaves a full window for base rows");
        bg::allocate_df2_rows(full, 4, 0.0, {});
        check(full[0].extra == 0 && full[1].extra == 1 && full[2].extra == 0,
              "DF2 awards the sole spare row to the strongest chain, even outside its former share");
    }
    check(bg::auto_groups(0, 4) == 1, "auto: no layer split, one group");
    check(bg::auto_groups(1, 2) == 2 && bg::auto_groups(1, 4) == 2 && bg::auto_groups(1, 3) == 1,
          "auto: two GPUs, 2 groups when the slots divide by 2");
    check(bg::auto_groups(3, 8) == 4 && bg::auto_groups(3, 6) == 3 && bg::auto_groups(3, 2) == 2,
          "auto: at most one group per GPU, and a divisor of the slots");

    {   // the 0.1.41 default
        const auto r = bg::resolve(in(2, 1));
        check(r.groups == 2 && r.from_auto && r.serial == bg::Serial::None, "layer split, --batch 2, nothing given: 2 groups");
    }
    {
        const auto r = bg::resolve(in(1, 1));
        check(r.groups == 1 && !r.from_auto, "--batch 1: no default");
    }
    {
        const auto r = bg::resolve(in(2, 0));
        check(r.groups == 1 && !r.from_auto, "no layer split: one group");
    }

    {   // the production shape: parallel 2 on a 2-GPU split with --batch-mtp
        bg::Input i = in(2, 1);
        i.batch_mtp = true;
        auto r = bg::resolve(i);
        check(r.groups == 2 && r.from_auto && r.serial == bg::Serial::None && r.mtp_dropped,
              "--batch-mtp, nothing given: the pipeline wins, --batch-mtp is dropped");
        i.mtp_serial = true;
        r = bg::resolve(i);
        check(r.groups == 1 && r.from_auto && r.serial == bg::Serial::BatchMtp && r.would_be == 2 && !r.mtp_dropped,
              "STRATA_BATCH_MTP_SERIAL: one group, because of --batch-mtp");
        check(bg::serial_what(r.serial)[0] == '-', "the reason names the feature");
    }
    {   // STRATA_PIPED_MTP: the pipelined groups draft too, with any number of slots per group
        bg::Input i = in(4, 3);
        i.batch_mtp = true;
        i.mtp_piped = true;
        auto r = bg::resolve(i);
        check(r.groups == 4 && r.mtp_piped && !r.mtp_dropped && r.serial == bg::Serial::None,
              "STRATA_PIPED_MTP, 4 slots on 4 GPUs: 4 groups of 1 slot, and the drafts stay");
        i.batch = 8;   // two slots per group: the group's window carries both slots' rows, each with its own drafts
        r = bg::resolve(i);
        check(r.groups == 4 && r.mtp_piped && !r.mtp_dropped && r.serial == bg::Serial::None,
              "STRATA_PIPED_MTP, 8 slots on 4 GPUs: 4 groups of 2 slots, and the drafts stay");
        i.batch = 4;
        i.mtp_serial = true;   // asked for the serial windows: those win
        r = bg::resolve(i);
        check(r.groups == 1 && !r.mtp_piped && r.serial == bg::Serial::BatchMtp,
              "STRATA_PIPED_MTP with STRATA_BATCH_MTP_SERIAL: one serial group");
        i.mtp_serial = false;
        i.batch_mtp = false;
        r = bg::resolve(i);
        check(r.groups == 4 && !r.mtp_piped && !r.mtp_dropped, "STRATA_PIPED_MTP without --batch-mtp: nothing to draft");
        i.batch_mtp = true;
        i.set = true;
        i.given = 1;   // one group: the serial windows, where --batch-mtp's own drafts run
        r = bg::resolve(i);
        check(r.groups == 1 && !r.mtp_piped && !r.mtp_dropped, "STRATA_PIPED_MTP, --batch-groups 1: the serial path, --batch-mtp runs there");
    }
    {   // 0.1.49.2 port: --batch-groups given EXPLICITLY (a number or `auto`) must not silently
        // drop the drafts: the operator asked for those groups, and one slot per group still drafts.
        bg::Input i = in(4, 3);
        i.batch_mtp = true;
        i.mtp_piped = true;
        i.set = true;
        i.auto_given = true;   // --batch-groups auto
        i.given = 4;
        auto r = bg::resolve(i);
        check(r.groups == 4 && r.mtp_piped && !r.mtp_dropped && r.serial == bg::Serial::None,
              "STRATA_PIPED_MTP, --batch-groups auto given: 4 groups of 1 slot, and the drafts stay");
        i.auto_given = false;  // --batch-groups 4
        r = bg::resolve(i);
        check(r.groups == 4 && r.mtp_piped && !r.mtp_dropped && r.serial == bg::Serial::None,
              "STRATA_PIPED_MTP, --batch-groups 4 given: 4 groups of 1 slot, and the drafts stay");
        i.given = 2;           // two slots per group: the group's window carries both slots' rows
        r = bg::resolve(i);
        check(r.groups == 2 && r.mtp_piped && !r.mtp_dropped,
              "STRATA_PIPED_MTP, --batch-groups 2 given: 2 groups of 2 slots, and the drafts stay");
    }
    {   // 0.2.7: two NVIDIA cards pipeline by default; the serial default is opt-in (STRATA_BATCH_GROUPS_NV_SERIAL=1, STRATA_DEFAULTS=026)
        check(!bg::nv_serial_wanted(nullptr, false), "NV_SERIAL unset: the pipeline");
        check(!bg::nv_serial_wanted("", false), "NV_SERIAL empty: the pipeline");
        check(!bg::nv_serial_wanted("0", false), "NV_SERIAL=0: the pipeline");
        check(bg::nv_serial_wanted("1", false), "NV_SERIAL=1: serial");
        check(bg::nv_serial_wanted("yes", false), "NV_SERIAL=yes: serial");
        check(bg::nv_serial_wanted(nullptr, true), "STRATA_DEFAULTS=026: serial (v0.2.6's behaviour)");
        check(!bg::nv_serial_wanted("0", true), "an explicit NV_SERIAL=0 wins over STRATA_DEFAULTS=026");
        check(bg::nv_serial_wanted("", true), "NV_SERIAL empty and STRATA_DEFAULTS=026: serial");
        bg::Input i = in(4, 1);
        i.nv_serial_faster = bg::nv_serial_wanted(nullptr, false);
        auto r = bg::resolve(i);
        check(r.groups == 2 && r.serial == bg::Serial::None, "2 cards, 4 slots, nothing given: 2 pipelined groups, whatever the residency");
    }
    {   // STRATA_PIPED_MTP unset: nothing changes, whatever --batch-mtp and the groups say
        bg::Input i = in(4, 1);
        i.batch_mtp = true;
        auto r = bg::resolve(i);
        check(r.groups == 2 && !r.mtp_piped && r.mtp_dropped && r.serial == bg::Serial::None,
              "unset, --batch-mtp, nothing given: the pipeline wins, the drafts are dropped (as before)");
        i.set = true;
        i.given = 2;
        r = bg::resolve(i);
        check(r.groups == 2 && !r.mtp_piped && !r.mtp_dropped, "unset, --batch-mtp, --batch-groups 2: not 'dropped' here (as before)");
        i.given = 1;
        r = bg::resolve(i);
        check(r.groups == 1 && !r.mtp_piped && !r.mtp_dropped, "unset, --batch-mtp, --batch-groups 1: serial windows keep the drafts");
        i.set = false;
        i.mtp_serial = true;
        r = bg::resolve(i);
        check(r.groups == 1 && !r.mtp_piped && !r.mtp_dropped && r.serial == bg::Serial::BatchMtp,
              "unset, STRATA_BATCH_MTP_SERIAL: one serial group (as before)");
    }
    {
        bg::Input i = in(2, 1);
        i.adapt_async = true;
        const auto r = bg::resolve(i);
        check(r.groups == 1 && r.serial == bg::Serial::AdaptAsync, "--adapt-async 1, nothing given: one group");
    }
    {
        bg::Input i = in(2, 1);
        i.batch_mtp = true;
        i.adapt_async = true;
        check(bg::resolve(i).serial == bg::Serial::AdaptAsync, "both: --adapt-async 1 still gives one group");
        i.mtp_serial = true;
        check(bg::resolve(i).serial == bg::Serial::BatchMtp, "both with STRATA_BATCH_MTP_SERIAL: --batch-mtp is named");
    }
    {   // nothing to give way: the slots do not divide, so auto is one group anyway and there is nothing to say
        bg::Input i = in(3, 1);
        i.batch_mtp = true;
        const auto r = bg::resolve(i);
        check(r.groups == 1 && r.serial == bg::Serial::None && r.would_be == 1, "auto would be 1 group anyway: no reason");
    }
    {   // PROPOSED NVIDIA default: two cards, nothing given: serial windows (measured +12..16% on 2x A4000)
        bg::Input i = in(4, 1);
        i.nv_serial_faster = true;
        auto r = bg::resolve(i);
        check(r.groups == 1 && r.from_auto && r.serial == bg::Serial::TwoCardsSerialFaster && r.would_be == 2,
              "nv_serial_faster, 2 cards, 4 slots, nothing given: one group, named");
        check(bg::serial_what(r.serial)[0] == 's', "the reason names the measurement");
        check(bg::resolve(in(4, 1)).groups == 2, "flag off: the pipeline default stays");
        i = in(8, 1); i.nv_serial_faster = true;   // measured too: +15%
        check(bg::resolve(i).groups == 1, "8 slots (measured +15%): serial too");
        i = in(4, 3); i.nv_serial_faster = true;
        check(bg::resolve(i).groups == 4, "4 cards (not measured): the pipeline stays");
        i = in(4, 1); i.nv_serial_faster = true; i.batch_mtp = true;
        check(bg::resolve(i).groups == 2 && bg::resolve(i).mtp_dropped, "with --batch-mtp the 0.1.43.1 rule is unchanged");
        i = in(4, 1); i.nv_serial_faster = true; i.set = true; i.auto_given = true;
        check(bg::resolve(i).groups == 2, "--batch-groups auto given: the pipeline");
        i.auto_given = false; i.given = 2;
        check(bg::resolve(i).groups == 2, "--batch-groups 2 given: 2");
    }
    {   // explicit values are honoured
        bg::Input i = in(4, 1);
        i.set = true;
        i.given = 2;
        i.batch_mtp = true;
        i.adapt_async = true;
        const auto r = bg::resolve(i);
        check(r.groups == 2 && !r.from_auto && r.serial == bg::Serial::None, "--batch-groups 2 with --batch-mtp: 2");
        i.given = 1;
        check(bg::resolve(i).groups == 1, "--batch-groups 1: 1 (the opt-out)");
        i.given = 4;   // not checked here: generate.cpp refuses what does not divide
        check(bg::resolve(i).groups == 4, "--batch-groups 4 is returned as given");
    }
    {
        bg::Input i = in(2, 1);
        i.set = true;
        i.auto_given = true;
        i.batch_mtp = true;
        const auto r = bg::resolve(i);
        check(r.groups == 2 && r.from_auto && r.serial == bg::Serial::None,
              "--batch-groups auto with --batch-mtp: auto asked for the pipeline, 2 groups");
    }
    {
        bg::Input i = in(2, 0);
        i.set = true;
        i.given = 2;
        check(bg::resolve(i).groups == 2, "an explicit number without a split is returned (the engine warns)");
    }

    // STRATA_PIPE_ADAPT_EVERY
    check(bg::pipe_adapt_every(nullptr) == 0 && bg::pipe_adapt_every("") == 0 && bg::pipe_adapt_every("0") == 0,
          "pipe adapt: unset, empty or 0 is off");
    check(bg::pipe_adapt_every("-5") == 0 && bg::pipe_adapt_every("off") == 0, "pipe adapt: negative or not a number is off");
    check(bg::pipe_adapt_every("128") == 128 && bg::pipe_adapt_every("1") == 1, "pipe adapt: a positive number is the interval");
    {
        bg::PipeAdapt p;
        p.every = 128;
        p.tier_on = true;
        p.windows = 127;
        check(!bg::pipe_adapt_due(p), "pipe adapt: not before N group windows");
        p.windows = 128;
        check(bg::pipe_adapt_due(p), "pipe adapt: due after N group windows");
        p.last = 128;
        p.windows = 200;
        check(!bg::pipe_adapt_due(p), "pipe adapt: counted again from the last round");
        p.windows = 256;
        check(bg::pipe_adapt_due(p), "pipe adapt: due N windows after the last round");
        bg::PipeAdapt q = p;
        q.every = 0;
        check(!bg::pipe_adapt_due(q), "pipe adapt: never when off");
        q = p;
        q.tier_on = false;
        check(!bg::pipe_adapt_due(q), "pipe adapt: never with the adaptive tier off");
        q = p;
        q.async_tier = true;
        check(!bg::pipe_adapt_due(q), "pipe adapt: never beside --adapt-async 1");
        q = p;
        q.prompt_read = true;
        check(!bg::pipe_adapt_due(q), "pipe adapt: never while a prompt is read beside the slots");
        q = p;
        q.swaps_pending = true;
        check(!bg::pipe_adapt_due(q), "pipe adapt: never while the last round's copies are in flight");
    }

    // STRATA_PIPE_ADAPT_EVERY=auto
    check(bg::pipe_adapt_auto("auto") && !bg::pipe_adapt_auto("64") && !bg::pipe_adapt_auto(nullptr) && !bg::pipe_adapt_auto(""),
          "pipe adapt auto: only the word auto");
    check(bg::pipe_adapt_every("auto") == bg::kPipeAdaptStart, "pipe adapt auto: starts at its first interval");
    check(bg::pipe_adapt_next(128, 96, 96) == 64 && bg::pipe_adapt_next(128, 72, 96) == 64,
          "pipe adapt auto: a round that moved three quarters of its swaps halves the interval");
    check(bg::pipe_adapt_next(64, 24, 96) == 128 && bg::pipe_adapt_next(64, 0, 96) == 128,
          "pipe adapt auto: a round that moved a quarter or less doubles it");
    check(bg::pipe_adapt_next(64, 48, 96) == 64 && bg::pipe_adapt_next(64, 71, 96) == 64 && bg::pipe_adapt_next(64, 25, 96) == 64,
          "pipe adapt auto: in between it stays");
    check(bg::pipe_adapt_next(bg::kPipeAdaptMin, 96, 96) == bg::kPipeAdaptMin &&
          bg::pipe_adapt_next(bg::kPipeAdaptMax, 0, 96) == bg::kPipeAdaptMax, "pipe adapt auto: within its bounds");
    check(bg::pipe_adapt_next(0, 96, 96) == 0 && bg::pipe_adapt_next(32, 96, 0) == 32,
          "pipe adapt auto: nothing to adjust when the rounds or the swaps are off");

    // STRATA_SLOT_READ_WIDE / STRATA_SLOT_READ_AHEAD (#5866, #5868): off unless set, and only beside what they build on
    check(!bg::switch_on(nullptr) && !bg::switch_on("") && !bg::switch_on("0") && bg::switch_on("1") && bg::switch_on("2"),
          "slot read switches: unset, empty and 0 are off");
    check(!bg::slot_read_wide_on(nullptr, nullptr) && !bg::slot_read_wide_on("1", nullptr) && !bg::slot_read_wide_on(nullptr, "1") &&
          !bg::slot_read_wide_on("0", "1") && !bg::slot_read_wide_on("1", "0") && bg::slot_read_wide_on("1", "1"),
          "slot read wide: only with the slot read and its own switch");
    check(!bg::slot_read_ahead_on("1", "1", nullptr) && !bg::slot_read_ahead_on("1", nullptr, "1") && !bg::slot_read_ahead_on(nullptr, "1", "1") &&
          !bg::slot_read_ahead_on("1", "1", "0") && bg::slot_read_ahead_on("1", "1", "1"),
          "slot read ahead: only with the slot read, the wide read and its own switch");

    std::printf("%s\n", g_fail == 0 ? "batch_groups_test: all passed" : "batch_groups_test: FAILED");
    return g_fail == 0 ? 0 : 1;
}
