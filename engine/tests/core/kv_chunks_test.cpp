// CPU-only checks of KV pool ownership, COW plans, and the host mapping read by the DMA movers.
#include "strata/core/kv_chunks.hpp"
#include "strata/kernels/kv_stream.hpp"

#include <cstdio>
#include <random>
#include <set>
#include <vector>

using strata::core::KvChunkMap;
using strata::kernels::KvHostPools;

namespace {

int failures = 0;
#define CHECK(cond)                                                                                  \
    do {                                                                                             \
        if (!(cond)) {                                                                               \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                     \
            ++failures;                                                                              \
        }                                                                                            \
    } while (0)

std::vector<int32_t> table_of(const KvChunkMap& m, KvChunkMap::Lane l) {
    return std::vector<int32_t>(m.table(l), m.table(l) + m.logical(l));
}

void chunk_map_basics() {
    KvChunkMap m;
    CHECK(!m.active());
    m.init(8);
    CHECK(m.active() && m.free_chunks() == 8 && m.trash() == 8);
    const auto a = m.add_lane(4), b = m.add_lane(4), c = m.add_lane(6);
    CHECK(table_of(m, a) == std::vector<int32_t>(4, 8));
    CHECK(m.held(a) == 0);

    bool changed = false;
    CHECK(m.reserve(a, 3, &changed) && changed);
    CHECK((table_of(m, a) == std::vector<int32_t>{0, 1, 2, 8}));   // the lowest chunks first
    CHECK(m.held(a) == 3 && m.free_chunks() == 5);
    const uint64_t v = m.version();
    CHECK(m.reserve(a, 2, &changed) && !changed && m.version() == v);   // already held: nothing changes
    CHECK(m.reserve(a, 3, &changed) && !changed);

    CHECK(m.reserve(b, 2, &changed) && changed);
    CHECK((table_of(m, b) == std::vector<int32_t>{3, 4, 8, 8}));

    // not enough free chunks: false and nothing changed (not even partly)
    const auto before_c = table_of(m, c);
    const int64_t free_before = m.free_chunks();
    const uint64_t ver_before = m.version();
    CHECK(!m.reserve(c, 6, &changed) && !changed);   // needs 6, 3 are free
    CHECK(table_of(m, c) == before_c && m.held(c) == 0 && m.free_chunks() == free_before && m.version() == ver_before);
    CHECK(m.reserve(c, 3) && m.free_chunks() == 0);
    CHECK(!m.reserve(b, 3));                                   // the pool is empty

    // a request past the table is clamped to it
    KvChunkMap n;
    n.init(10);
    const auto d = n.add_lane(3);
    CHECK(n.reserve(d, 99) && n.held(d) == 3 && n.free_chunks() == 7);

    // shrink gives the tail back (the table's entries past it name the trash chunk again)
    CHECK(m.shrink(a, 1));
    CHECK((table_of(m, a) == std::vector<int32_t>{0, 8, 8, 8}));
    CHECK(m.held(a) == 1 && m.free_chunks() == 2);
    CHECK(!m.shrink(a, 1) && !m.shrink(a, 5));   // nothing to give back
    CHECK(m.reserve(b, 4));                      // b takes what a gave back (chunks 1 and 2)
    CHECK((table_of(m, b) == std::vector<int32_t>{3, 4, 1, 2}));
    CHECK(m.shrink(b, 0) && m.held(b) == 0 && table_of(m, b) == std::vector<int32_t>(4, 8) && m.free_chunks() == 4);
    CHECK(m.reserve(a, 2) && m.held(a) == 2 && m.free_chunks() == 3);
    CHECK(table_of(m, a)[0] == 0 && table_of(m, a)[1] >= 1 && table_of(m, a)[1] <= 4);   // one of b's

    // swap: tables and held counts exchange, the buffers stay where they are
    const int32_t* pa = m.table(a);
    const int32_t* pc = m.table(c);
    CHECK(!m.swap(a, a));
    CHECK(!m.swap(a, c));   // different logical sizes
    const auto e = m.add_lane(4);
    CHECK(m.reserve(e, 1));
    const auto ta = table_of(m, a), te = table_of(m, e);
    const int64_t ha = m.held(a), he = m.held(e);
    CHECK(m.swap(a, e));
    CHECK(table_of(m, a) == te && table_of(m, e) == ta && m.held(a) == he && m.held(e) == ha);
    CHECK(m.table(a) == pa && m.table(c) == pc);   // pointers the kernels hold are still valid
}

// Tiny byte backing models the caller's physical copy-before-publish obligation.
// Ownership, allocation, rewind and COW decisions all use the production map.
void shared_prefix_branches() {
    KvChunkMap m;
    m.init(24);
    const auto source = m.add_lane(8);
    CHECK(m.reserve(source, 4));
    std::vector<std::vector<uint8_t>> backing(24, std::vector<uint8_t>(4, 0));
    for (int c = 0; c < 4; ++c)
        for (int b = 0; b < 4; ++b) backing[m.table(source)[c]][b] = uint8_t(c * 4 + b);
    auto prefix = m.retain(source, 3);
    CHECK(prefix && (prefix->chunks() == std::vector<int32_t>{0, 1, 2}));
    std::vector<KvChunkMap::Copy> copies;
    auto apply = [&] {
        for (const auto& copy : copies) backing[copy.second] = backing[copy.first];
    };
    auto read = [&](KvChunkMap::Lane lane, int count) {
        std::vector<uint8_t> bytes;
        for (int c = 0; c < count; ++c) {
            const auto& chunk = backing[m.table(lane)[c]];
            bytes.insert(bytes.end(), chunk.begin(), chunk.end());
        }
        return bytes;
    };
    auto write = [&](KvChunkMap::Lane lane, int first, int end, uint8_t value) {
        for (int p = first; p < end; ++p) backing[m.table(lane)[p / 4]][p % 4] = value;
    };
    std::vector<KvChunkMap::Lane> branches;
    std::vector<const int32_t*> addresses;
    std::vector<std::vector<uint8_t>> expected;
    std::set<int32_t> tails{m.table(source)[3]};
    for (int i = 0; i < 4; ++i) {
        const auto lane = m.add_lane(8);
        branches.push_back(lane);
        addresses.push_back(m.table(lane));
        bool changed = false;
        CHECK(m.share(lane, *prefix, 3, 4, copies, &changed) && changed && copies.empty());
        for (int c = 0; c < 3; ++c) CHECK(m.table(lane)[c] == prefix->chunks()[c]);
        CHECK(tails.insert(m.table(lane)[3]).second && m.owners(m.table(lane)[3]) == 1);
        write(lane, 12, 16, uint8_t(80 + i));
        expected.push_back({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
                            uint8_t(80 + i), uint8_t(80 + i), uint8_t(80 + i), uint8_t(80 + i)});
        CHECK(read(lane, 4) == expected.back());
    }
    CHECK(m.owners(prefix->chunks()[0]) == 6); // source, four branches, one cache Prefix

    // Rewind across two chunk boundaries, then rewrite inside a still-shared chunk.
    const auto rewind = branches[0];
    CHECK(m.shrink(rewind, 2));
    bool changed = false;
    CHECK(m.prepare_write(rewind, 1, 4, copies, &changed) && changed);
    CHECK(copies.size() == 1);
    if (copies.size() == 1) {
        CHECK(copies[0].first == prefix->chunks()[1]);
        CHECK(copies[0].second == m.table(rewind)[1]);
    }
    apply();
    write(rewind, 6, 16, 91);
    CHECK((read(rewind, 4) == std::vector<uint8_t>{0, 1, 2, 3, 4, 5, 91, 91, 91, 91, 91, 91, 91, 91, 91, 91}));

    // Speculative verification reserves and privatizes the ENTIRE candidate window,
    // not merely the accepted token's chunk; rejected writes must not reach siblings.
    const auto speculative = branches[1];
    CHECK(m.prepare_write(speculative, 2, 7, copies, &changed) && changed);
    CHECK(copies.size() == 1);
    if (copies.size() == 1) CHECK(copies[0].first == prefix->chunks()[2]);
    apply();
    write(speculative, 11, 28, 92);
    CHECK((read(speculative, 3) == std::vector<uint8_t>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 92}));
    CHECK(m.shrink(speculative, 3)); // reject the later candidate chunks
    for (int i = 2; i < 4; ++i) CHECK(read(branches[i], 4) == expected[i]);
    CHECK((read(source, 4) == std::vector<uint8_t>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}));
    for (size_t i = 0; i < branches.size(); ++i) CHECK(m.table(branches[i]) == addresses[i]);

    // Sequential lane deletion leaves the immutable cache owner as the final owner.
    CHECK(m.shrink(source, 0));
    for (const auto lane : branches) {
        CHECK(m.shrink(lane, 0));
        for (auto c : prefix->chunks()) CHECK(m.owners(c) >= 1);
    }
    CHECK(m.references() == 3 && m.free_chunks() == 21);
    prefix.reset(); // cache eviction
    CHECK(m.references() == 0 && m.free_chunks() == 24);
}

void shared_prefix_exhaustion_atomicity() {
    KvChunkMap m;
    m.init(5);
    const auto source = m.add_lane(4), a = m.add_lane(4), b = m.add_lane(4), hog = m.add_lane(4);
    CHECK(m.reserve(source, 2));
    auto prefix = m.retain(source, 2);
    std::vector<KvChunkMap::Copy> copies;
    CHECK(m.share(a, *prefix, 2, 3, copies));
    CHECK(m.share(b, *prefix, 2, 3, copies));
    CHECK(m.reserve(hog, 1) && m.free_chunks() == 0);
    const std::vector<KvChunkMap::Lane> lanes{source, a, b, hog};
    std::vector<std::vector<int32_t>> tables;
    std::vector<int64_t> held, owners;
    std::vector<const int32_t*> addresses;
    for (auto lane : lanes) {
        tables.push_back(table_of(m, lane));
        held.push_back(m.held(lane));
        addresses.push_back(m.table(lane));
    }
    for (int c = 0; c < 5; ++c) owners.push_back(m.owners(c));
    const auto version = m.version();
    const auto refs = m.references();
    auto unchanged = [&] {
        CHECK(m.version() == version && m.references() == refs && m.free_chunks() == 0);
        for (size_t i = 0; i < lanes.size(); ++i)
            CHECK(table_of(m, lanes[i]) == tables[i] && m.held(lanes[i]) == held[i] && m.table(lanes[i]) == addresses[i]);
        for (int c = 0; c < 5; ++c) CHECK(m.owners(c) == owners[c]);
    };
    bool changed = true;
    copies.emplace_back(99, 99);
    CHECK(!m.prepare_write(a, 0, 4, copies, &changed) && !changed && copies.empty());
    unchanged();
    changed = true;
    copies.emplace_back(99, 99);
    CHECK(!m.share(a, *prefix, 1, 4, copies, &changed) && !changed && copies.empty());
    unchanged();
    const auto empty = m.add_lane(4);
    changed = true;
    CHECK(!m.share(empty, *prefix, 2, 4, copies, &changed) && !changed && copies.empty());
    CHECK(m.held(empty) == 0 && table_of(m, empty) == std::vector<int32_t>(4, m.trash()));
    unchanged();
}

void shared_suffix_copies() {
    KvChunkMap m;
    m.init(6);
    const auto source = m.add_lane(3), branch = m.add_lane(3);
    CHECK(m.reserve(source, 3));
    auto prefix = m.retain(source, 3);
    std::vector<std::vector<uint8_t>> backing(6);
    backing[prefix->chunks()[0]] = {1, 2};
    backing[prefix->chunks()[1]] = {3, 4};
    backing[prefix->chunks()[2]] = {5, 6};
    std::vector<KvChunkMap::Copy> copies;
    CHECK(m.share(branch, *prefix, 3, 3, copies) && copies.empty());
    CHECK(m.share(branch, *prefix, 1, 3, copies));
    CHECK(copies.size() == 2);
    for (const auto& copy : copies) {
        CHECK(copy.first != copy.second);
        backing[copy.second] = backing[copy.first];
    }
    CHECK(m.table(branch)[0] == prefix->chunks()[0]);
    CHECK(m.table(branch)[1] != prefix->chunks()[1] && m.table(branch)[2] != prefix->chunks()[2]);
    CHECK((backing[m.table(branch)[1]] == std::vector<uint8_t>{3, 4}));
    CHECK((backing[m.table(branch)[2]] == std::vector<uint8_t>{5, 6}));
    backing[m.table(branch)[1]][0] = 99;
    CHECK((backing[m.table(source)[1]] == std::vector<uint8_t>{3, 4}));
}

void physical_generations() {
    KvChunkMap m;
    m.init(2);
    auto source = m.add_lane(2), branch = m.add_lane(2);
    CHECK(m.reserve(source, 1) && m.reserve(branch, 1));
    const int src = m.table(source)[0], dst = m.table(branch)[0];
    auto prefix = m.retain(source, 1);
    auto generation = [&](int chunk) { return m.generations()[chunk]; };
    CHECK(generation(src) == 1 && generation(dst) == 1 && generation(m.trash()) == 0);
    std::vector<KvChunkMap::Copy> copies;
    // Replacing the old first chunk immediately recycles its ID as the new tail.
    CHECK(m.can_share(branch, *prefix, 1, 2) && generation(dst) == 1);
    CHECK(m.share(branch, *prefix, 1, 2, copies));
    CHECK(m.table(branch)[1] == dst && generation(dst) == 2 && generation(src) == 1);
    CHECK(!m.prepare_write(branch, 0, 1, copies) && generation(src) == 1 && generation(dst) == 2);
    KvChunkMap::Reservation parked;
    CHECK(m.park(branch, parked) && m.bind(parked, branch));
    CHECK(generation(src) == 1 && generation(dst) == 2);
    CHECK(m.shrink(branch, 1) && m.prepare_write(branch, 0, 1, copies));
    CHECK(m.table(branch)[0] == dst && generation(dst) == 3 && generation(src) == 1);
    CHECK(m.shrink(source, 0) && !m.reserve(parked, 1));
    prefix.reset();
    CHECK(m.reserve(parked, 1) && m.chunks(parked).front() == src && generation(src) == 2);
}

void shared_group_reclaimability() {
    KvChunkMap m;
    m.init(4);
    const auto a = m.add_lane(2), b = m.add_lane(2);
    CHECK(m.reserve(a, 2));
    auto prefix = m.retain(a, 2);
    std::vector<KvChunkMap::Copy> copies;
    CHECK(m.share(b, *prefix, 2, 2, copies));
    CHECK(m.reclaimable({a, b}) == 0); // cache owner prevents reclamation
    prefix.reset();
    CHECK(m.reclaimable({a}) == 0 && m.reclaimable({b}) == 0);
    CHECK(m.reclaimable({a, b}) == 2 && m.reclaimable({a, a, b}) == 2);
    CHECK(m.shrink(a, 0) && m.free_chunks() == 2);
    CHECK(m.reclaimable({b}) == 2);
    CHECK(m.shrink(b, 0) && m.free_chunks() == 4 && m.references() == 0);
}

void reserve_after_spilling_the_donor_tail() {
    KvChunkMap m;
    m.init(6);
    const auto a = m.add_lane(5), next = m.add_lane(5), active = m.add_lane(5);
    CHECK(m.reserve(a, 4));
    auto original = m.retain(a, 4);
    auto another_layer = m.retain(a, 4);
    const auto reusable = original->first(2);
    const int32_t active_block = original->chunks()[2];
    std::vector<KvChunkMap::Copy> copies;
    CHECK(m.share(active, *original, 3, 3, copies) && m.shrink(a, 0));
    CHECK(!m.share(next, *original, 2, 5, copies));  // only two free blocks for three private blocks
    CHECK(!m.can_share(next, *reusable, 2, 5, {}, {original.get()})); // the other layer holds the tail
    CHECK(m.can_share(next, *reusable, 2, 5, {}, {original.get(), another_layer.get()}));
    CHECK(m.held(next) == 0 && m.free_chunks() == 2); // preflight, before the old branch is written
    original.reset();
    another_layer.reset();
    CHECK(m.share(next, *reusable, 2, 5, copies) && copies.empty() && m.free_chunks() == 0);
    CHECK(m.table(next)[0] == reusable->chunks()[0] && m.table(next)[1] == reusable->chunks()[1]);
    for (int i = 2; i < 5; ++i) CHECK(m.table(next)[i] != active_block && m.owners(m.table(next)[i]) == 1);
    CHECK(m.table(active)[2] == active_block && m.owners(active_block) == 1);
}

void shared_donor_write_need() {
    KvChunkMap m;
    m.init(1);
    const auto target = m.add_lane(1), donor = m.add_lane(1), other = m.add_lane(1);
    CHECK(m.reserve(target, 1));
    auto prefix = m.retain(target, 1);
    std::vector<KvChunkMap::Copy> copies;
    CHECK(m.share(donor, *prefix, 1, 1, copies));
    CHECK(m.share(other, *prefix, 1, 1, copies));
    prefix.reset();
    const auto version = m.version();
    const auto target_table = table_of(m, target);
    CHECK(m.free_chunks() == 0 && m.owners(target_table[0]) == 3);
    CHECK(m.write_need(target, 0, 1) == 1);
    CHECK(m.write_need(target, 0, 1, {donor}) == 1);
    // Repeating one donor must not pretend that the third owner's reference vanished.
    CHECK(m.write_need(target, 0, 1, {donor, donor}) == 1);
    CHECK(m.write_need(target, 0, 1, {donor, other}) == 0);
    CHECK(m.write_need(target, 0, 1, {donor, other, donor, other}) == 0);
    CHECK(m.reclaimable({donor, other}) == 0);
    CHECK(m.version() == version && m.references() == 3 && table_of(m, target) == target_table);

    CHECK(m.shrink(other, 0));
    CHECK(m.free_chunks() == 0 && m.reclaimable({donor}) == 0);
    CHECK(m.write_need(target, 0, 1) == 1 && m.write_need(target, 0, 1, {donor}) == 0);
    CHECK(m.write_need(target, 0, 1, {donor, donor}) == 0);
    bool changed = true;
    CHECK(!m.prepare_write(target, 0, 1, copies, &changed) && !changed && copies.empty());
    CHECK(m.shrink(donor, 0) && m.free_chunks() == 0);
    CHECK(m.write_need(target, 0, 1) == 0);
    CHECK(m.prepare_write(target, 0, 1, copies, &changed) && !changed && copies.empty());
    CHECK(table_of(m, target) == target_table && m.owners(target_table[0]) == 1);
}

// every chunk is free or held by exactly one lane, and what a lane does not hold names the trash chunk
void chunk_map_invariants(const KvChunkMap& m, const std::vector<KvChunkMap::Lane>& lanes) {
    std::multiset<int32_t> seen;
    int64_t held = 0;
    for (const auto l : lanes) {
        held += m.held(l);
        for (int64_t i = 0; i < m.logical(l); ++i) {
            const int32_t c = m.table(l)[i];
            if (i < m.held(l)) {
                CHECK(c >= 0 && c < m.n_chunks());
                seen.insert(c);
            } else {
                CHECK(c == m.trash());
            }
        }
    }
    CHECK(held + m.free_chunks() == m.n_chunks());
    for (int32_t c = 0; c < (int32_t) m.n_chunks(); ++c) CHECK(seen.count(c) <= 1);
    CHECK((int64_t) seen.size() == held);
}

void chunk_map_random_walk() {
    std::mt19937 rng(1011);
    for (int round = 0; round < 20; ++round) {
        KvChunkMap m;
        m.init(1 + (int64_t) (rng() % 40));
        std::vector<KvChunkMap::Lane> lanes;
        const int n_lanes = 2 + (int) (rng() % 5);
        for (int i = 0; i < n_lanes; ++i) lanes.push_back(m.add_lane(8));
        for (int step = 0; step < 400; ++step) {
            const auto l = lanes[rng() % lanes.size()];
            switch (rng() % 4) {
            case 0: {
                const int64_t before_free = m.free_chunks(), held = m.held(l);
                const int64_t need = (int64_t) (rng() % 10);
                const int64_t want = std::min<int64_t>(std::max(need, held), 8);
                const bool ok = m.reserve(l, need);
                CHECK(ok == (want - held <= before_free));
                if (!ok) CHECK(m.held(l) == held && m.free_chunks() == before_free);
                break;
            }
            case 1: m.shrink(l, (int64_t) (rng() % 9)); break;
            case 2: m.swap(l, lanes[rng() % lanes.size()]); break;
            default: m.shrink(l, 0); break;
            }
            chunk_map_invariants(m, lanes);
        }
    }
}

void detached_prefix_relocation() {
    KvChunkMap m;
    m.init(5);
    const auto a = m.add_lane(3), b = m.add_lane(4);
    const int32_t* const a_table = m.table(a);
    const int32_t* const b_table = m.table(b);
    CHECK(m.reserve(a, 2));
    auto prefix = m.retain(a, 2);
    CHECK(prefix && (prefix->chunks() == std::vector<int32_t>{0, 1}));
    CHECK(m.reclaimable(a) == 0);
    CHECK(m.shrink(a, 0)); // the cache is now the sole prefix owner
    CHECK(m.shared_chunks() == 0 && m.free_chunks() == 3);

    KvChunkMap::Reservation first, second;
    std::vector<KvChunkMap::Copy> copies;
    CHECK(m.share(first, *prefix, 2, 3, copies) && copies.empty() && m.free_chunks() == 2);
    CHECK(m.share(second, *prefix, 2, 4, copies) && copies.empty() && m.free_chunks() == 0);
    CHECK(m.shared_chunks() == 2); // three owners each, plus three exclusive suffix chunks
    CHECK(m.reclaimable(first) == 1 && m.reclaimable(second) == 2);
    CHECK(m.reclaimable({}, {}, {&first, &second, &second}) == 3);

    const auto exhausted = m.version();
    CHECK(!m.share(first, *prefix, 2, 4, copies) && copies.empty());
    CHECK(m.version() == exhausted && m.chunks(first).size() == 3);
    CHECK(!m.bind(second, a) && m.chunks(second).size() == 4 && m.held(a) == 0);
    CHECK(m.bind(first, b) && m.chunks(first).empty());
    CHECK((table_of(m, b) == std::vector<int32_t>{0, 1, 2, 5}));
    CHECK(m.park(b, first) && m.held(b) == 0 && m.free_chunks() == 0);
    CHECK((table_of(m, b) == std::vector<int32_t>{5, 5, 5, 5}));
    CHECK(m.bind(first, a) && m.bind(second, b));
    CHECK((table_of(m, a) == std::vector<int32_t>{0, 1, 2}));
    CHECK((table_of(m, b) == std::vector<int32_t>{0, 1, 3, 4}));
    CHECK(m.table(a) == a_table && m.table(b) == b_table && m.references() == 9);

    // The layers reattach their cached image to the same table. The full reservation is already ready.
    const auto restored = m.version();
    bool changed = true;
    CHECK(m.share(b, *prefix, 2, 4, copies, &changed) && !changed && copies.empty());
    CHECK(m.held(b) == 4 && m.version() == restored);
    CHECK(m.park(a, first) && m.reclaimable({b}, {}, {&first}) == 3);
    prefix.reset();
    CHECK(m.shared_chunks() == 2); // one detached request and one attached lane
    CHECK(m.reclaimable(b) == 2 && m.reclaimable(first) == 1);
    CHECK(m.reclaimable({b, b}, {}, {&first, &first}) == 5);

    // Only the unrelated private suffix becomes available; the running branch still owns its prefix.
    m.release(first);
    CHECK(m.free_chunks() == 1 && m.reclaimable(b) == 4);
    CHECK(m.shared_chunks() == 0);
    auto reused = m.retain(b, 2);
    CHECK(reused && m.share(first, *reused, 2, 3, copies) && copies.empty() && m.free_chunks() == 0);
    CHECK(m.bind(first, a) && (table_of(m, a) == std::vector<int32_t>{0, 1, 2}));
    m.shrink(a, 0);
    m.shrink(b, 0);
    CHECK(m.references() == 2 && m.free_chunks() == 3);
    reused.reset();
    CHECK(m.references() == 0 && m.free_chunks() == 5);
}

void detached_ownership_lifecycle() {
    KvChunkMap m, foreign;
    m.init(2);
    foreign.init(1);
    const auto lane = m.add_lane(2);
    const auto foreign_lane = foreign.add_lane(2);
    KvChunkMap::Reservation r;
    {
        KvChunkMap::Reservation old;
        CHECK(m.reserve(old, 1) && m.reserve(r, 1));
        CHECK(!foreign.bind(old, foreign_lane) && !foreign.reserve(old, 1));
        foreign.release(old);
        CHECK(m.chunks(old).size() == 1 && m.free_chunks() == 0);
        old = std::move(r);
        CHECK(m.chunks(r).empty() && m.free_chunks() == 1);
        CHECK(m.bind(old, lane) && m.table(lane)[0] == 1);
        CHECK(m.park(lane, old) && m.held(lane) == 0 && m.free_chunks() == 1);
    } // releases the moved reservation
    CHECK(m.free_chunks() == 2 && m.references() == 0);
}

void host_pools_mapping() {
    const std::vector<int32_t> table = {5, 2, 7};
    KvHostPools h;
    h.chunk_host = table.data();
    h.chunk_shift = 2;   // 4 blocks per chunk
    CHECK(h.block_host(0) == 20 && h.block_host(3) == 23 && h.block_host(4) == 8 && h.block_host(6) == 10 &&
          h.block_host(11) == 31);
    CHECK(h.contiguous(0, 100) == 4 && h.contiguous(1, 100) == 3 && h.contiguous(3, 100) == 1 &&
          h.contiguous(4, 2) == 2 && h.contiguous(5, 100) == 3);
    const KvHostPools identity;   // no table: the identity layout, one piece
    CHECK(identity.block_host(77) == 77 && identity.contiguous(3, 9) == 9);
}

}  // namespace

int main() {
    chunk_map_basics();
    chunk_map_random_walk();
    shared_prefix_branches();
    shared_prefix_exhaustion_atomicity();
    shared_group_reclaimability();
    reserve_after_spilling_the_donor_tail();
    shared_suffix_copies();
    physical_generations();
    shared_donor_write_need();
    host_pools_mapping();
    detached_prefix_relocation();
    detached_ownership_lifecycle();
    if (failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    std::puts("kv_chunks_test: ok");
    return 0;
}
