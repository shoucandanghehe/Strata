#include "strata/core/batch_telemetry.hpp"

#include <chrono>
#include <cstdio>

int main() {
    using Sampler = strata::core::BatchWindowSampler;
    const auto t0 = Sampler::Clock::time_point{};
    Sampler disabled(false);
    if (disabled.complete(4, 2, true, t0, t0)) return 1;

    Sampler sampler(true);
    if (sampler.complete(4, 2, false, t0, t0)) return 2;
    if (sampler.complete(6, 3, false, t0 + std::chrono::milliseconds(490),
                         t0 + std::chrono::milliseconds(500))) return 3;
    const auto first = sampler.complete(8, 4, false, t0 + std::chrono::milliseconds(990),
                                        t0 + std::chrono::milliseconds(1000));
    if (!first || first->windows != 3 || first->processed_rows != 18 ||
        first->active_rows != 9 || first->elapsed_ms != 1000) return 4;
    if (sampler.complete(0, 0, true, t0, t0 + std::chrono::milliseconds(1001))) return 5;
    const auto last = sampler.complete(2, 1, true, t0 + std::chrono::milliseconds(1001),
                                       t0 + std::chrono::milliseconds(1002));
    if (!last || last->windows != 1 || last->processed_rows != 2 ||
        last->active_rows != 1 || last->elapsed_ms != 1) return 6;
    Sampler pipelined(true);
    if (pipelined.complete(4, 2, false, t0 + std::chrono::milliseconds(500),
                           t0 + std::chrono::milliseconds(900))) return 7;
    const auto overlap = pipelined.complete(4, 1, true, t0 + std::chrono::milliseconds(200),
                                            t0 + std::chrono::milliseconds(1000));
    if (!overlap || overlap->windows != 2 || overlap->processed_rows != 8 ||
        overlap->active_rows != 3 || overlap->elapsed_ms != 800) return 8;
    using StageSampler = strata::core::StageInFlightSampler;
    StageSampler stages(4, true);
    stages.launch(0, t0);
    stages.launch(1, t0 + std::chrono::milliseconds(200));
    stages.complete(0, t0 + std::chrono::milliseconds(800));
    if (stages.sample(t0 + std::chrono::milliseconds(999), false)) return 9;
    const auto first_stages = stages.sample(t0 + std::chrono::milliseconds(1000), false);
    if (!first_stages || first_stages->elapsed_us != 1000000 ||
        first_stages->in_flight_us != std::vector<int64_t>({800000, 800000, 0, 0})) return 10;
    stages.complete(1, t0 + std::chrono::milliseconds(1200));
    const auto last_stages = stages.sample(t0 + std::chrono::milliseconds(1200), true);
    if (!last_stages || last_stages->elapsed_us != 200000 ||
        last_stages->in_flight_us != std::vector<int64_t>({0, 200000, 0, 0})) return 11;
    StageSampler disabled_stages(4, false);
    disabled_stages.launch(0, t0);
    if (disabled_stages.sample(t0 + std::chrono::seconds(2), true)) return 12;

    strata::core::V3DecodeSampler v3;
    v3.complete(t0);  // prefill only
    if (v3.sample(t0, true)) return 13;
    v3.request(4, 3, false);  // three DFlash2 proposals, two accepted
    v3.request(6, 4, true);   // suffix lookup still consumes six decode rows
    v3.request(1, 1, false);  // no proposal
    v3.request(2, 1, false);  // rejected DFlash2 proposal still counts as a round
    v3.complete(t0);
    if (v3.sample(t0 + std::chrono::milliseconds(499), false)) return 14;
    const auto mixed = v3.sample(t0 + std::chrono::milliseconds(500), false);
    if (!mixed || mixed->windows != 1 || mixed->requests != 4 || mixed->rows != 13 ||
        mixed->df2_rounds != 2 || mixed->df2_proposed != 4 || mixed->df2_accepted != 2 ||
        mixed->last_requests != 4 || mixed->last_rows != 13) return 15;
    v3.request(3, 3, false);
    v3.complete(t0 + std::chrono::milliseconds(510));
    v3.complete(t0 + std::chrono::milliseconds(520));  // prefill must not replace the latest decode width
    const auto final = v3.sample(t0 + std::chrono::milliseconds(530), true);
    if (!final || final->windows != 2 || final->requests != 5 || final->rows != 16 ||
        final->df2_rounds != 3 || final->df2_proposed != 6 || final->df2_accepted != 4 ||
        final->last_requests != 1 || final->last_rows != 3) return 16;
    if (v3.sample(t0 + std::chrono::seconds(2), true)) return 17;
    std::puts("batch telemetry sampler: OK");
    return 0;
}
