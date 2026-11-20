#include "jetson_visdrone/preparation_pacer.hpp"

#include <atomic>
#include <future>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace jetson_visdrone;

namespace {
constexpr std::int64_t base = 1000000000;
constexpr std::int64_t ms = 1000000;

void require(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}

struct Clock {
    std::atomic<std::int64_t> value{base};
    std::atomic<bool> announced{false};
    std::promise<void> first_read;

    std::int64_t read() {
        // This notification happens while the pacer holds its mutex. The
        // test's following sampled/cancel call can proceed only once the wait
        // releases that mutex; no clock-read count or scheduler sleep is used.
        if (!announced.exchange(true))
            first_read.set_value();
        return value.load();
    }
};

struct Result {
    std::int64_t deadline = 0, target = 0;
    bool observed = false;
    AdmissionDecision decision;
};

Result await(std::future<Result> &future, PreparationPacer &pacer) {
    if (future.wait_for(std::chrono::seconds(1)) != std::future_status::ready) {
        pacer.cancel();
        throw std::runtime_error("Admission wait did not terminate");
    }
    return future.get();
}

enum class Action { Sample, Empty, Timeout, EarlyFinish, Cancel, EndSampling };

Result exercise(std::int64_t offset, Action action, bool before_baseline = false) {
    Clock clock;
    if (before_baseline)
        clock.value = base - 10 * ms;
    PreparationPacer pacer(true, 200 * ms, 6 * ms, [&] { return clock.read(); });
    pacer.alignSampling(base + offset, 15, 10, true);
    pacer.beginInference(base - 174 * ms); // F=base+26 ms, P=20 ms, original D=base.
    auto future = std::async(std::launch::async, [&] {
        Result result;
        result.deadline = pacer.wait(&result.target, &result.observed, &result.decision);
        return result;
    });
    clock.first_read.get_future().wait();

    if (action == Action::Sample || action == Action::Empty) {
        clock.value = base + offset + 200000;
        pacer.sampled(base + offset, clock.value, action == Action::Sample ? 15 : 0);
    } else if (action == Action::Timeout) {
        clock.value = base + 5 * ms;
        pacer.sampled(base - 1); // Notify without claiming the target was processed.
    } else if (action == Action::EarlyFinish) {
        pacer.finishInference(base + ms);
    } else if (action == Action::Cancel) {
        pacer.cancel();
    } else {
        pacer.finishSampling();
    }
    return await(future, pacer);
}

void opportunitiesAndWakeups() {
    for (const auto offset : {3500000LL, 4500000LL}) {
        const auto result = exercise(offset, Action::Sample);
        require(result.deadline == base && result.target == base + offset && result.observed,
                "New 3-4.5 ms opportunity was not admitted");
        const auto &d = result.decision;
        require(d.inference_start_ns == base - 174 * ms && d.predicted_finish_ns == base + 26 * ms,
                "Prediction did not identify the current inference");
        require(d.estimated_prepare_ns == 20 * ms && d.sampler_jitter_ns == ms / 2 && d.guard_ns == ms,
                "Initial preparation/jitter/guard contract changed");
        require(d.wait_limit_ns == base + 5 * ms && d.observed_sample_ns == base + offset + 200000 &&
                    d.observed_mask == 15 && std::string(d.wait_outcome) == "sampled",
                "Actual sample/limit was not recorded");
    }

    const auto empty = exercise(4 * ms, Action::Empty);
    require(empty.observed && empty.decision.observed_mask == 0 &&
                std::string(empty.decision.wait_outcome) == "sampled_empty",
            "Empty sampling tick was treated as a frame update or waited for another tick");

    for (const auto action : {Action::Timeout, Action::EarlyFinish, Action::Cancel, Action::EndSampling}) {
        const auto result = exercise(4 * ms, action);
        const char *expected = action == Action::Timeout ? "timeout"
                               : action == Action::EarlyFinish ? "inference_finished"
                               : action == Action::Cancel ? "cancelled" : "sampling_finished";
        require(result.target == base + 4 * ms && !result.observed &&
                    std::string(result.decision.wait_outcome) == expected,
                "Bounded wait did not record its actual exit reason");
        // Early completion updates the predictor for a later admission only.
        require(result.decision.predicted_finish_ns == base + 26 * ms && result.decision.guard_ns == ms,
                "A future completion retroactively changed the admission prediction");
    }

    const auto eos = exercise(4 * ms, Action::EndSampling, true);
    require(eos.target == 0 && std::string(eos.decision.wait_outcome) == "sampling_finished",
            "Sampling EOS did not release the original deadline wait");
}

void completedObservationsAndGuards() {
    // A newly completed slow preparation raises the error envelope before the
    // next decision; the ordinary EWMA remains the original 7/8 update.
    PreparationPacer slow(true, 200 * ms, 6 * ms, [] { return base; });
    slow.alignSampling(base + 4 * ms, 15, 10, true);
    slow.prepared(27 * ms);
    slow.beginInference(base - 173125000);
    AdmissionDecision decision;
    require(slow.wait(nullptr, nullptr, &decision) == base && decision.guard_ns == 7 * ms &&
                decision.estimated_prepare_ns == 20875000 &&
                std::string(decision.wait_outcome) == "guard_rejected",
            "A guard consuming the full margin was not rejected");

    // The guard combines the two separate risks: slower preparation and an
    // earlier inference completion. Neither is learned before it completes.
    PreparationPacer combined(true, 200 * ms, 6 * ms, [] { return base; });
    combined.alignSampling(base + 4 * ms, 15, 10, true);
    combined.beginInference(base - 1000 * ms);
    combined.finishInference(base - 802 * ms); // 198 ms observed, 2 ms early.
    combined.prepared(22 * ms);               // 2 ms slower than the prior P.
    combined.beginInference(base - 173500000);
    require(combined.wait(nullptr, nullptr, &decision) == base && decision.guard_ns == 4 * ms &&
                decision.estimated_prepare_ns == 20250000 &&
                decision.predicted_finish_ns == base + 26250000 &&
                std::string(decision.wait_outcome) == "no_fit",
            "Combined completed prediction errors did not constrain admission");
    combined.finishInference(base + 26250000);
    combined.prepared(20250000);
    combined.beginInference(base - 173500000);
    combined.wait(nullptr, nullptr, &decision);
    require(decision.guard_ns == 3500000,
            "Error envelopes did not decay by 7/8 on subsequent completed observations");

    PreparationPacer jitter(true, 200 * ms, 6 * ms, [] { return base; });
    jitter.alignSampling(base + 4 * ms, 15, 10, true);
    jitter.sampled(base - 100 * ms, base - 100 * ms + 1200000, 15);
    jitter.beginInference(base - 174 * ms);
    jitter.wait(nullptr, nullptr, &decision);
    require(decision.sampler_jitter_ns == 1200000 && std::string(decision.wait_outcome) == "no_fit",
            "Past sampler lateness was ignored");

    PreparationPacer outside(true, 200 * ms, 6 * ms, [] { return base; });
    outside.alignSampling(base + 4500001, 15, 10, true);
    outside.beginInference(base - 174 * ms);
    outside.wait(nullptr, nullptr, &decision);
    require(std::string(decision.wait_outcome) == "no_fit",
            "Admission borrowed beyond the five-millisecond limit");
}

void idleAndLegacy() {
    PreparationPacer idle(true, 200 * ms, 6 * ms, [] { return base; });
    idle.alignSampling(base + 4 * ms, 15, 10, true);
    AdmissionDecision decision;
    decision.predicted_finish_ns = 123;
    decision.observed_mask = 15;
    require(idle.wait(nullptr, nullptr, &decision) == 0 && decision.predicted_finish_ns == 0 &&
                decision.inference_start_ns == 0 && decision.estimated_prepare_ns == 0 &&
                decision.sampler_jitter_ns == 0 && decision.guard_ns == 0 &&
                decision.wait_limit_ns == 0 && decision.observed_sample_ns == 0 &&
                decision.observed_mask == 0 && std::string(decision.wait_outcome) == "idle",
            "Idle admission retained a stale prediction");

    unsigned reads = 0;
    PreparationPacer legacy(true, 200 * ms, 6 * ms, [&] { ++reads; return base; });
    legacy.alignSampling(base + 3500000, 15, 10); // Legacy limit still rejects this tick.
    legacy.beginInference(base - 174 * ms);
    std::int64_t target = 99;
    bool observed = true;
    require(legacy.wait(&target, &observed, &decision) == base && target == 0 && !observed && reads == 1,
            "Legacy policy clock reads or waiting behavior changed");
    require(decision.predicted_finish_ns == base + 26 * ms && decision.estimated_prepare_ns == 20 * ms &&
                decision.guard_ns == 2 * ms && decision.sampler_jitter_ns == ms &&
                decision.wait_limit_ns == base + 4 * ms,
            "Legacy prediction snapshot is incomplete");
}
} // namespace

int main() {
    try {
        opportunitiesAndWakeups();
        completedObservationsAndGuards();
        idleAndLegacy();
        std::cout << "PASS: new sampling opportunities, completed-only prediction guards, empty sample, "
                     "timeout, early completion, cancellation, EOS, idle and legacy behavior\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
