#pragma once

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>

namespace jetson_visdrone {

// Prediction fields snapshot information available at admission. The observed
// sample fields describe the eventual wakeup, without rewriting that prediction.
struct AdmissionDecision {
    std::int64_t inference_start_ns = 0;
    std::int64_t predicted_finish_ns = 0;
    std::int64_t estimated_prepare_ns = 0;
    std::int64_t sampler_jitter_ns = 0;
    std::int64_t guard_ns = 0;
    std::int64_t wait_limit_ns = 0;
    std::int64_t observed_sample_ns = 0;
    unsigned observed_mask = 0;
    const char *wait_outcome = "idle";
};

// Delay admission, not a batch that has already been selected. During the wait,
// the independent sampler can replace pending candidates with fresher frames.
// This changes scheduling only: input leases, sampling and TTLs remain unchanged.
class PreparationPacer {
  public:
    PreparationPacer(bool enabled, std::int64_t inference_ns, std::int64_t margin_ns,
                     std::function<std::int64_t()> clock)
        : enabled_(enabled), inference_ns_(inference_ns), margin_ns_(margin_ns),
          clock_(std::move(clock)) {}

    // Configure before starting workers. Borrow at most 4 ms of the existing
    // margin, retaining 2 ms; allow 1 ms for the independent sampler to wake.
    // readiness_aware instead retains a guard based on completed past errors.
    // This changes admission only, never the sampler's fixed rational grid.
    void alignSampling(std::int64_t start, unsigned hz, std::uint64_t ticks,
                       bool readiness_aware = false) {
        sample_start_ = start;
        sample_hz_ = hz;
        sample_ticks_ = ticks;
        readiness_aware_ = readiness_aware;
        align_budget_ =
            std::min<std::int64_t>(4000000, std::max<std::int64_t>(0, margin_ns_ - 2000000));
    }

    void sampled(std::int64_t scheduled, std::int64_t observed_raw_ns = -1,
                 unsigned mask = 15) {
        std::lock_guard<std::mutex> lock(mutex_);
        last_sample_ = scheduled;
        last_sample_observed_ns_ = std::max<std::int64_t>(0, observed_raw_ns);
        last_sample_mask_ = mask;
        // Legacy callers did not provide a timestamp. Do not add a clock read
        // or pretend their planned time was the actual sampler completion.
        if (readiness_aware_ && observed_raw_ns >= 0)
            sampler_late_ns_ = envelope(sampler_late_ns_, observed_raw_ns - scheduled);
        changed_.notify_all();
    }

    void finishSampling() {
        std::lock_guard<std::mutex> lock(mutex_);
        sampling_done_ = true;
        changed_.notify_all();
    }

    // Returns the last predicted admission deadline for the batch CSV. An idle
    // GPU never waits for a prediction. Completion/cancellation wakes the waiter.
    std::int64_t wait(std::int64_t *sample_target = nullptr, bool *sample_observed = nullptr,
                      AdmissionDecision *decision = nullptr) {
        if (sample_target)
            *sample_target = 0;
        if (sample_observed)
            *sample_observed = false;
        AdmissionDecision unused;
        auto &admission = decision ? *decision : unused;
        admission = {};
        if (!enabled_)
            return 0;
        std::unique_lock<std::mutex> lock(mutex_);
        std::int64_t deadline = 0;
        bool predicted = false;
        while (active_ && !cancelled_) {
            deadline = started_ns_ + inference_ns_ - preparation_ns_ - margin_ns_;
            snapshot(admission, deadline);
            predicted = true;
            if (readiness_aware_ && sampling_done_)
                break;
            const auto remaining = deadline - clock_();
            if (remaining <= 0)
                break;
            changed_.wait_for(lock, std::chrono::nanoseconds(remaining));
        }

        if (!predicted)
            return deadline;
        if (cancelled_ || !active_ || sampling_done_) {
            admission.wait_outcome = cancelled_ ? "cancelled"
                                     : !active_ ? "inference_finished" : "sampling_finished";
            return deadline;
        }

        if (readiness_aware_) {
            if (!sample_hz_)
                return deadline;
            if (admission.guard_ns >= margin_ns_) {
                admission.wait_outcome = "guard_rejected";
                return deadline;
            }

            const auto tick = nextTick(deadline);
            const auto target = sample_start_ + std::int64_t(tick * 1000000000 / sample_hz_);
            if (tick >= sample_ticks_) {
                admission.wait_outcome = "tick_out_of_range";
                return deadline;
            }
            // F - P - G is the latest predicted safe preparation start. Use
            // only completed observations for J/G and never wait for a second
            // tick if this one is empty, late, or outside the available slack.
            if (target > admission.wait_limit_ns - admission.sampler_jitter_ns) {
                admission.wait_outcome = "no_fit";
                return deadline;
            }
            if (last_sample_ >= target) {
                admission.wait_outcome = "already_sampled";
                observeSample(admission);
                return deadline;
            }
            if (clock_() >= admission.wait_limit_ns) {
                admission.wait_outcome = "timeout";
                return deadline;
            }

            waitForSample(lock, target, admission.wait_limit_ns, sample_target,
                          sample_observed, admission);
            return deadline;
        }

        // Keep sample-aware's original 4 ms borrowing / 1 ms sampler allowance,
        // including its clock-read and wait order, for an unchanged baseline.
        if (active_ && !cancelled_ && !sampling_done_ && sample_hz_ && align_budget_ > 1000000) {
            // Use only the prediction and already observed sampler completion.
            // Actual future preparation/GPU durations are never consulted.
            auto tick =
                deadline < sample_start_
                    ? std::uint64_t{0}
                    : std::uint64_t((deadline - sample_start_) * sample_hz_ / 1000000000) + 1;
            auto target = sample_start_ + std::int64_t(tick * 1000000000 / sample_hz_);
            const auto limit = deadline + align_budget_;
            if (tick < sample_ticks_ && target <= limit - 1000000 && last_sample_ < target &&
                clock_() < limit) {
                waitForSample(lock, target, limit, sample_target, sample_observed, admission);
            }
        }
        return deadline;
    }

    void beginInference(std::int64_t now) {
        if (!enabled_)
            return;
        std::lock_guard<std::mutex> lock(mutex_);
        started_ns_ = now;
        inference_prediction_ns_ = inference_ns_;
        active_ = true;
    }

    void finishInference(std::int64_t now) {
        if (!enabled_)
            return;
        std::lock_guard<std::mutex> lock(mutex_);
        if (readiness_aware_)
            inference_early_ns_ = envelope(inference_early_ns_,
                                          inference_prediction_ns_ - (now - started_ns_));
        inference_ns_ = smooth(inference_ns_, now - started_ns_);
        active_ = false;
        changed_.notify_all();
    }

    void prepared(std::int64_t duration) {
        if (!enabled_)
            return;
        std::lock_guard<std::mutex> lock(mutex_);
        if (readiness_aware_)
            preparation_late_ns_ = envelope(preparation_late_ns_, duration - preparation_ns_);
        preparation_ns_ = smooth(preparation_ns_, duration);
    }

    void cancel() {
        std::lock_guard<std::mutex> lock(mutex_);
        cancelled_ = true;
        changed_.notify_all();
    }

  private:
    void snapshot(AdmissionDecision &decision, std::int64_t deadline) const {
        decision.inference_start_ns = started_ns_;
        decision.predicted_finish_ns = started_ns_ + inference_ns_;
        decision.estimated_prepare_ns = preparation_ns_;
        decision.sampler_jitter_ns = readiness_aware_
                                        ? std::max<std::int64_t>(500000, sampler_late_ns_)
                                        : 1000000;
        decision.guard_ns = readiness_aware_
                               ? std::max<std::int64_t>(1000000, preparation_late_ns_ + inference_early_ns_)
                               : margin_ns_ - align_budget_;
        decision.wait_limit_ns = readiness_aware_
                                    ? decision.predicted_finish_ns - preparation_ns_ - decision.guard_ns
                                    : deadline + align_budget_;
        decision.wait_outcome = "baseline_only";
    }

    std::uint64_t nextTick(std::int64_t deadline) const {
        auto tick = deadline < sample_start_
                        ? std::uint64_t{0}
                        : std::uint64_t((deadline - sample_start_) * sample_hz_ / 1000000000) + 1;
        // Rational-grid rounding can put the computed tick exactly at deadline.
        // sample-ready considers only the next tick, without altering the grid.
        if (sample_start_ + std::int64_t(tick * 1000000000 / sample_hz_) <= deadline)
            ++tick;
        return tick;
    }

    void observeSample(AdmissionDecision &decision) const {
        decision.observed_sample_ns = last_sample_observed_ns_;
        decision.observed_mask = last_sample_mask_;
    }

    void waitForSample(std::unique_lock<std::mutex> &lock, std::int64_t target,
                       std::int64_t limit, std::int64_t *sample_target,
                       bool *sample_observed, AdmissionDecision &decision) {
        if (sample_target)
            *sample_target = target;
        while (active_ && !cancelled_ && !sampling_done_ && last_sample_ < target) {
            const auto remaining = limit - clock_();
            if (remaining <= 0)
                break;
            changed_.wait_for(lock, std::chrono::nanoseconds(remaining));
        }
        const bool observed = last_sample_ >= target;
        if (sample_observed)
            *sample_observed = observed;
        if (observed) {
            observeSample(decision);
            decision.wait_outcome = last_sample_mask_ ? "sampled" : "sampled_empty";
        } else {
            decision.wait_outcome = cancelled_ ? "cancelled"
                                     : sampling_done_ ? "sampling_finished"
                                     : !active_ ? "inference_finished" : "timeout";
        }
    }

    static std::int64_t envelope(std::int64_t previous, std::int64_t positive_observation) {
        return std::max(previous * 7 / 8, std::max<std::int64_t>(0, positive_observation));
    }

    static std::int64_t smooth(std::int64_t previous, std::int64_t observed) {
        // An EWMA follows gradual service-time changes without chasing one noisy
        // batch. A separate margin covers prediction/CPU preparation jitter.
        return (7 * previous + std::max<std::int64_t>(1, observed)) / 8;
    }

    bool enabled_;
    std::int64_t inference_ns_, margin_ns_;
    std::function<std::int64_t()> clock_;
    std::mutex mutex_;
    std::condition_variable changed_;
    std::int64_t preparation_ns_ = 20000000, started_ns_ = 0;
    std::int64_t inference_prediction_ns_ = 0;
    bool active_ = false, cancelled_ = false;
    std::int64_t sample_start_ = 0, last_sample_ = -1, align_budget_ = 0;
    std::int64_t last_sample_observed_ns_ = 0;
    unsigned last_sample_mask_ = 0;
    std::int64_t preparation_late_ns_ = 0, inference_early_ns_ = 0, sampler_late_ns_ = 0;
    unsigned sample_hz_ = 0;
    std::uint64_t sample_ticks_ = 0;
    bool sampling_done_ = false;
    bool readiness_aware_ = false;
};

} // namespace jetson_visdrone
