#pragma once
#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>

namespace jetson_visdrone {
inline bool realtimeExpired(std::int64_t source_ns, std::int64_t now_ns, std::int64_t budget_ns) {
    return now_ns - source_ns > budget_ns; // exact boundary remains eligible
}
// Decode publishers never wait for detection. Each slot has the newest decoded
// frame and one selected candidate; in-flight users own immutable shared frames.
template <class Frame> class RealtimeCandidates {
  public:
    struct Candidate {
        std::shared_ptr<Frame> frame;
        std::uint64_t tick;
        std::int64_t selected_ns;
    };
    struct Batch {
        std::array<std::optional<Candidate>, 4> slots;
        unsigned mask = 0;
        std::int64_t selected_ns = 0;
    };
    using Outcome = std::function<void(unsigned, const Frame &, const char *, std::int64_t)>;
    using Selected = std::function<void(unsigned, const Frame &, std::uint64_t, std::int64_t)>;
    using Published = std::function<void(unsigned, const Frame &, std::int64_t)>;
    RealtimeCandidates(unsigned streams, std::function<std::int64_t()> clock, Outcome outcome,
                       Selected selected, Published published = {})
        : streams_(streams), clock_(std::move(clock)), outcome_(std::move(outcome)),
          selected_(std::move(selected)), published_(std::move(published)) {
        if (!streams || streams > 4)
            throw std::invalid_argument("Invalid realtime stream count");
    }
    bool publish(unsigned slot, Frame frame) {
        auto owned = std::make_shared<Frame>(std::move(frame));
        std::lock_guard<std::mutex> lock(mutex_);
        if (stopped_)
            return false;
        if (latest_[slot] && !latest_selected_[slot])
            outcome_(slot, *latest_[slot], "planned_skip", clock_());
        latest_[slot] = std::move(owned);
        latest_selected_[slot] = false;
        if (published_)
            published_(slot, *latest_[slot], clock_());
        return true;
    }
    // Called by independent fixed-grid sampling thread, never from inference.
    unsigned sample(std::uint64_t tick, std::int64_t now) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (stopped_)
            return 0;
        now = std::max(now,
                       clock_()); // Selection cannot predate a publisher that just held this lock.
        unsigned mask = 0;
        for (unsigned s = 0; s < streams_; ++s) {
            if (!latest_[s] || latest_selected_[s])
                continue;
            if (pending_[s])
                outcome_(s, *pending_[s]->frame, "overload_drop", now);
            pending_[s] = Candidate{latest_[s], tick, now};
            latest_selected_[s] = true;
            selected_(s, *latest_[s], tick, now);
            mask |= 1u << s;
        }
        changed_.notify_all();
        return mask;
    }
    void finishSampling() {
        std::lock_guard<std::mutex> lock(mutex_);
        sampling_done_ = true;
        changed_.notify_all();
    }
    void finishSource(unsigned s) {
        std::lock_guard<std::mutex> lock(mutex_);
        // Called only after sampling has ended and publishers have joined.
        if (latest_[s] && !latest_selected_[s])
            outcome_(s, *latest_[s], "planned_skip", clock_());
        latest_[s].reset();
    }
    std::optional<Batch> pop(std::int64_t wait_ns = 10000000) {
        std::unique_lock<std::mutex> lock(mutex_);
        for (;;) {
            if (error_)
                std::rethrow_exception(error_);
            if (stopped_)
                return std::nullopt;
            unsigned mask = 0;
            std::int64_t oldest = INT64_MAX;
            for (unsigned s = 0; s < streams_; ++s)
                if (pending_[s]) {
                    mask |= 1u << s;
                    oldest = std::min(oldest, pending_[s]->selected_ns);
                }
            const auto now = clock_();
            if (mask &&
                (mask == ((1u << streams_) - 1) || sampling_done_ || now >= oldest + wait_ns)) {
                Batch b;
                b.mask = mask;
                b.selected_ns = now;
                for (unsigned s = 0; s < streams_; ++s) {
                    b.slots[s] = std::move(pending_[s]);
                    pending_[s].reset();
                }
                return b;
            }
            if (!mask && sampling_done_)
                return std::nullopt;
            if (!mask)
                changed_.wait(lock);
            else
                changed_.wait_for(lock, std::chrono::nanoseconds(oldest + wait_ns - now));
        }
    }
    void fail(std::exception_ptr e) {
        std::lock_guard<std::mutex> lock(mutex_);
        error_ = e;
        changed_.notify_all();
    }
    void rethrowError() {
        // A final decode may fail after pop() has already observed sampling EOS.
        // The owner calls this after joining capture workers before reporting success.
        std::lock_guard<std::mutex> lock(mutex_);
        if (error_)
            std::rethrow_exception(error_);
    }
    void cancel() {
        std::lock_guard<std::mutex> lock(mutex_);
        stopped_ = true;
        changed_.notify_all();
    }

  private:
    unsigned streams_;
    std::function<std::int64_t()> clock_;
    Outcome outcome_;
    Selected selected_;
    Published published_;
    std::mutex mutex_;
    std::condition_variable changed_;
    std::array<std::shared_ptr<Frame>, 4> latest_;
    std::array<bool, 4> latest_selected_{};
    std::array<std::optional<Candidate>, 4> pending_;
    bool stopped_ = false, sampling_done_ = false;
    std::exception_ptr error_;
};
} // namespace jetson_visdrone
