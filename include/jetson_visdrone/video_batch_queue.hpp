#pragma once
#include <algorithm>
#include <array>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <chrono>

namespace jetson_visdrone {
// One FIFO per stable slot; each batch consumes at most one frame per stream.
// Waiting is bounded from the oldest currently queued frame, including time
// spent waiting for the previous inference. No schedule or frame is discarded.
template<class T> class VideoBatchQueue {
public:
    struct Item { T frame; std::int64_t enqueued_ns; };
    struct Batch {
        std::array<std::optional<Item>, 4> slots;
        std::array<std::size_t, 4> depths{};
        unsigned mask = 0;
        std::int64_t selected_ns = 0;
        const char* reason = "";
    };
    VideoBatchQueue(unsigned streams, std::size_t capacity, std::int64_t wait_ns,
                    std::function<std::int64_t()> clock)
        : streams_(streams), capacity_(capacity), wait_ns_(wait_ns), clock_(std::move(clock)) {
        if (streams < 1 || streams > 4 || capacity < 1 || wait_ns < 0)
            throw std::invalid_argument("Invalid batch queue configuration");
    }
    bool push(unsigned slot, T frame) {
        std::unique_lock<std::mutex> lock(mutex_);
        changed_.wait(lock, [&]{ return stopped_ || queues_[slot].size() < capacity_; });
        if (stopped_) return false;
        queues_[slot].push_back({std::move(frame), clock_()});
        highwater_[slot] = std::max(highwater_[slot], queues_[slot].size());
        changed_.notify_all();
        return true;
    }
    void close(unsigned slot) { std::lock_guard<std::mutex> lock(mutex_); closed_[slot] = true; changed_.notify_all(); }
    void fail(std::exception_ptr error) {
        std::lock_guard<std::mutex> lock(mutex_); error_ = error; stopped_ = true; changed_.notify_all();
    }
    void cancel() { std::lock_guard<std::mutex> lock(mutex_); stopped_ = true; changed_.notify_all(); }
    std::array<std::size_t, 4> highwater() const { std::lock_guard<std::mutex> lock(mutex_); return highwater_; }
    std::optional<Batch> pop() {
        std::unique_lock<std::mutex> lock(mutex_);
        for (;;) {
            if (error_) std::rethrow_exception(error_);
            if (stopped_) return std::nullopt;
            unsigned ready = 0, active = 0;
            std::int64_t oldest = INT64_MAX;
            for (unsigned s = 0; s < streams_; ++s) {
                if (!closed_[s] || !queues_[s].empty()) ++active;
                if (!queues_[s].empty()) { ++ready; oldest = std::min(oldest, queues_[s].front().enqueued_ns); }
            }
            if (!active) return std::nullopt;
            const auto now = clock_();
            if (ready && (ready == active || now >= oldest + wait_ns_)) {
                Batch result;
                result.selected_ns = now;
                result.reason = ready == streams_ ? "all_ready" : ready == active ? "drain" : "deadline";
                for (unsigned s = 0; s < streams_; ++s) {
                    result.depths[s] = queues_[s].size();
                    if (!queues_[s].empty()) {
                        result.slots[s] = std::move(queues_[s].front()); queues_[s].pop_front(); result.mask |= 1u << s;
                    }
                }
                changed_.notify_all();
                return result;
            }
            if (!ready) changed_.wait(lock);
            else changed_.wait_for(lock, std::chrono::nanoseconds(oldest + wait_ns_ - now));
        }
    }
private:
    unsigned streams_; std::size_t capacity_; std::int64_t wait_ns_;
    std::function<std::int64_t()> clock_;
    mutable std::mutex mutex_; std::condition_variable changed_;
    std::array<std::deque<Item>, 4> queues_;
    std::array<bool, 4> closed_{};
    std::array<std::size_t, 4> highwater_{};
    bool stopped_ = false;
    std::exception_ptr error_;
};
}
