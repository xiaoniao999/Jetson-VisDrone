#include "jetson_visdrone/preparation_pacer.hpp"
#include "jetson_visdrone/realtime_candidates.hpp"

#include <future>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace jetson_visdrone;

namespace {
std::int64_t now() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

void require(bool value) {
    if (!value)
        throw std::runtime_error("Preparation pacing contract failed");
}

struct Frame {
    unsigned id;
};
} // namespace

int main() {
    PreparationPacer pacer(true, 200000000, 6000000, now);
    require(pacer.wait() == 0); // No active inference: never delay admission.

    unsigned replaced = 0;
    RealtimeCandidates<Frame> candidates(
        1, now,
        [&](unsigned, const Frame &frame, const char *reason, std::int64_t) {
            require(frame.id == 1 && std::string(reason) == "overload_drop");
            ++replaced;
        },
        [](auto &&...) {});
    candidates.publish(0, {1});
    candidates.sample(0, now());
    pacer.beginInference(now());

    auto consumer = std::async(std::launch::async, [&] {
        pacer.wait();
        return candidates.pop()->slots[0]->frame->id;
    });
    require(consumer.wait_for(std::chrono::milliseconds(5)) == std::future_status::timeout);
    candidates.publish(0, {2});
    candidates.sample(1, now());
    pacer.finishInference(now()); // Early GPU completion must release the wait.
    require(consumer.wait_for(std::chrono::milliseconds(100)) == std::future_status::ready);
    require(consumer.get() == 2 && replaced == 1);

    // Cancellation must not wait out a stale prediction or deadlock shutdown.
    pacer.beginInference(now());
    auto cancelled = std::async(std::launch::async, [&] { return pacer.wait(); });
    pacer.cancel();
    require(cancelled.wait_for(std::chrono::milliseconds(100)) == std::future_status::ready);
    cancelled.get();
    std::cout << "PASS: fresher pending candidate, idle/early completion, cancellation\n";
}
