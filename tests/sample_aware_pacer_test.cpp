#include "jetson_visdrone/preparation_pacer.hpp"

#include <atomic>
#include <future>
#include <iostream>
#include <stdexcept>

using namespace jetson_visdrone;

int main() {
    try {
        constexpr std::int64_t base = 1000000000;
        for (unsigned action = 0; action < 5; ++action) {
            std::atomic<std::int64_t> clock{base};
            std::atomic<unsigned> clock_calls{0};
            std::promise<void> entered;
            PreparationPacer pacer(true, 200000000, 6000000, [&] {
                // The third clock read occurs after the target was selected,
                // with the pacer mutex held just before its bounded wait.
                if (++clock_calls == 3)
                    entered.set_value();
                return clock.load();
            });
            pacer.alignSampling(base + 1000000, 15, 10);
            pacer.beginInference(base - 174000000); // Predicted admission is exactly base.
            std::int64_t target = 0;
            bool observed = false;
            auto waiting =
                std::async(std::launch::async, [&] { return pacer.wait(&target, &observed); });
            entered.get_future().wait();
            if (action == 0)
                pacer.sampled(base + 1000000);
            else if (action == 1)
                pacer.finishInference(base);
            else if (action == 2)
                pacer.cancel();
            else if (action == 3) {
                clock = base + 4000000;
                pacer.sampled(base - 1); // Wake at the cap without completing the target tick.
            } else
                pacer.finishSampling();

            if (waiting.wait_for(std::chrono::seconds(1)) != std::future_status::ready) {
                pacer.cancel();
                throw std::runtime_error("Sample-aware wait did not release");
            }
            if (waiting.get() != base || target != base + 1000000 || observed != (action == 0))
                throw std::runtime_error("Wrong bounded sampling decision");
        }
        PreparationPacer idle(true, 200000000, 6000000, [] { return base; });
        idle.alignSampling(base + 1000000, 15, 10);
        if (idle.wait() != 0)
            throw std::runtime_error("Idle GPU was delayed");
        std::cout
            << "PASS: sample notification, GPU early completion, cancellation, cap, EOS, idle\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
