#include "jetson_visdrone/capture_health.hpp"
#include <iostream>
#include <stdexcept>

namespace {
void require(bool ok, const char *reason) {
    if (!ok)
        throw std::runtime_error(reason);
}
} // namespace

int main() {
    using Health = jetson_visdrone::CaptureHealth;
    Health waiting(0, 250);
    require(!waiting.check(250), "Exact timeout boundary changed");
    require(waiting.check(251).has_value(), "Startup silence not detected");
    Health health(0, 250);
    auto first = health.observe(100);
    require(first && first->from == Health::State::Waiting && first->recovery == 0,
            "Initial frame counted as recovery");
    require(!health.check(350), "Expired before threshold");
    auto silence = health.check(351);
    require(silence && silence->to == Health::State::Starved, "Silence not detected");
    require(!health.check(400) && !health.check(5000), "Silence emitted repeated events");
    // Timeouts, invalid and duplicate JPEGs never call observe; an arbitrarily
    // long supply gap must preserve the state until a usable new frame arrives.
    auto resumed = health.observe(5100);
    require(resumed && resumed->from == Health::State::Starved && resumed->recovery == 1,
            "Recovery identity not advanced");
    require(!health.observe(5142) && !health.check(5392),
            "Streaming frame caused recovery/reset error");
    require(health.check(5393).has_value(), "Second outage not detected");
    require(health.observe(6000)->recovery == 2, "Recovery epoch reused");
    std::cout << "Capture timeout boundary, single transitions and recovery epochs passed\n";
}
