#include "jetson_visdrone/video_schedule.hpp"
#include <iostream>
#include <stdexcept>

int main() {
    try {
        const jetson_visdrone::VideoReleasePlan plan{1000000000LL, 219, 15};
        auto require = [](bool ok) { if (!ok) throw std::runtime_error("Schedule contract failed"); };
        require(plan.releaseNs(0) == 1000000000LL);
        require(plan.releaseNs(1) == 1066666666LL);
        require(plan.releaseNs(15) == 2000000000LL);
        require(plan.dueAt(999999999LL) == 0);
        require(plan.dueAt(plan.releaseNs(1) - 1) == 1);
        require(plan.dueAt(plan.releaseNs(1)) == 2);  // rounding boundary
        require(plan.dueAt(plan.releaseNs(218)) == 219);
        require(plan.dueAt(plan.releaseNs(300)) == 219);  // finite declared input
        // Late processing does not alter later planned arrivals.
        require(plan.dueAt(plan.releaseNs(10) + 500000000LL) > 11);
        require(plan.releaseNs(15) == 2000000000LL);
        bool rejected = false;
        try { jetson_visdrone::VideoReleasePlan{1, 10, 0}.releaseNs(1); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected);
        std::cout << "PASS: integer release grid, late processing, input extent and invalid rate\n";
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
