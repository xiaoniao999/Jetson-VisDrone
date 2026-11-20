#include "jetson_visdrone/buffer_pool.hpp"

#include <iostream>
#include <stdexcept>

int main() {
    using namespace jetson_visdrone;
    for (auto mode : {HostMemoryMode::Pinned, HostMemoryMode::Pageable}) {
        BufferPool pool(128, 32, mode, 1, false);
        auto slot = pool.acquire();
        if (slot.hostInput() || !slot.hostOutput() || !slot.deviceInput() || !slot.deviceOutput())
            throw std::runtime_error("External-only pool removed a required allocation");
    }
    std::cout << "PASS: omitted host input; device input/output and host output retained\n";
}
