#include "jetson_visdrone/bounded_log.hpp"
#include "realtime_metrics.hpp"
#include <iostream>
#include <sstream>

void require(bool ok, const char *reason) {
    if (!ok)
        throw std::runtime_error(reason);
}
int main(int argc, char **argv) {
    if (argc != 2)
        throw std::invalid_argument("bounded_log_test NEW_DIRECTORY");
    const std::filesystem::path directory(argv[1]);
    require(std::filesystem::create_directory(directory), "Use fresh test directory");
    const auto path = directory / "events.csv";
    {
        jetson_visdrone::LogFile file(path, 64);
        file << "id,value\n";
        for (int i = 0; i < 100; ++i)
            file << i << ",payload\n";
        file.flush();
    }
    int previous = -1, retained = 0;
    for (const auto suffix : {".2", ".1", ""}) {
        const auto part = path.string() + suffix;
        require(std::filesystem::file_size(part) <= 64, "Segment exceeds disk bound");
        std::ifstream input(part);
        std::string line;
        std::getline(input, line);
        require(line == "id,value", "Rotated CSV lost header");
        while (std::getline(input, line)) {
            auto comma = line.find(',');
            require(comma != std::string::npos && line.substr(comma) == ",payload",
                    "Record was truncated");
            int id = std::stoi(line.substr(0, comma));
            require(previous < 0 || id == previous + 1,
                    "Retention duplicated or skipped a surviving row");
            previous = id;
            ++retained;
        }
    }
    require(previous == 99 && retained < 100, "Old records were not evicted correctly");
    require(!std::filesystem::exists(path.string() + ".3"), "Too many retained segments");
    jetson_visdrone::AgeHistogram histogram;
    histogram.add(1000001);
    histogram.add(3000000000LL);
    std::ostringstream result;
    histogram.write(result);
    require(result.str().find("\"p99_ms_upper\":null") != std::string::npos,
            "Overflow latency hidden");
    std::cout << "Bounded segments, CSV headers, intact retention, eviction and histogram overflow "
                 "passed\n";
}
