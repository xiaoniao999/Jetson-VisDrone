#include "raw_quality_output.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <string>
#include <vector>

int main(int argc, char* argv[]) {
    try {
        if (argc != 2) throw std::runtime_error("Provide a disposable output directory");
        const std::filesystem::path directory = argv[1];
        std::filesystem::create_directory(directory);
        std::vector<float> values(15 * 8400, 0.125f);
        values.front() = -3.5f;
        values.back() = 9.25f;
        const auto geometry = vision::letterboxGeometry(1000, 501);
        vision::saveRawQualityOutput(directory, geometry, values.data(), values.size());
        std::ifstream raw(directory / "raw.bin", std::ios::binary);
        const std::vector<char> bytes((std::istreambuf_iterator<char>(raw)), {});
        if (bytes.size() != values.size() * sizeof(float) ||
            std::string(bytes.begin(), bytes.end()) != std::string(reinterpret_cast<const char*>(values.data()), bytes.size())) {
            throw std::runtime_error("Raw output bytes changed");
        }
        for (bool non_finite : {false, true}) {
            if (non_finite) values[100] = std::numeric_limits<float>::quiet_NaN();
            bool rejected = false;
            try {
                vision::saveRawQualityOutput(directory, geometry, values.data(), non_finite ? values.size() : 1);
            } catch (const std::runtime_error&) { rejected = true; }
            if (!rejected) throw std::runtime_error("Invalid raw tensor accepted");
            if (std::filesystem::file_size(directory / "raw.bin") != bytes.size()) {
                throw std::runtime_error("Invalid tensor truncated previous bytes");
            }
        }
        std::cout << "PASS: exact FP32 raw bytes, shape validation and non-finite rejection before writing\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
