#include "jetson_visdrone/mjpeg_capture.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>

int main(int argc, char **argv) {
    try {
        if (argc != 3)
            throw std::invalid_argument("mjpeg_owned_contract_test JPEG_DIRECTORY REPORT");
        std::size_t bytes = 0;
        jetson_visdrone::DecodedVideoFrame retained;
        std::vector<std::uint8_t> retained_reference;
        for (unsigned slot = 0; slot < 4; ++slot) {
            for (const char *name : {"000000.jpg", "000123.jpg", "000240.jpg"}) {
                const auto path =
                    std::filesystem::path(argv[1]) / ("stream" + std::to_string(slot)) / name;
                std::ifstream file(path, std::ios::binary);
                if (!file)
                    throw std::runtime_error("Missing JPEG fixture");
                jetson_visdrone::MjpegPacket packet;
                packet.jpeg = {std::istreambuf_iterator<char>(file),
                               std::istreambuf_iterator<char>()};
                const auto reference = jetson_visdrone::decodeMjpeg(packet);
                auto direct = jetson_visdrone::decodeMjpeg(packet, true);
                if (reference.bgr != direct.bgr || reference.stride_bytes != direct.stride_bytes)
                    throw std::runtime_error("Direct owned decode differs from legacy pixels");
                bytes += direct.bgr.size();
                if (retained.bgr.empty()) {
                    retained_reference = reference.bgr;
                    retained = std::move(direct);
                }
                // Recycling the packet and decoding later images must never
                // modify pixels retained by a pending/in-flight candidate.
                packet.jpeg.assign(packet.jpeg.size(), 0);
                if (retained.bgr != retained_reference)
                    throw std::runtime_error("Previously owned frame was overwritten");
            }
        }
        std::ofstream report(argv[2]);
        report.exceptions(std::ios::badbit | std::ios::failbit);
        report << "{\"passed\":true,\"images\":12,\"bytes_equal\":" << bytes
               << ",\"retained_frame_unchanged\":true}\n";
        std::cout << "PASS: 12 direct-owned JPEG images equal; retained frame unchanged\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
