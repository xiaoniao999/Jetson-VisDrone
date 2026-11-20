#include "jetson_visdrone/mjpeg_capture.hpp"

#include <fstream>
#include <iostream>
#include <iterator>

namespace {
void require(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}
} // namespace

int main(int argc, char **argv) {
    try {
        if (argc != 2)
            throw std::invalid_argument("mjpeg_contract_test RGB_BARS_720P.jpg");
        std::ifstream input(argv[1], std::ios::binary);
        require(bool(input), "Missing color fixture");
        const std::vector<std::uint8_t> jpeg{std::istreambuf_iterator<char>(input),
                                             std::istreambuf_iterator<char>()};
        const jetson_visdrone::MjpegSourceTag expected{3, 123, 9876543210123};
        auto tagged = jetson_visdrone::tagMjpeg(jpeg, expected);
        const auto tag = jetson_visdrone::mjpegSourceTag(tagged);
        require(tag && tag->stream_id == 3 && tag->frame_id == 123 &&
                    tag->released_raw_ns == expected.released_raw_ns,
                "Source tag did not round-trip");
        require(!jetson_visdrone::mjpegSourceTag(jpeg),
                "Camera JPEG was mistaken for tagged simulation");
        require(!jetson_visdrone::mjpegSourceTag({0xff, 0xd8}), "Truncated tag accepted");

        jetson_visdrone::MjpegPacket packet;
        packet.capture_id = 7;
        packet.received_raw_ns = jetson_visdrone::videoMonotonicRawNs();
        packet.jpeg = std::move(tagged);
        auto frame = jetson_visdrone::decodeMjpeg(packet);
        packet.jpeg.assign(packet.jpeg.size(), 0); // Frame must own its decoded pixels.
        require(frame.frame_id == 7 && frame.scheduled_release_ns == packet.received_raw_ns,
                "Decode silently confused capture identity/clock with source metadata");
        require(frame.width == 1280 && frame.height == 720 && frame.stride_bytes == 3840 &&
                    frame.bgr.size() == 1280 * 720 * 3,
                "BGR geometry/ownership mismatch");
        for (unsigned band = 0; band < 3; ++band) {
            const auto *pixel =
                frame.bgr.data() + 360 * frame.stride_bytes + (200 + 420 * band) * 3;
            const unsigned channel = 2 - band; // Fixture left-to-right: red, green, blue.
            require(pixel[channel] > 230 && pixel[(channel + 1) % 3] < 20 &&
                        pixel[(channel + 2) % 3] < 20,
                    "JPEG BGR channel order mismatch");
        }
        std::cout << "JPEG tag identity, packed BGR color/stride and ownership passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
