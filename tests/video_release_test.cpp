#include "jetson_visdrone/video_decoder.hpp"
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <thread>

int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::invalid_argument("Expected frozen 720p/15FPS MP4 path");
        const auto check = [](bool ok) { if (!ok) throw std::runtime_error("Paced decode contract failed"); };
        jetson_visdrone::VideoReleasePlan plan{jetson_visdrone::videoMonotonicRawNs() + 150000000LL, 8, 15};
        {
            jetson_visdrone::VideoDecoder decoder(argv[1], jetson_visdrone::VideoDecodeBackend::Software, 2000, plan);
            jetson_visdrone::DecodedVideoFrame frame;
            for (std::uint64_t i = 0; i < plan.frames; ++i) {
                check(decoder.read(frame));
                check(frame.frame_id == i && frame.scheduled_release_ns == plan.releaseNs(i));
                check(frame.decoder_submit_ns >= frame.scheduled_release_ns);
                check(frame.decoder_output_ns >= frame.decoder_submit_ns);
                check(frame.sample_available_ns >= frame.decoder_output_ns);
                if (i == plan.frames - 1)
                    check(frame.read_end_ns - frame.scheduled_release_ns > 200000000LL);
                // Force consumer backlog; the source plan must remain fixed.
                std::this_thread::sleep_for(std::chrono::milliseconds(120));
            }
        }  // declared-prefix EOS must drain codec-internal buffers without hanging
        plan.start_raw_ns = jetson_visdrone::videoMonotonicRawNs() - 500000000LL;
        plan.frames = 1;
        {
            jetson_visdrone::VideoDecoder decoder(argv[1], jetson_visdrone::VideoDecodeBackend::Software, 2000, plan);
            jetson_visdrone::DecodedVideoFrame frame;
            check(decoder.read(frame));
            check(frame.scheduled_release_ns == plan.start_raw_ns);
            check(frame.decoder_submit_ns - frame.scheduled_release_ns >= 500000000LL);
        }
        std::cout << "PASS: no early decode, slow-consumer backlog, late start retains t0, prefix EOS drain\n";
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
