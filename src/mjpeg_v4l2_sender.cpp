#include "jetson_visdrone/bounded_log.hpp"
#include "jetson_visdrone/mjpeg_capture.hpp"
#include "preload_jpeg.hpp"
#include <map>

#include <fcntl.h>
#include <linux/videodev2.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <mutex>
#include <sstream>
#include <system_error>
#include <thread>

namespace {
using namespace jetson_visdrone;

void checked(int fd, unsigned long command, void *value, const char *operation) {
    int result;
    do {
        result = ioctl(fd, command, value);
    } while (result < 0 && errno == EINTR);
    if (result < 0)
        throw std::system_error(errno, std::generic_category(), operation);
}

struct Output {
    int fd = -1;
    std::vector<std::vector<std::uint8_t>> frames;
    ~Output() {
        if (fd >= 0)
            close(fd);
    }
};

void configure(Output &output, const std::string &device) {
    output.fd = open(device.c_str(), O_RDWR | O_NONBLOCK | O_CLOEXEC);
    if (output.fd < 0)
        throw std::system_error(errno, std::generic_category(), device);
    v4l2_capability caps{};
    checked(output.fd, VIDIOC_QUERYCAP, &caps, "QUERYCAP output");
    const std::string driver(reinterpret_cast<const char *>(caps.driver));
    if (driver.find("loopback") == std::string::npos)
        throw std::runtime_error("Simulation sender only writes v4l2loopback devices");

    v4l2_format format{};
    format.type = V4L2_BUF_TYPE_VIDEO_OUTPUT;
    format.fmt.pix.width = 1280;
    format.fmt.pix.height = 720;
    format.fmt.pix.pixelformat = V4L2_PIX_FMT_MJPEG;
    format.fmt.pix.field = V4L2_FIELD_NONE;
    for (const auto &frame : output.frames)
        format.fmt.pix.sizeimage = std::max<unsigned>(format.fmt.pix.sizeimage, frame.size() + 32);
    checked(output.fd, VIDIOC_S_FMT, &format, "S_FMT output MJPG");
    if (format.fmt.pix.pixelformat != V4L2_PIX_FMT_MJPEG || format.fmt.pix.width != 1280 ||
        format.fmt.pix.height != 720)
        throw std::runtime_error("Loopback did not accept 720p MJPG");

    v4l2_streamparm parameters{};
    parameters.type = V4L2_BUF_TYPE_VIDEO_OUTPUT;
    parameters.parm.output.timeperframe = {1, 24};
    checked(output.fd, VIDIOC_S_PARM, &parameters, "S_PARM output 24 Hz");

    // Disable driver-generated repetition/timeout pictures. We still track
    // source tags on capture: a repeated buffer must never become a new frame.
    v4l2_queryctrl query{};
    query.id = V4L2_CTRL_FLAG_NEXT_CTRL;
    while (ioctl(output.fd, VIDIOC_QUERYCTRL, &query) == 0) {
        const std::string name(reinterpret_cast<const char *>(query.name));
        if (name == "sustain_framerate" || name == "timeout") {
            v4l2_control control{query.id, 0};
            checked(output.fd, VIDIOC_S_CTRL, &control, "Disable loopback synthetic frames");
        }
        query.id |= V4L2_CTRL_FLAG_NEXT_CTRL;
    }
}

void sleepUntil(std::int64_t target) {
    while (true) {
        const auto remaining = target - videoMonotonicRawNs();
        if (remaining <= 0)
            return;
        std::this_thread::sleep_for(
            std::chrono::nanoseconds(std::min<std::int64_t>(remaining, 20000000)));
    }
}
} // namespace

int main(int argc, char **argv) {
    try {
        if (argc != 5 && argc != 8 && argc != 10 && argc != 11)
            throw std::invalid_argument(
                "mjpeg_v4l2_sender INPUT_DIR NEW_LOG_DIR START_RAW_FILE FRAME_COUNT "
                "[PAUSE_START_FRAME PAUSE_FRAMES STAGGER_FRAMES [LOOP_FRAMES LOG_MIB "
                "[legacy|exact]]]");
        const std::filesystem::path inputs(argv[1]), logs(argv[2]), start_file(argv[3]);
        const unsigned count = std::stoul(argv[4]);
        const unsigned pause_start = argc >= 8 ? std::stoul(argv[5]) : 0;
        const unsigned pause_frames = argc >= 8 ? std::stoul(argv[6]) : 0;
        const unsigned stagger_frames = argc >= 8 ? std::stoul(argv[7]) : 0;
        if (pause_frames &&
            (pause_start >= count || pause_frames >= count || stagger_frames >= count ||
             std::uint64_t(pause_start) + 3ULL * stagger_frames + pause_frames >= count))
            throw std::invalid_argument("Every supply pause needs an in-window recovery");
        const unsigned loop_frames = argc >= 10 ? std::stoul(argv[8]) : 0;
        const unsigned log_mib = argc >= 10 ? std::stoul(argv[9]) : 0;
        const std::string preload_mode = argc == 11 ? argv[10] : "legacy";
        if (preload_mode != "legacy" && preload_mode != "exact")
            throw std::invalid_argument("Expected legacy or exact JPEG preload");
        const unsigned clip_frames = loop_frames ? loop_frames : count;
        if (!clip_frames || clip_frames > 349 || log_mib > 16)
            throw std::invalid_argument("Invalid clip/log bound");
        const std::size_t log_limit = std::size_t(log_mib) * 1024 * 1024;
        if (!count || count > 24 * 86400)
            throw std::invalid_argument("Invalid simulation prefix");
        if (!std::filesystem::create_directory(logs))
            throw std::runtime_error("Use a new sender log directory");
        std::array<Output, 4> outputs;
        std::ofstream startup(logs / "startup.jsonl");
        startup.exceptions(std::ios::badbit | std::ios::failbit);
        const auto preload_begin = videoMonotonicRawNs();
        std::size_t payload_bytes = 0, capacity_bytes = 0;

        // Preload compressed bytes before t0. Sending performs no image decode
        // or encode, and no disk read is charged to the source pacing loop.
        for (unsigned s = 0; s < outputs.size(); ++s) {
            startup << "{\"stream\":" << s
                    << ",\"stage\":\"preload_begin\",\"raw_ns\":" << videoMonotonicRawNs() << "}\n"
                    << std::flush;
            for (unsigned i = 0; i < clip_frames; ++i) {
                std::ostringstream name;
                name << std::setw(6) << std::setfill('0') << i << ".jpg";
                outputs[s].frames.push_back(preloadJpeg(
                    inputs / ("stream" + std::to_string(s)) / name.str(), preload_mode == "exact"));
                payload_bytes += outputs[s].frames.back().size();
                capacity_bytes += outputs[s].frames.back().capacity();
            }
            startup << "{\"stream\":" << s
                    << ",\"stage\":\"preload_done\",\"raw_ns\":" << videoMonotonicRawNs() << "}\n"
                    << std::flush;
            configure(outputs[s], "/dev/video" + std::to_string(10 + s));
            // With exclusive_caps, write() activates OUTPUT before CAPTURE is
            // advertised. This tagged primer is outside the observation window
            // and must never be sampled or counted as a fresh source frame.
            const auto primer = tagMjpeg(outputs[s].frames.front(), {s, UINT64_MAX, 0});
            const auto written = write(outputs[s].fd, primer.data(), primer.size());
            if (written < 0)
                throw std::system_error(errno, std::generic_category(), "Write startup primer");
            if (static_cast<std::size_t>(written) != primer.size())
                throw std::runtime_error("Partial startup primer");
            startup << "{\"stream\":" << s
                    << ",\"stage\":\"primer_done\",\"raw_ns\":" << videoMonotonicRawNs() << "}\n"
                    << std::flush;
        }
        std::ofstream(logs / "preload.json")
            << "{\"mode\":" << std::quoted(preload_mode) << ",\"payload_bytes\":" << payload_bytes
            << ",\"capacity_bytes\":" << capacity_bytes
            << ",\"preload_wall_ms\":" << (videoMonotonicRawNs() - preload_begin) / 1e6 << "}\n";
        std::ofstream(logs / "setup.json")
            << "{\"startup_primer_per_stream\":1,\"primer_in_measurement\":false}\n";
        std::ofstream(logs / "ready") << "four MJPG output descriptors open\n";

        std::int64_t start = 0;
        const auto deadline = videoMonotonicRawNs() + 60000000000LL;
        while (!start) {
            std::ifstream file(start_file);
            file >> start;
            if (videoMonotonicRawNs() > deadline)
                throw std::runtime_error("Timed out waiting for detector t0");
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        std::mutex error_mutex;
        std::exception_ptr error;
        std::vector<std::thread> workers;
        for (unsigned s = 0; s < outputs.size(); ++s)
            workers.emplace_back([&, s] {
                try {
                    LogFile ledger(logs / ("stream" + std::to_string(s) + ".csv"), log_limit);
                    ledger.exceptions(std::ios::badbit | std::ios::failbit);
                    ledger << "stream_id,source_frame_id,scheduled_raw_ns,write_begin_raw_ns,write_"
                              "end_raw_ns,bytes,status,asset_frame_id,cycle\n";
                    LogFile events(logs / ("events" + std::to_string(s) + ".csv"), log_limit);
                    events.exceptions(std::ios::badbit | std::ios::failbit);
                    events << "stream_id,event,source_frame_id,scheduled_raw_ns,actual_raw_ns\n";
                    const unsigned pause_begin = pause_start + s * stagger_frames;
                    const unsigned pause_end = pause_begin + pause_frames;
                    const VideoReleasePlan plan{start, count, 24};
                    LogFile windows(logs / ("windows" + std::to_string(s) + ".jsonl"), log_limit,
                                    false);
                    std::map<std::string, std::uint64_t> totals, window_counts;
                    std::int64_t maximum_lateness = 0, window_lateness = 0;
                    unsigned window_first = 0;

                    for (unsigned i = 0; i < count; ++i) {
                        const auto due = plan.releaseNs(i);
                        const bool paused = pause_frames && i >= pause_begin && i < pause_end;
                        std::vector<std::uint8_t> jpeg;
                        if (!paused)
                            // Only the asset index wraps. Tags and time keep the
                            // global ID, so loop boundaries cannot look like recovery.
                            jpeg = tagMjpeg(outputs[s].frames[i % clip_frames], {s, i, due});
                        sleepUntil(due);
                        const auto begin = videoMonotonicRawNs();
                        const char *status = "written";
                        ssize_t written = 0;
                        if (pause_frames && (i == pause_begin || i == pause_end)) {
                            events << s << ','
                                   << (i == pause_begin ? "supply_paused" : "supply_resumed") << ','
                                   << i << ',' << due << ',' << begin << '\n';
                            events.flush();
                        }
                        // A paused source advances its identity and clock while
                        // writing nothing. Recovery resumes the current source
                        // frame, so missed content is never replayed as fresh.
                        // No catch-up bursts. A late source tick or a full device is
                        // accounted as a source-side loss, never shifts the schedule.
                        if (paused)
                            status = "supply_paused";
                        else if (begin >= plan.releaseNs(i + 1))
                            status = "source_tick_missed";
                        else {
                            written = write(outputs[s].fd, jpeg.data(), jpeg.size());
                            if (written < 0 && (errno == EAGAIN || errno == EINTR))
                                status = "source_write_drop";
                            else if (written < 0)
                                throw std::system_error(errno, std::generic_category(),
                                                        "write MJPEG");
                            else if (static_cast<std::size_t>(written) != jpeg.size())
                                throw std::runtime_error("Partial V4L2 JPEG write");
                        }
                        ledger << s << ',' << i << ',' << due << ',' << begin << ','
                               << videoMonotonicRawNs() << ',' << written << ',' << status << ','
                               << i % clip_frames << ',' << i / clip_frames << '\n';
                        ++totals[status];
                        ++window_counts[status];
                        maximum_lateness = std::max(maximum_lateness, begin - due);
                        window_lateness = std::max(window_lateness, begin - due);
                        if ((i + 1) % 1440 == 0 || i + 1 == count) {
                            windows << "{\"stream_id\":" << s
                                    << ",\"first_global_id\":" << window_first
                                    << ",\"last_global_id\":" << i
                                    << ",\"max_lateness_ms\":" << window_lateness / 1e6
                                    << ",\"status_counts\":{";
                            bool comma = false;
                            for (const auto &item : window_counts) {
                                if (comma)
                                    windows << ',';
                                comma = true;
                                windows << '"' << item.first << "\":" << item.second;
                            }
                            windows << "}}\n";
                            windows.flush();
                            window_counts.clear();
                            window_lateness = 0;
                            window_first = i + 1;
                        }
                    }
                    std::ofstream summary(logs / ("summary" + std::to_string(s) + ".json"));
                    summary.exceptions(std::ios::badbit | std::ios::failbit);
                    summary << "{\"stream_id\":" << s << ",\"planned_frames\":" << count
                            << ",\"clip_frames\":" << clip_frames
                            << ",\"last_global_id\":" << count - 1
                            << ",\"loop_boundaries\":" << (count - 1) / clip_frames
                            << ",\"max_lateness_ms\":" << maximum_lateness / 1e6
                            << ",\"status_counts\":{";
                    bool comma = false;
                    for (const auto &item : totals) {
                        if (comma)
                            summary << ',';
                        comma = true;
                        summary << '"' << item.first << "\":" << item.second;
                    }
                    summary << "}}\n";
                    // Keep OUTPUT open until capture drains the finite final window.
                    sleepUntil(plan.releaseNs(count) + 1000000000LL);
                } catch (...) {
                    std::lock_guard<std::mutex> lock(error_mutex);
                    if (!error)
                        error = std::current_exception();
                }
            });
        for (auto &worker : workers)
            worker.join();
        if (error)
            std::rethrow_exception(error);
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
