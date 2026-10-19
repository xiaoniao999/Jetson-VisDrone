#include "image_sequence.hpp"

#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template <class Function>
void requireInvalid(Function&& action, const char* message) {
    try {
        action();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error(message);
}

vision::ImageSequenceOptions parse(std::vector<std::string> arguments) {
    std::vector<char*> argv;
    argv.reserve(arguments.size());
    for (auto& argument : arguments) argv.push_back(argument.data());
    return vision::parseImageSequenceOptions(static_cast<int>(argv.size()), argv.data());
}

void optionsContracts() {
    const auto defaults = parse({"detect_images", "model.engine", "results", "scene.png"});
    require(defaults.engine == "model.engine" && defaults.output_dir == "results" &&
                defaults.images == std::vector<std::string>{"scene.png"} &&
                defaults.warmup == 8 && defaults.repeat == 1 && !defaults.dump_input && !defaults.benchmark &&
                defaults.preprocess_backend == "cpu",
            "Default CLI options changed");

    const auto explicit_options = parse({"detect_images", "engine with space", "output dir",
                                         "scene.png", "--repeat", "3", "portrait.png",
                                         "--dump-input", "--warmup", "5", "wide.png"});
    require(explicit_options.engine == "engine with space" &&
                explicit_options.output_dir == "output dir" &&
                explicit_options.images ==
                    std::vector<std::string>{"scene.png", "portrait.png", "wide.png"} &&
                explicit_options.warmup == 5 && explicit_options.repeat == 3 &&
                explicit_options.dump_input,
            "Explicit options or image order are incorrect");
    require(parse({"detect_images", "e", "o", "i", "--warmup", "0"}).warmup == 0,
            "Zero warmup should be supported");
    require(parse({"detect_images", "e", "o", "i", "--preprocess", "cuda"}).preprocess_backend == "cuda",
            "CUDA preprocessing option rejected");
    require(parse({"detect_images", "e", "o", "--preprocess", "cpu", "i"}).preprocess_backend == "cpu",
            "Explicit CPU preprocessing option rejected");
    const auto benchmark = parse({"detect_images", "e", "o", "--benchmark", "i",
                                  "--preprocess", "cuda", "--repeat", "100"});
    require(benchmark.benchmark && !benchmark.dump_input && benchmark.repeat == 100 &&
                benchmark.preprocess_backend == "cuda" && benchmark.images == std::vector<std::string>{"i"},
            "Benchmark mode or combined options rejected");
    const auto raw = parse({"detect_images", "e", "o", "i", "--export-raw", "--dump-input"});
    require(raw.export_raw && raw.dump_input && !raw.benchmark && raw.repeat == 1,
            "Quality raw export or diagnostic input rejected");
    const std::string largest = std::to_string(std::numeric_limits<std::size_t>::max());
    require(vision::parseCount(largest, "--repeat") == std::numeric_limits<std::size_t>::max(),
            "Largest representable count rejected");
    require(vision::imageRequestCount(1, std::numeric_limits<std::size_t>::max()) ==
                std::numeric_limits<std::size_t>::max(),
            "Single-image maximum count should not overflow");
    require(vision::imageRequestCount(3, 4) == 12, "Request count is incorrect");

    const std::vector<std::vector<std::string>> invalid_arguments = {
        {"detect_images"},
        {"detect_images", "engine", "out"},
        {"detect_images", "", "out", "image"},
        {"detect_images", "engine", "", "image"},
        {"detect_images", "engine", "out", ""},
        {"detect_images", "engine", "out", "--dump-input"},
        {"detect_images", "engine", "out", "--warmup", "4"},
        {"detect_images", "engine", "out", "image", "--unknown"},
        {"detect_images", "engine", "out", "image", "--preprocess"},
        {"detect_images", "engine", "out", "image", "--preprocess", "invalid"},
        {"detect_images", "engine", "out", "image", "--preprocess", "cuda", "--preprocess", "cpu"},
        {"detect_images", "engine", "out", "image", "--warmup"},
        {"detect_images", "engine", "out", "image", "--repeat"},
        {"detect_images", "engine", "out", "image", "--warmup", "1", "--warmup", "2"},
        {"detect_images", "engine", "out", "image", "--repeat", "1", "--repeat", "2"},
        {"detect_images", "engine", "out", "image", "--dump-input", "--dump-input"},
        {"detect_images", "engine", "out", "image", "--benchmark", "--benchmark"},
        {"detect_images", "engine", "out", "image", "--export-raw", "--export-raw"},
        {"detect_images", "engine", "out", "image", "--export-raw", "--benchmark"},
        {"detect_images", "engine", "out", "image", "--export-raw", "--repeat", "2"},
        {"detect_images", "engine", "out", "image", "--benchmark", "--dump-input"},
        {"detect_images", "engine", "out", "image", "--dump-input", "--benchmark"},
        {"detect_images", "engine", "out", "--benchmark"},
        {"detect_images", "engine", "out", "image", "--repeat", "0"},
        {"detect_images", "engine", "out", "image", "--warmup", "--dump-input"},
        {"detect_images", "engine", "out", "image", "--repeat", "-1"},
        {"detect_images", "engine", "out", "image", "--warmup", "+1"},
        {"detect_images", "engine", "out", "image", "--repeat", "1.5"},
        {"detect_images", "engine", "out", "image", "--warmup", " 2"},
        {"detect_images", "engine", "out", "image", "--repeat", "2 "},
        {"detect_images", "engine", "out", "image", "--warmup", "2x"},
        {"detect_images", "engine", "out", "image", "--repeat", ""},
        {"detect_images", "engine", "out", "image", "--warmup", largest + "0"},
        {"detect_images", "engine", "out", "image", "--repeat", largest + "0"},
        {"detect_images", "engine", "out", "first", "second", "--repeat", largest},
    };
    for (const auto& arguments : invalid_arguments) {
        requireInvalid([&] { parse(arguments); }, "Malformed CLI arguments accepted");
    }
    requireInvalid([] { vision::imageRequestCount(0, 1); }, "Empty image list accepted");
    requireInvalid([] { vision::imageRequestCount(1, 0); }, "Zero repeat count accepted");
    requireInvalid([] {
        vision::imageRequestCount(2, std::numeric_limits<std::size_t>::max());
    }, "Request count multiplication overflow accepted");
}

void sequenceContracts() {
    // One caller-owned, noncopyable session spans images and repeat rounds.
    struct Session {
        Session() = default;
        Session(const Session&) = delete;
        Session& operator=(const Session&) = delete;
        std::size_t calls = 0;
    } session;
    struct Result {
        const Session* owner;
        std::size_t ticket;
        std::size_t image;
    };
    std::vector<std::string> events;
    std::vector<std::vector<std::size_t>> saved;
    vision::runImageSequence(3, 5, 2,
        [&](std::size_t image) {
            events.push_back("process" + std::to_string(image));
            return Result{&session, ++session.calls, image};
        },
        [&](const vision::ImageRequestIndex& index, const Result& result) {
            require(result.owner == &session, "A different session processed an image");
            require(result.image == index.image_index, "Saved result belongs to another image");
            events.push_back("save" + std::to_string(index.request_index));
            saved.push_back({index.request_index, index.repeat_index, index.image_index,
                             result.ticket});
        });

    const std::vector<std::string> expected_events = {
        "process0", "process1", "process2", "process0", "process1",
        "process0", "save0", "process1", "save1", "process2", "save2",
        "process0", "save3", "process1", "save4", "process2", "save5"};
    const std::vector<std::vector<std::size_t>> expected_saved = {
        {0, 0, 0, 6}, {1, 0, 1, 7}, {2, 0, 2, 8},
        {3, 1, 0, 9}, {4, 1, 1, 10}, {5, 1, 2, 11}};
    require(events == expected_events, "Warmup or measured request ordering is incorrect");
    require(saved == expected_saved, "Warmup was saved or measured request indices are incorrect");
    require(session.calls == 11, "The shared session missed or duplicated requests");

    std::size_t calls = 0;
    std::size_t saves = 0;
    vision::runImageSequence(1, 0, 1,
        [&](std::size_t image) {
            require(image == 0, "Single-image index is incorrect");
            return ++calls;
        },
        [&](const vision::ImageRequestIndex& index, std::size_t result) {
            require(index.request_index == 0 && index.repeat_index == 0 &&
                        index.image_index == 0 && result == 1,
                    "Zero warmup first result is incorrect");
            ++saves;
        });
    require(calls == 1 && saves == 1, "Zero warmup performed extra requests");

    for (const auto& sizes : std::vector<std::vector<std::size_t>>{{0, 1}, {1, 0}}) {
        calls = 0;
        saves = 0;
        requireInvalid([&] {
            vision::runImageSequence(sizes[0], 8, sizes[1],
                [&](std::size_t) { return ++calls; },
                [&](const vision::ImageRequestIndex&, std::size_t) { ++saves; });
        }, "Invalid sequence dimensions accepted");
        require(calls == 0 && saves == 0, "Invalid sequence invoked callbacks");
    }
}

struct Interrupted : std::exception {};

template <class Function>
void requireInterrupted(Function&& action) {
    try {
        action();
    } catch (const Interrupted&) {
        return;
    }
    throw std::runtime_error("Processing or saving exception was swallowed");
}

void measuredLoopContracts() {
    struct Result {
        std::vector<std::string>& events;
        std::size_t ticket;
        Result(std::vector<std::string>& log, std::size_t value) : events(log), ticket(value) {}
        Result(const Result&) = delete;
        Result& operator=(const Result&) = delete;
        ~Result() { events.push_back("destroy" + std::to_string(ticket)); }
    };
    std::vector<std::string> events;
    std::size_t calls = 0;
    vision::runImageSequence(2, 1, 2,
        [&](std::size_t) {
            events.push_back("process" + std::to_string(calls));
            return Result(events, calls++);
        },
        [&](const vision::ImageRequestIndex& index, const Result& result) {
            require(result.ticket == index.request_index + 1, "Warmup result reached measured callback");
            events.push_back("record" + std::to_string(index.request_index));
        },
        [&] { events.push_back("begin"); },
        [&] { events.push_back("end"); });
    events.push_back("write-final-files");
    require(events == std::vector<std::string>{
                "process0", "destroy0", "begin",
                "process1", "record0", "destroy1",
                "process2", "record1", "destroy2",
                "process3", "record2", "destroy3",
                "process4", "record3", "destroy4", "end", "write-final-files"},
            "Measured hooks included warmup or excluded callback/result destruction");

    events.clear();
    vision::runImageSequence(1, 0, 1,
        [&](std::size_t) { events.push_back("process"); return 0; },
        [&](const vision::ImageRequestIndex&, int) { events.push_back("record"); },
        [&] { events.push_back("begin"); },
        [&] { events.push_back("end"); });
    require(events == std::vector<std::string>{"begin", "process", "record", "end"},
            "Zero warmup loop boundaries are incorrect");

    events.clear();
    requireInterrupted([&] {
        vision::runImageSequence(1, 0, 2,
            [&](std::size_t) { events.push_back("process"); return 0; },
            [&](const vision::ImageRequestIndex&, int) {
                events.push_back("record");
                throw Interrupted{};
            },
            [&] { events.push_back("begin"); },
            [&] { events.push_back("end"); });
    });
    require(events == std::vector<std::string>{"begin", "process", "record"},
            "Incomplete measured loop called its completion hook");

    events.clear();
    requireInterrupted([&] {
        vision::runImageSequence(1, 1, 1,
            [&](std::size_t) -> int { throw Interrupted{}; },
            [&](const vision::ImageRequestIndex&, int) { events.push_back("record"); },
            [&] { events.push_back("begin"); },
            [&] { events.push_back("end"); });
    });
    require(events.empty(), "Failed warmup reached measured hooks");

    requireInvalid([&] {
        vision::runImageSequence(0, 1, 1,
            [&](std::size_t) { events.push_back("process"); return 0; },
            [&](const vision::ImageRequestIndex&, int) { events.push_back("record"); },
            [&] { events.push_back("begin"); },
            [&] { events.push_back("end"); });
    }, "Invalid dimensions accepted with loop hooks");
    require(events.empty(), "Invalid dimensions invoked measured hooks");
}

void exceptionContracts() {
    std::vector<std::size_t> processed;
    std::vector<std::size_t> saved;
    requireInterrupted([&] {
        vision::runImageSequence(3, 5, 2,
            [&](std::size_t image) {
                processed.push_back(image);
                if (processed.size() == 2) throw Interrupted{};
                return image;
            },
            [&](const vision::ImageRequestIndex& index, std::size_t) {
                saved.push_back(index.request_index);
            });
    });
    require(processed == std::vector<std::size_t>{0, 1} && saved.empty(),
            "Warmup processing failure did not immediately stop without saves");

    processed.clear();
    saved.clear();
    requireInterrupted([&] {
        vision::runImageSequence(2, 1, 3,
            [&](std::size_t image) {
                processed.push_back(image);
                if (processed.size() == 4) throw Interrupted{};
                return image;
            },
            [&](const vision::ImageRequestIndex& index, std::size_t) {
                saved.push_back(index.request_index);
            });
    });
    require(processed == std::vector<std::size_t>{0, 0, 1, 0} &&
                saved == std::vector<std::size_t>{0, 1},
            "Measured processing failure saved a failed result or continued the sequence");

    processed.clear();
    saved.clear();
    requireInterrupted([&] {
        vision::runImageSequence(3, 2, 3,
            [&](std::size_t image) {
                processed.push_back(image);
                return image;
            },
            [&](const vision::ImageRequestIndex& index, std::size_t) {
                saved.push_back(index.request_index);
                if (saved.size() == 2) throw Interrupted{};
            });
    });
    require(processed == std::vector<std::size_t>{0, 1, 0, 1} &&
                saved == std::vector<std::size_t>{0, 1},
            "Save failure did not immediately stop processing");
}

void requireSummary(const std::vector<double>& values, double mean, double p50, double p95) {
    const auto summary = vision::summarizeImageMetric(values);
    require(std::abs(summary.mean_ms - mean) < 1e-12 && summary.p50_ms == p50 &&
                summary.p95_ms == p95,
            "Mean or nearest-rank percentiles are incorrect");
}

void statisticsContracts() {
    requireSummary({0}, 0, 0, 0);
    requireSummary({9, 1}, 5, 1, 9);
    requireSummary({9, 1, 5}, 5, 5, 9);
    requireSummary({10, 20, 3, 7, 1, 19, 2, 18, 4, 17,
                    5, 16, 6, 15, 8, 14, 9, 13, 11, 12}, 10.5, 10, 19);
    requireSummary({21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11,
                    10, 9, 8, 7, 6, 5, 4, 3, 2, 1}, 11, 11, 20);
    requireSummary({4, 4, 4, 4}, 4, 4, 4);
    const auto maximum = std::numeric_limits<double>::max();
    const auto large = vision::summarizeImageMetric({maximum, maximum});
    require(large.mean_ms == maximum && large.p50_ms == maximum && large.p95_ms == maximum,
            "Finite large timings overflowed the mean");
    requireInvalid([] { vision::summarizeImageMetric({}); }, "Empty timing set accepted");
    for (double invalid : {-1.0, std::numeric_limits<double>::quiet_NaN(),
                           std::numeric_limits<double>::infinity(),
                           -std::numeric_limits<double>::infinity()}) {
        requireInvalid([&] { vision::summarizeImageMetric({1, invalid, 3}); },
                       "Negative or nonfinite timing accepted");
    }
}

}  // namespace

int main() {
    try {
        optionsContracts();
        sequenceContracts();
        measuredLoopContracts();
        exceptionContracts();
        statisticsContracts();
        std::cout << "PASS: image sequence CLI, benchmark policy, overflow, shared-session ordering, "
                     "measured loop boundaries and destruction, warmup exclusion, "
                     "exception stopping and nearest-rank statistics\n";
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
