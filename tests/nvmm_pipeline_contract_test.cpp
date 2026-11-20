#include "jetson_visdrone/nvmm_mjpeg.hpp"
#include "jetson_visdrone/nvmm_preprocess.hpp"
#include "jetson_visdrone/tensorrt_executor_cuda.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace {
namespace fs = std::filesystem;
namespace jv = jetson_visdrone;

constexpr unsigned width = 640, height = 640, content_height = 360, pad_top = 140;
constexpr std::size_t plane = width * height;
constexpr std::size_t slot_values = 3 * plane;
constexpr std::size_t batch_values = 4 * slot_values;
constexpr std::size_t rgba_bytes = width * content_height * 4;
constexpr float gray = 114.0f / 255.0f;

void require(bool condition, const std::string &message) {
    if (!condition)
        throw std::runtime_error(message);
}

void require(bool condition, const char *message) {
    // Per-pixel checks must not allocate a temporary error string on success.
    if (!condition)
        throw std::runtime_error(message);
}

void cudaCheck(cudaError_t result, const char *operation) {
    if (result != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(result));
}

void exact(const float *actual, const float *expected, std::size_t count,
           const std::string &scope) {
    require(std::memcmp(actual, expected, count * sizeof(float)) == 0, scope);
}

void saveFloats(const fs::path &path, const float *values, std::size_t count) {
    std::ofstream file(path, std::ios::binary);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.write(reinterpret_cast<const char *>(values), count * sizeof(float));
}

struct PixelDifference {
    std::uint64_t count = 0, total = 0, swapped_total = 0;
    std::array<std::uint64_t, 256> histogram{};
    unsigned maximum = 0;

    void add(unsigned hardware, unsigned cpu, unsigned swapped) {
        const auto difference = static_cast<unsigned>(std::abs(int(hardware) - int(cpu)));
        ++count;
        total += difference;
        swapped_total += std::abs(int(hardware) - int(swapped));
        ++histogram[difference];
        maximum = std::max(maximum, difference);
    }

    unsigned p99() const {
        const auto target = (count * 99 + 99) / 100;
        std::uint64_t cumulative = 0;
        for (unsigned value = 0; value < histogram.size(); ++value) {
            cumulative += histogram[value];
            if (cumulative >= target)
                return value;
        }
        return 255;
    }

    void json(std::ostream &out) const {
        out << "{\"values\":" << count << ",\"mean_abs_error_byte\":"
            << double(total) / count << ",\"p99_abs_error_byte\":" << p99()
            << ",\"max_abs_error_byte\":" << maximum
            << ",\"red_blue_swapped_mean_abs_error_byte\":" << double(swapped_total) / count
            << '}';
    }
};

struct Checks {
    std::uint64_t tensor_values = 0, raw_values = 0, input_values = 0;
    std::uint64_t normalized_rgb_values = 0, normalization_non_bitexact = 0;
    std::uint64_t gray_values = 0, slot_preservation_values = 0;
    double max_normalization_error = 0;
    PixelDifference cpu_pixels;
};

void checkTensor(const std::vector<float> &tensor, unsigned valid_mask, Checks &checks) {
    require(tensor.size() == batch_values, "Wrong tensor extent");
    for (unsigned slot = 0; slot < 4; ++slot) {
        for (unsigned channel = 0; channel < 3; ++channel) {
            for (unsigned y = 0; y < height; ++y) {
                for (unsigned x = 0; x < width; ++x) {
                    const float actual = tensor[slot * slot_values + channel * plane + y * width + x];
                    require(std::isfinite(actual) && actual >= 0 && actual <= 1,
                            "Device tensor has nonfinite or out-of-range values");
                    ++checks.tensor_values;
                    if (!(valid_mask & (1u << slot)) || y < pad_top || y >= pad_top + content_height) {
                        require(std::memcmp(&actual, &gray, sizeof(float)) == 0,
                                "Gray slot or 114 letterbox border is incorrect");
                        ++checks.gray_values;
                    }
                }
            }
        }
    }
}

void checkRgbPacking(jv::NvmmBatchPreprocessor &prepared, const std::vector<float> &tensor,
                     const std::array<cv::Mat, 4> &cpu_images, Checks &checks) {
    std::vector<std::uint8_t> rgba(rgba_bytes);
    for (unsigned slot = 0; slot < 4; ++slot) {
        // Read the actual VIC output independently of the Tensor packer. The
        // expected channel/offset comes from RGB NCHW and the fixed letterbox,
        // not from a second invocation of the production CUDA packing kernel.
        prepared.copyRgbaToHost(slot, rgba.data(), rgba.size());
        cv::Mat resized;
        cv::resize(cpu_images[slot], resized, cv::Size(width, content_height), 0, 0,
                   cv::INTER_LINEAR);
        for (unsigned y = 0; y < content_height; ++y) {
            const auto *cpu = resized.ptr<cv::Vec3b>(y);
            for (unsigned x = 0; x < width; ++x) {
                for (unsigned channel = 0; channel < 3; ++channel) {
                    const auto byte = rgba[(y * width + x) * 4 + channel];
                    const float expected = static_cast<float>(byte) / 255.0f;
                    const float actual = tensor[slot * slot_values + channel * plane +
                                                (y + pad_top) * width + x];
                    const double error = std::abs(double(actual) - double(expected));
                    require(std::memcmp(&actual, &expected, sizeof(float)) == 0,
                            "RGBA-to-RGB NCHW layout or exact byte normalization mismatch");
                    ++checks.normalized_rgb_values;
                    checks.normalization_non_bitexact += std::memcmp(&actual, &expected, sizeof(float)) != 0;
                    checks.max_normalization_error = std::max(checks.max_normalization_error, error);

                    // Hardware JPEG/VIC and OpenCV have different pixel math.
                    // Report that difference in byte units; do not use equality
                    // here as a false guarantee of unchanged video AP.
                    checks.cpu_pixels.add(byte, cpu[x][2 - channel], cpu[x][channel]);
                }
            }
        }
    }
}

std::vector<float> download(jv::NvmmBatchPreprocessor &prepared) {
    std::vector<float> values(batch_values);
    prepared.copyToHost(values.data(), values.size());
    return values;
}

void compareInference(const std::string &label, jv::NvmmBatchPreprocessor &prepared,
                      const std::vector<float> &tensor, jv::TensorRTExecutor &executor,
                      jv::PinnedInputBuffer &pinned, const fs::path &output, Checks &checks) {
    std::copy(tensor.begin(), tensor.end(), pinned.data());
    if (!executor.cudaGraphEnabled()) {
        // One successful real request flushes deferred TensorRT initialization.
        // This is a numerical contract, not a warmed capacity measurement.
        executor.runWithPinnedInput(pinned);
        executor.enableCudaGraph();
    }

    saveFloats(output / (label + "_input.fp32.bin"), tensor.data(), tensor.size());
    executor.runWithPinnedInput(pinned);
    const std::vector<float> reference(executor.output(), executor.output() + executor.outputCount());
    require(std::all_of(reference.begin(), reference.end(), [](float value) { return std::isfinite(value); }),
            "Reference RAW output contains nonfinite values");

    jv::CudaInputWriter writer;
    writer.submit = [&prepared](float *destination, std::size_t count, cudaStream_t stream) {
        prepared.copyTo(destination, count, reinterpret_cast<void *>(stream));
    };
    executor.runWithCudaInput(writer);
    exact(executor.output(), reference.data(), reference.size(), label + ": device/pinned RAW mismatch");
    checks.raw_values += reference.size();
    saveFloats(output / (label + "_raw.fp32.bin"), executor.output(), reference.size());

    // Inspect the actual fixed Graph input after inference, so equality cannot
    // accidentally compare two host copies while the device consumed an old slot.
    std::vector<float> consumed(batch_values);
    executor.copyDeviceInputToHost(consumed.data(), consumed.size());
    exact(consumed.data(), tensor.data(), tensor.size(), label + ": device consumed a different batch");
    checks.input_values += tensor.size();
    std::cout << "PASS " << label << ": input and RAW exact across pinned/device paths\n" << std::flush;
}

struct Arguments {
    fs::path engine, inputs, output;
};

Arguments arguments(int argc, char **argv) {
    Arguments result;
    for (int index = 1; index < argc; index += 2) {
        require(index + 1 < argc, "Expected --engine PATH --inputs JPEG_DIRECTORY --output NEW_DIRECTORY");
        const std::string option(argv[index]);
        if (option == "--engine") result.engine = argv[index + 1];
        else if (option == "--inputs") result.inputs = argv[index + 1];
        else if (option == "--output") result.output = argv[index + 1];
        else throw std::invalid_argument("Unknown option: " + option);
    }
    require(!result.engine.empty() && !result.inputs.empty() && !result.output.empty(),
            "Expected --engine PATH --inputs JPEG_DIRECTORY --output NEW_DIRECTORY");
    return result;
}
} // namespace

int main(int argc, char **argv) {
    try {
        const auto args = arguments(argc, argv);
        require(!fs::exists(args.output), "Use a new output directory to preserve prior contract evidence");
        fs::create_directories(args.output);
        cudaCheck(cudaSetDevice(0), "cudaSetDevice");

        jv::TensorRTExecutor executor(args.engine.string(), jv::HostMemoryMode::Pinned, true);
        require(executor.inputShape() == std::vector<std::int64_t>({4, 3, 640, 640}),
                "Expected the fixed B4 attention Engine input");
        jv::PinnedInputBuffer pinned(batch_values);
        std::array<std::unique_ptr<jv::NvmmMjpegDecoder>, 4> decoders;
        for (auto &decoder : decoders)
            decoder = std::make_unique<jv::NvmmMjpegDecoder>();
        std::array<std::unique_ptr<jv::NvmmBatchPreprocessor>, 2> prepared;
        for (auto &slot : prepared)
            slot = std::make_unique<jv::NvmmBatchPreprocessor>();

        Checks checks;
        std::array<std::vector<float>, 2> previous_tensors;
        std::vector<float> first_slot_tensor;
        jv::DecodedVideoFrame retained;
        const std::array<const char *, 3> fixtures{"000000.jpg", "000123.jpg", "000240.jpg"};
        for (unsigned batch = 0; batch < fixtures.size(); ++batch) {
            std::array<jv::DecodedVideoFrame, 4> frames;
            std::array<const jv::DecodedVideoFrame *, 4> pointers{};
            std::array<cv::Mat, 4> cpu_images;
            for (unsigned slot = 0; slot < 4; ++slot) {
                const auto path = args.inputs / ("stream" + std::to_string(slot)) / fixtures[batch];
                std::ifstream file(path, std::ios::binary);
                require(bool(file), "Cannot open fixture: " + path.string());
                jv::MjpegPacket packet;
                packet.jpeg.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
                packet.capture_id = batch * 4 + slot;
                packet.received_raw_ns = jv::videoMonotonicRawNs();
                cpu_images[slot] = cv::imdecode(packet.jpeg, cv::IMREAD_COLOR);
                require(cpu_images[slot].cols == 1280 && cpu_images[slot].rows == 720,
                        "Expected 720p JPEG fixture");
                frames[slot] = decoders[slot]->decode(packet);
                require(frames[slot].frame_id == packet.capture_id && frames[slot].native_frame &&
                            frames[slot].bgr.empty(), "Hardware frame identity/ownership mismatch");

                // Packet reuse must not invalidate a decoded frame. At most
                // one old frame and the current frame are retained per decoder.
                std::fill(packet.jpeg.begin(), packet.jpeg.end(), 0);
                pointers[slot] = &frames[slot];
            }

            const unsigned active = batch % 2, other = 1 - active;
            prepared[active]->prepare(pointers, 15);
            auto tensor = download(*prepared[active]);
            checkTensor(tensor, 15, checks);
            checkRgbPacking(*prepared[active], tensor, cpu_images, checks);
            if (!previous_tensors[other].empty()) {
                const auto untouched = download(*prepared[other]);
                exact(untouched.data(), previous_tensors[other].data(), batch_values,
                      "Preparing one slot overwrote the other slot");
                require(std::memcmp(tensor.data(), untouched.data(), batch_values * sizeof(float)) != 0,
                        "Fixtures did not exercise different prepared batches");
                checks.slot_preservation_values += batch_values;
            }
            compareInference("batch" + std::to_string(batch), *prepared[active], tensor,
                             executor, pinned, args.output, checks);
            previous_tensors[active] = tensor;
            if (batch == 0) {
                retained = frames[0];
                first_slot_tensor.assign(tensor.begin(), tensor.begin() + slot_values);
            }
        }

        // Exercise the real deadline-repair operation on two slots. Unexpired
        // slots and the independently prepared buffer must remain unchanged.
        auto patched_expected = previous_tensors[0];
        for (unsigned slot : {1u, 3u})
            std::fill_n(patched_expected.data() + slot * slot_values, slot_values, gray);
        prepared[0]->patchGray(10);
        const auto patched = download(*prepared[0]);
        exact(patched.data(), patched_expected.data(), batch_values, "Gray repair changed the wrong slots");
        const auto other = download(*prepared[1]);
        exact(other.data(), previous_tensors[1].data(), batch_values, "Gray repair changed the other buffer");
        checks.slot_preservation_values += batch_values;
        checkTensor(patched, 5, checks);
        compareInference("patched", *prepared[0], patched, executor, pinned, args.output, checks);

        // The first surface has survived two later JPEG decodes in its decoder.
        // Re-prepare it with three invalid slots: old pixels must remain exact,
        // and invalid slots must become gray without borrowing a stale frame.
        std::array<const jv::DecodedVideoFrame *, 4> retained_only{&retained, nullptr, nullptr, nullptr};
        prepared[1]->prepare(retained_only, 1);
        const auto replay = download(*prepared[1]);
        exact(replay.data(), first_slot_tensor.data(), slot_values, "Retained native surface was overwritten");
        checkTensor(replay, 1, checks);
        compareInference("retained", *prepared[1], replay, executor, pinned, args.output, checks);

        // The real fixtures must actually distinguish RGB from BGR. This only
        // catches a gross channel reversal; it is not an image-quality or AP gate.
        require(checks.cpu_pixels.total < checks.cpu_pixels.swapped_total,
                "Fixture RGB order is not closer to OpenCV than reversed R/B channels");

        std::ofstream report(args.output / "report.json");
        report.exceptions(std::ios::badbit | std::ios::failbit);
        report << std::setprecision(12)
               << "{\"passed\":true,\"engine\":" << std::quoted(args.engine.string())
               << ",\"images\":12,\"prepared_buffers\":2,\"inference_cases\":5"
               << ",\"graph_enabled\":" << (executor.cudaGraphEnabled() ? "true" : "false")
               << ",\"input_values_exact\":" << checks.input_values
               << ",\"raw_values_exact\":" << checks.raw_values
               << ",\"tensor_values_finite_in_range\":" << checks.tensor_values
               << ",\"rgb_values_checked\":" << checks.normalized_rgb_values
               << ",\"rgb_pack_and_normalization_bitexact\":true"
               << ",\"rgb_vs_bgr_fixture_check\":true"
               << ",\"normalization_non_bitexact_values\":" << checks.normalization_non_bitexact
               << ",\"maximum_normalization_error\":" << checks.max_normalization_error
               << ",\"gray_values_exact\":" << checks.gray_values
               << ",\"unmodified_other_buffer_values_exact\":" << checks.slot_preservation_values
               << ",\"retained_surface_values_exact\":" << slot_values
               << ",\"nvmm_vic_vs_opencv_content_pixels\":";
        checks.cpu_pixels.json(report);
        report << ",\"same_tensor_raw_equivalence_only\":true,\"pixel_equality_required\":false,"
                  "\"accuracy_retested\":false,\"performance_measurement\":false}\n";
        std::cout << "PASS: native surfaces, RGB/letterbox, prepared-slot isolation and five Graph RAW cases\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "NVMM contract failed: " << error.what() << '\n';
        return 1;
    }
}
