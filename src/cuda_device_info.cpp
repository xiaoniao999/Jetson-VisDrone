#include <cuda_runtime_api.h>

#include <charconv>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {

void checkCuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

std::string jsonString(const char* value) {
    std::ostringstream output;
    output << '"';
    for (const unsigned char character : std::string(value)) {
        switch (character) {
        case '"': output << "\\\""; break;
        case '\\': output << "\\\\"; break;
        case '\b': output << "\\b"; break;
        case '\f': output << "\\f"; break;
        case '\n': output << "\\n"; break;
        case '\r': output << "\\r"; break;
        case '\t': output << "\\t"; break;
        default:
            if (character < 0x20) {
                output << "\\u00" << std::hex << std::setw(2) << std::setfill('0')
                       << static_cast<unsigned int>(character) << std::dec;
            } else {
                output << static_cast<char>(character);
            }
        }
    }
    output << '"';
    return output.str();
}

int deviceIndex(int argc, char* argv[]) {
    if (argc > 2) throw std::invalid_argument("Usage: cuda_device_info [device-index]");
    if (argc == 1) return 0;
    const std::string text = argv[1];
    int device = -1;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), device);
    if (text.empty() || parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() || device < 0) {
        throw std::invalid_argument("Device index must be a nonnegative integer");
    }
    return device;
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        const int device = deviceIndex(argc, argv);
        int count = 0;
        checkCuda(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
        if (count == 0) throw std::runtime_error("No CUDA devices available");
        if (device >= count) throw std::runtime_error("Device index is outside the available CUDA devices");
        checkCuda(cudaSetDevice(device), "cudaSetDevice");
        cudaDeviceProp properties{};
        checkCuda(cudaGetDeviceProperties(&properties, device), "cudaGetDeviceProperties");
        if (properties.major <= 0 || properties.minor < 0) {
            throw std::runtime_error("CUDA reported an invalid compute capability");
        }
        int runtime_version = 0;
        int driver_version = 0;
        checkCuda(cudaRuntimeGetVersion(&runtime_version), "cudaRuntimeGetVersion");
        checkCuda(cudaDriverGetVersion(&driver_version), "cudaDriverGetVersion");
        std::cout << "{\n  \"device_index\": " << device
                  << ",\n  \"name\": " << jsonString(properties.name)
                  << ",\n  \"compute_major\": " << properties.major
                  << ",\n  \"compute_minor\": " << properties.minor
                  << ",\n  \"cuda_architecture\": \"" << properties.major << properties.minor
                  << "\",\n  \"runtime_version\": " << runtime_version
                  << ",\n  \"driver_version\": " << driver_version << "\n}\n";
        if (!std::cout) throw std::runtime_error("Cannot write CUDA device information");
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
