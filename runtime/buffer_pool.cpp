#include "jetson_visdrone/buffer_pool.hpp"
#include "cuda_check.hpp"

#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace jetson_visdrone {
namespace {

std::size_t byteCount(std::size_t count) {
    if (count == 0 || count > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
        throw std::invalid_argument("Buffer element count is zero or too large");
    }
    return count * sizeof(float);
}

// Allocate after construction so partial failures still run this destructor.
struct Slot {
    Slot() = default;
    Slot(const Slot &) = delete;
    Slot &operator=(const Slot &) = delete;

    std::vector<float> pageable_input;
    std::vector<float> pageable_output;
    void *pinned_input = nullptr;
    void *pinned_output = nullptr;
    void *device_input = nullptr;
    void *device_output = nullptr;
    bool leased = false;

    ~Slot() {
        if (device_output)
            cudaFree(device_output);
        if (device_input)
            cudaFree(device_input);
        if (pinned_output)
            cudaFreeHost(pinned_output);
        if (pinned_input)
            cudaFreeHost(pinned_input);
    }

    void allocate(std::size_t input_count, std::size_t output_count, HostMemoryMode mode,
                  bool allocate_host_input) {
        const auto input_bytes = byteCount(input_count);
        const auto output_bytes = byteCount(output_count);
        if (mode == HostMemoryMode::Pinned) {
            if (allocate_host_input)
                detail::checkCuda(cudaMallocHost(&pinned_input, input_bytes),
                                  "cudaMallocHost input");
            detail::checkCuda(cudaMallocHost(&pinned_output, output_bytes),
                              "cudaMallocHost output");
        } else {
            if (allocate_host_input)
                pageable_input.resize(input_count);
            pageable_output.resize(output_count);
        }
        detail::checkCuda(cudaMalloc(&device_input, input_bytes), "cudaMalloc input");
        detail::checkCuda(cudaMalloc(&device_output, output_bytes), "cudaMalloc output");
    }

    float *hostInput() {
        return pinned_input ? static_cast<float *>(pinned_input)
                            : (pageable_input.empty() ? nullptr : pageable_input.data());
    }
    float *hostOutput() {
        return pinned_output ? static_cast<float *>(pinned_output) : pageable_output.data();
    }
};

} // namespace

struct BufferPool::State {
    std::vector<std::unique_ptr<Slot>> slots;
};

BufferPool::BufferPool(std::size_t input_count, std::size_t output_count, HostMemoryMode mode,
                       std::size_t capacity, bool allocate_host_input)
    : state_(std::make_shared<State>()) {
    byteCount(input_count);
    byteCount(output_count);
    if (capacity == 0) {
        throw std::invalid_argument("Buffer pool capacity must be greater than zero");
    }
    if (mode != HostMemoryMode::Pageable && mode != HostMemoryMode::Pinned) {
        throw std::invalid_argument("Unknown host memory mode");
    }
    state_->slots.reserve(capacity);
    for (std::size_t i = 0; i < capacity; ++i) {
        auto slot = std::make_unique<Slot>();
        slot->allocate(input_count, output_count, mode, allocate_host_input);
        state_->slots.push_back(std::move(slot));
    }
}

BufferPool::~BufferPool() = default;

BufferPool::Lease BufferPool::acquire() {
    for (std::size_t i = 0; i < state_->slots.size(); ++i) {
        if (!state_->slots[i]->leased) {
            state_->slots[i]->leased = true;
            return Lease(state_, i);
        }
    }
    throw std::runtime_error("Buffer pool exhausted");
}

std::size_t BufferPool::capacity() const noexcept {
    return state_->slots.size();
}

std::size_t BufferPool::available() const noexcept {
    std::size_t count = 0;
    for (const auto &slot : state_->slots) {
        if (!slot->leased)
            ++count;
    }
    return count;
}

BufferPool::Lease::Lease(std::shared_ptr<State> state, std::size_t index) noexcept
    : state_(std::move(state)), index_(index) {}

BufferPool::Lease::~Lease() {
    release();
}

BufferPool::Lease::Lease(Lease &&other) noexcept
    : state_(std::move(other.state_)), index_(other.index_) {}

BufferPool::Lease &BufferPool::Lease::operator=(Lease &&other) noexcept {
    if (this != &other) {
        release();
        state_ = std::move(other.state_);
        index_ = other.index_;
    }
    return *this;
}

void BufferPool::Lease::release() noexcept {
    if (state_) {
        state_->slots[index_]->leased = false;
        state_.reset();
    }
}

void BufferPool::Lease::requireValid() const {
    if (!state_)
        throw std::logic_error("Buffer lease is empty or moved from");
}

float *BufferPool::Lease::hostInput() const {
    requireValid();
    return state_->slots[index_]->hostInput();
}

float *BufferPool::Lease::hostOutput() const {
    requireValid();
    return state_->slots[index_]->hostOutput();
}

void *BufferPool::Lease::deviceInput() const {
    requireValid();
    return state_->slots[index_]->device_input;
}

void *BufferPool::Lease::deviceOutput() const {
    requireValid();
    return state_->slots[index_]->device_output;
}

} // namespace jetson_visdrone
