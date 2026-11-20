#pragma once

#include <cstddef>
#include <memory>

namespace jetson_visdrone {

enum class HostMemoryMode { Pageable, Pinned };

// A fixed-shape pool. All host/device allocations happen at construction.
// Serial use only: a lease must not be reused/released while GPU work uses it.
class BufferPool {
    struct State;

  public:
    class Lease {
      public:
        Lease() noexcept = default;
        ~Lease();
        Lease(const Lease &) = delete;
        Lease &operator=(const Lease &) = delete;
        Lease(Lease &&other) noexcept;
        Lease &operator=(Lease &&other) noexcept;

        // Null when construction explicitly omitted owned host input storage.
        float *hostInput() const;
        float *hostOutput() const;
        void *deviceInput() const;
        void *deviceOutput() const;

      private:
        friend class BufferPool;
        Lease(std::shared_ptr<State> state, std::size_t index) noexcept;
        void release() noexcept;
        void requireValid() const;

        // Keep allocations alive even if the pool owner is destroyed first.
        std::shared_ptr<State> state_;
        std::size_t index_ = 0;
    };

    BufferPool(std::size_t input_count, std::size_t output_count, HostMemoryMode mode,
               std::size_t capacity = 1, bool allocate_host_input = true);
    ~BufferPool();
    BufferPool(const BufferPool &) = delete;
    BufferPool &operator=(const BufferPool &) = delete;
    BufferPool(BufferPool &&) = delete;
    BufferPool &operator=(BufferPool &&) = delete;

    // Acquire an existing slot; throws when every slot is leased.
    Lease acquire();
    std::size_t capacity() const noexcept;
    std::size_t available() const noexcept;

  private:
    std::shared_ptr<State> state_;
};

} // namespace jetson_visdrone
