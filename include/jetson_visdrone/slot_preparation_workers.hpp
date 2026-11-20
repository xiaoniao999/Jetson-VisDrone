#pragma once

#include <array>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace jetson_visdrone {

// Two or four persistent CPU workers process disjoint image/tensor slots. A single
// preparation owner dispatches batches synchronously; no extra batch queue is
// introduced. run() joins all slot work before propagating an error or returning.
class SlotPreparationWorkers {
  public:
    explicit SlotPreparationWorkers(unsigned workers = 4) : workers_(workers) {
        if (workers != 2 && workers != 4)
            throw std::invalid_argument("Expected two or four preparation workers");
        try {
            for (unsigned worker = 0; worker < workers_; ++worker)
                threads_[worker] = std::thread([this, worker] { work(worker); });
        } catch (...) {
            stop();
            throw;
        }
    }

    ~SlotPreparationWorkers() {
        stop();
    }
    SlotPreparationWorkers(const SlotPreparationWorkers &) = delete;
    SlotPreparationWorkers &operator=(const SlotPreparationWorkers &) = delete;

    void run(std::function<void(unsigned)> job) {
        std::unique_lock<std::mutex> lock(mutex_);
        job_ = std::move(job);
        error_ = nullptr;
        remaining_ = workers_;
        ++generation_;
        changed_.notify_all();
        done_.wait(lock, [&] { return remaining_ == 0; });
        job_ = {};
        if (error_)
            std::rethrow_exception(error_);
    }

  private:
    void work(unsigned worker) {
        unsigned generation = 0;
        for (;;) {
            std::function<void(unsigned)> job;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                changed_.wait(lock, [&] { return stopped_ || generation_ != generation; });
                if (stopped_)
                    return;
                generation = generation_;
                job = job_;
            }
            std::exception_ptr error;
            // With two workers, ownership is {0,2} and {1,3}. Keep visiting
            // assigned slots after an exception so run() joins the whole batch.
            for (unsigned slot = worker; slot < 4; slot += workers_) {
                try {
                    job(slot);
                } catch (...) {
                    if (!error)
                        error = std::current_exception();
                }
            }
            std::lock_guard<std::mutex> lock(mutex_);
            if (error && !error_)
                error_ = error;
            if (--remaining_ == 0)
                done_.notify_one();
        }
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopped_ = true;
            changed_.notify_all();
        }
        for (auto &thread : threads_)
            if (thread.joinable())
                thread.join();
    }

    std::mutex mutex_;
    std::condition_variable changed_, done_;
    std::function<void(unsigned)> job_;
    std::exception_ptr error_;
    const unsigned workers_;
    unsigned remaining_ = 0, generation_ = 0;
    bool stopped_ = false;
    std::array<std::thread, 4> threads_;
};

} // namespace jetson_visdrone
