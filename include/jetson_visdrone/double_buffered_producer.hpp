#pragma once
#include <array>
#include <condition_variable>
#include <deque>
#include <exception>
#include <functional>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>

namespace jetson_visdrone {
// Single producer/consumer, exactly two reusable objects. A consumer lease is
// never writable by the producer until released. The source cancellation
// callback must unblock a pending produce() call before destruction can join.
template<class T> class DoubleBufferedProducer {
public:
    class Lease {
    public:
        Lease(DoubleBufferedProducer* owner, unsigned index): owner_(owner), index_(index) {}
        Lease(const Lease&)=delete;
        Lease& operator=(const Lease&)=delete;
        Lease(Lease&& other) noexcept: owner_(std::exchange(other.owner_,nullptr)),index_(other.index_) {}
        Lease& operator=(Lease&& other) noexcept {
            if(this!=&other) {if(owner_) owner_->release(index_); owner_=std::exchange(other.owner_,nullptr); index_=other.index_;}
            return *this;
        }
        ~Lease() {if(owner_) owner_->release(index_);}
        T& value() {return owner_->buffers_[index_];}
    private:
        DoubleBufferedProducer* owner_; unsigned index_;
    };
    DoubleBufferedProducer(std::array<T,2> buffers, std::function<bool(T&)> produce,
                           std::function<void()> cancel_source)
        : buffers_(std::move(buffers)), produce_(std::move(produce)), cancel_source_(std::move(cancel_source)),
          thread_([this]{work();}) {}
    DoubleBufferedProducer(const DoubleBufferedProducer&)=delete;
    DoubleBufferedProducer& operator=(const DoubleBufferedProducer&)=delete;
    ~DoubleBufferedProducer() {cancel(); thread_.join();}
    void cancel() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if(stopped_) return;
            stopped_=true; changed_.notify_all();
        }
        cancel_source_();
    }
    std::optional<Lease> next() {
        std::unique_lock<std::mutex> lock(mutex_);
        changed_.wait(lock,[&]{return stopped_ || error_ || !ready_.empty() || done_;});
        if(error_) std::rethrow_exception(error_);
        if(stopped_ || ready_.empty()) return std::nullopt;
        auto index=ready_.front(); ready_.pop_front();
        return std::optional<Lease>(std::in_place,this,index);
    }
private:
    void release(unsigned index) {
        std::lock_guard<std::mutex> lock(mutex_); free_.push_back(index); changed_.notify_all();
    }
    void work() {
        try {
            for(;;) {
                unsigned index;
                {
                    std::unique_lock<std::mutex> lock(mutex_);
                    changed_.wait(lock,[&]{return stopped_ || !free_.empty();});
                    if(stopped_) return;
                    index=free_.front(); free_.pop_front();
                }
                const bool available=produce_(buffers_[index]);
                std::lock_guard<std::mutex> lock(mutex_);
                if(stopped_) return;
                if(!available) {done_=true; changed_.notify_all(); return;}
                ready_.push_back(index); changed_.notify_all();
            }
        } catch(...) {
            std::lock_guard<std::mutex> lock(mutex_); error_=std::current_exception(); changed_.notify_all();
        }
    }
    std::array<T,2> buffers_;
    std::function<bool(T&)> produce_;
    std::function<void()> cancel_source_;
    std::mutex mutex_; std::condition_variable changed_;
    std::deque<unsigned> free_{0,1}, ready_;
    bool stopped_=false,done_=false;
    std::exception_ptr error_;
    std::thread thread_; // Start only after all shared state has been initialized.
};
}
