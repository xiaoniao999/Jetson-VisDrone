#include "jetson_visdrone/double_buffered_producer.hpp"
#include <algorithm>
#include <atomic>
#include <future>
#include <iostream>
#include <stdexcept>
#include <vector>
using jetson_visdrone::DoubleBufferedProducer;
void require(bool b) {if(!b) throw std::runtime_error("Double-buffer ownership test failed");}
int main() {
    std::atomic<unsigned> produced{0};
    {
        DoubleBufferedProducer<std::vector<int>> pipeline(
            {std::vector<int>(1024),std::vector<int>(1024)},
            [&](auto& buffer) {auto n=produced.load(); if(n==20)return false;
                std::fill(buffer.begin(),buffer.end(),n); ++produced; return true;},[]{});
        for(unsigned n=0;n<20;++n) {
            auto lease=pipeline.next(); require(bool(lease));
            auto& buffer=lease->value();
            if(n==0) {
                // Hold current while producer fills the other. It must then
                // stop, not recycle the leased buffer even with a slow consumer.
                while(produced.load()<2) std::this_thread::yield();
                std::this_thread::sleep_for(std::chrono::milliseconds(15));
                require(produced.load()==2);
            }
            require(std::all_of(buffer.begin(),buffer.end(),[&](int v){return v==int(n);}));
        }
        require(!pipeline.next());
    }
    {
        DoubleBufferedProducer<int> broken({0,0},[](int&)->bool{throw std::runtime_error("producer");},[]{});
        bool caught=false;try{broken.next();}catch(const std::runtime_error&){caught=true;}require(caught);
    }
    std::promise<void> entered, cancelled;
    auto stop=cancelled.get_future();
    {
        DoubleBufferedProducer<int> waiting({0,0},[&](int&){entered.set_value();stop.wait();return false;},
                                           [&]{cancelled.set_value();});
        entered.get_future().wait();
        // Destructor must cancel the blocked source before joining.
    }
    {
        // Two linked stages: input ownership is held through delivery, but is
        // released immediately afterward so preparation overlaps the next job.
        struct Result {std::optional<DoubleBufferedProducer<int>::Lease> input; int snapshot=-1;};
        unsigned n=0;
        DoubleBufferedProducer<int> input({0,0},[&](int& value){if(n==30)return false;value=n++;return true;},[]{});
        DoubleBufferedProducer<Result> output({Result{},Result{}},[&](Result& value){
            value.input.reset(); value.input=input.next(); if(!value.input)return false;
            value.snapshot=value.input->value(); return true;
        },[&]{input.cancel();});
        for(int i=0;i<30;++i) {
            auto value=output.next();require(bool(value));
            require(value->value().snapshot==i && value->value().input->value()==i);
            value->value().input.reset();
        }
        require(!output.next());
    }
    {
        // A downstream cancellation must wake a thread blocked in upstream next.
        std::promise<void> producing,stop_source;
        auto stop_signal=stop_source.get_future();
        DoubleBufferedProducer<int> input({0,0},[&](int&){producing.set_value();stop_signal.wait();return false;},
                                           [&]{stop_source.set_value();});
        producing.get_future().wait();
        DoubleBufferedProducer<int> output({0,0},[&](int&){auto lease=input.next();return bool(lease);},[&]{input.cancel();});
        output.cancel(); output.cancel(); require(!output.next());
    }
    std::cout<<"20 alternating batches + 30 linked-stage snapshots: ownership, FIFO, EOS, exception and cascade cancellation passed\n";
}
