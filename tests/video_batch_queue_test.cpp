#include "jetson_visdrone/video_batch_queue.hpp"
#include <atomic>
#include <future>
#include <iostream>
using Queue = jetson_visdrone::VideoBatchQueue<int>;
void require(bool b) { if (!b) throw std::runtime_error("batch queue contract failed"); }
std::int64_t now() { return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main() {
    Queue q(4, 2, 20000000, now);
    for (unsigned s=0; s<4; ++s) { q.push(s, 100*s); q.push(s, 100*s+1); }
    auto b=q.pop(); require(b && b->mask==15);
    for(unsigned s=0;s<4;++s) require(b->slots[s]->frame==int(100*s));
    b=q.pop(); for(unsigned s=0;s<4;++s) require(b->slots[s]->frame==int(100*s+1));
    for(unsigned s=0;s<4;++s) q.close(s);
    require(!q.pop());
    Queue partial(2,2,20000000,now); partial.push(1,42);
    auto begin=now(); b=partial.pop();
    require(b && b->mask==2 && b->slots[1]->frame==42 && now()-begin>=15000000);
    Queue bounded(1,1,0,now); bounded.push(0,1);
    std::promise<void> started;
    auto task=std::async(std::launch::async,[&]{started.set_value(); return bounded.push(0,2);});
    started.get_future().wait(); require(task.wait_for(std::chrono::milliseconds(10))==std::future_status::timeout);
    require(bounded.pop()->slots[0]->frame==1); require(task.get());
    bounded.close(0); require(bounded.pop()->slots[0]->frame==2); require(!bounded.pop());
    require(bounded.highwater()[0]==1);
    Queue failed(1,1,0,now); failed.fail(std::make_exception_ptr(std::runtime_error("worker")));
    bool threw=false; try { failed.pop(); } catch (const std::runtime_error&) { threw=true; } require(threw);
    Queue cancelled(1,1,0,now); cancelled.cancel(); require(!cancelled.push(0,1) && !cancelled.pop());
    std::cout << "FIFO, slots, deadline, bounded backpressure, drain and failure passed\n";
}
