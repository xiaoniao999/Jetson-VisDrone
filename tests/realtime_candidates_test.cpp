#include "jetson_visdrone/realtime_candidates.hpp"
#include "jetson_visdrone/video_schedule.hpp"
#include <iostream>
#include <map>
#include <string>
using namespace jetson_visdrone;
void require(bool b){if(!b)throw std::runtime_error("Realtime policy contract failed");}
struct Frame {int id;};
int main(){
    std::int64_t clock=0;std::map<int,std::string> terminal;std::map<int,int> selections;
    auto outcome=[&](unsigned,const Frame& f,const char* reason,std::int64_t){require(!terminal.count(f.id));terminal[f.id]=reason;};
    RealtimeCandidates<Frame> q(2,[&]{return clock;},outcome,[&](unsigned,const Frame& f,std::uint64_t,std::int64_t){require(++selections[f.id]==1);});
    q.publish(0,{0});q.publish(0,{1});require(terminal[0]=="planned_skip");
    require(q.sample(0,0)==1);require(q.sample(1,1)==0);
    q.publish(0,{2});q.sample(2,2);require(terminal[1]=="overload_drop");
    q.publish(1,{10});q.sample(3,3);auto held=q.pop();require(held->mask==3 && held->slots[0]->frame->id==2);
    q.publish(0,{3});q.sample(4,4);q.publish(0,{4});q.sample(5,5);
    require(held->slots[0]->frame->id==2 && terminal[3]=="overload_drop");
    clock=10000006;auto partial=q.pop();require(partial->mask==1 && partial->slots[0]->frame->id==4);
    q.publish(1,{11});q.finishSampling();q.finishSource(0);q.finishSource(1);require(!q.pop());require(terminal[11]=="planned_skip");
    require(!realtimeExpired(10,150000010,150000000));require(realtimeExpired(10,150000011,150000000));
    require(!realtimeExpired(0,200000000,200000000));require(realtimeExpired(0,200000001,200000000));
    VideoReleasePlan source{100,336,24},sample{100,168,12};
    for(unsigned i=0;i<168;++i)require(source.releaseNs(2*i)==sample.releaseNs(i));
    RealtimeCandidates<Frame> cancelled(1,[&]{return clock;},outcome,[](auto&&...){ });cancelled.cancel();require(!cancelled.pop());
    // Capture can finish after the preparation consumer has observed EOS.
    // A late decoder failure must not turn into a successful completed run.
    q.fail(std::make_exception_ptr(std::runtime_error("late decoder failure")));
    bool late_failure = false;
    try { q.rethrowError(); } catch (const std::runtime_error&) { late_failure = true; }
    require(late_failure);
    std::cout<<"24/12 fixed grids, latest unique selection, replacement, immutable in-flight ownership, partial mask, expiry boundaries, EOS/cancel passed\n";
}
