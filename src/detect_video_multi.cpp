#include "jetson_visdrone/tensorrt_executor.hpp"
#include "jetson_visdrone/video_decoder.hpp"
#include "jetson_visdrone/video_batch_queue.hpp"
#include "detection_output.hpp"
#include "reusable_image_preprocess.hpp"
#include "jetson_visdrone/double_buffered_producer.hpp"
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <set>
#include <thread>

namespace {
using namespace jetson_visdrone;
using Queue = VideoBatchQueue<DecodedVideoFrame>;
struct Stream { unsigned id; std::string video; };
struct Options {
    std::string engine, output, preparation_mode="overlap", input_mode="copy", result_mode="inline";
    std::vector<Stream> streams;
    unsigned frames=0, warmup=5, wait_ms=20, diagnostic_batches=0;
    bool diagnostic=false;
};
unsigned number(const char* arg) {
    const std::string s(arg); std::size_t end=0;
    auto n=std::stoul(s,&end);
    if(s.empty() || s[0]=='-' || end!=s.size() || n>1000000) throw std::invalid_argument("Invalid number");
    return static_cast<unsigned>(n);
}
Options parse(int argc,char**argv) {
    Options o;
    for(int i=1;i<argc;++i) {
        std::string a=argv[i];
        if(a=="--diagnostic-first") {o.diagnostic=true;continue;}
        if(i+1>=argc) throw std::invalid_argument("Missing option value");
        if(a=="--engine") o.engine=argv[++i];
        else if(a=="--output") o.output=argv[++i];
        else if(a=="--input-mode") o.input_mode=argv[++i];
        else if(a=="--result-mode") o.result_mode=argv[++i];
        else if(a=="--preparation-mode") o.preparation_mode=argv[++i];
        else if(a=="--diagnostic-batches") o.diagnostic_batches=number(argv[++i]);
        else if(a=="--frames") o.frames=number(argv[++i]);
        else if(a=="--warmup") o.warmup=number(argv[++i]);
        else if(a=="--batch-wait-ms") o.wait_ms=number(argv[++i]);
        else if(a=="--stream") {
            const auto id=number(argv[++i]);
            if(i+1>=argc) throw std::invalid_argument("--stream needs ID PATH");
            o.streams.push_back({id,argv[++i]});
        } else throw std::invalid_argument("Unknown option: "+a);
    }
    std::set<unsigned> ids;
    for(auto& s:o.streams) ids.insert(s.id);
    if(o.engine.empty() || o.output.empty() || !o.frames || o.streams.size()<2 || o.streams.size()>4 ||
       ids.size()!=o.streams.size() || o.wait_ms>1000 || o.warmup>1000 || o.diagnostic_batches>16 ||
       (o.preparation_mode!="baseline" && o.preparation_mode!="reuse" && o.preparation_mode!="overlap"))
        throw std::invalid_argument("Required: --engine PATH --output NEW_DIR --frames N --stream ID PATH (2..4 unique streams)");
    if((o.input_mode!="copy" && o.input_mode!="direct") ||
       (o.result_mode!="inline" && o.result_mode!="overlap") ||
       (o.result_mode=="overlap" && o.preparation_mode!="overlap"))
        throw std::invalid_argument("Use input-mode copy|direct; result-mode inline|overlap (requires preparation overlap)");
    if(o.diagnostic) o.diagnostic_batches=std::max(1u,o.diagnostic_batches);
    return o;
}
void raw(const std::filesystem::path& p,const float* data,std::size_t n) {
    std::ofstream f(p,std::ios::binary); f.exceptions(std::ios::failbit|std::ios::badbit);
    f.write(reinterpret_cast<const char*>(data),n*sizeof(float));
}
struct CpuBatchInput {
    std::vector<float> pageable;
    std::unique_ptr<PinnedInputBuffer> pinned;
    CpuBatchInput(std::size_t count,bool direct) {
        if(direct && count) pinned=std::make_unique<PinnedInputBuffer>(count);
        else pageable.resize(count);
        if(count) std::fill(begin(),end(),114.0f/255.0f);
    }
    float* data() {return pinned ? pinned->data() : pageable.data();}
    std::size_t size() const {return pinned ? pinned->size() : pageable.size();}
    float* begin() {return data();}
    float* end() {return size() ? data()+size() : data();}
};
struct PreparedBatch {
    Queue::Batch batch;
    CpuBatchInput input;
    vision::ImagePreprocessScratch scratch;
    std::array<std::int64_t,4> preprocess_begin{},preprocess_end{};
    std::int64_t prepared_ns=0;
    unsigned real=0, buffer_id=0;
    PreparedBatch(std::size_t count,unsigned id,bool direct):input(count,direct),buffer_id(id) {}
};
using PreparedPipeline=DoubleBufferedProducer<PreparedBatch>;
struct CompletedBatch {
    std::optional<PreparedPipeline::Lease> input_lease;
    PreparedBatch* prepared=nullptr;
    std::vector<float> output,device_input;
    InferenceTiming timing{};
    std::uint64_t batch_id=0;
    unsigned buffer_id;
    std::int64_t copy_begin=0,ready=0,submit=0,complete=0,snapshot_end=0;
    CompletedBatch(std::size_t count,unsigned id):output(count),buffer_id(id) {}
};
using ResultPipeline=DoubleBufferedProducer<CompletedBatch>;
struct Workers {
    Queue& queue; std::vector<std::thread> threads;
    ~Workers() {queue.cancel();for(auto& t:threads) if(t.joinable()) t.join();}
    void join() {for(auto& t:threads) if(t.joinable()) t.join();}
};
}
int main(int argc,char**argv) {
    try {
        const auto o=parse(argc,argv);
        const std::filesystem::path out(o.output);
        if(!std::filesystem::create_directory(out)) throw std::runtime_error("Use a new output directory");
        const auto load_begin=videoMonotonicRawNs();
        TensorRTExecutor executor(o.engine,HostMemoryMode::Pinned);
        if(executor.inputShape()!=std::vector<std::int64_t>{4,3,640,640} ||
           executor.outputShape()!=std::vector<std::int64_t>{4,15,8400}) throw std::runtime_error("Frozen B4 shape mismatch");
        const auto load_end=videoMonotonicRawNs();
        constexpr std::size_t in_size=3*640*640, out_size=15*8400;
        constexpr float gray=114.0f/255.0f;
        std::array<PreparedBatch,2> storage{PreparedBatch(executor.inputCount(),0,o.input_mode=="direct"),
            PreparedBatch(o.preparation_mode=="overlap" ? executor.inputCount() : 0,1,o.input_mode=="direct")};
        executor.prepareInput(storage[0].input.data(),storage[0].input.size());
        for(unsigned i=0;i<o.warmup;++i) executor.run();
        const auto warmup_end=videoMonotonicRawNs();
        std::ofstream frames(out/"frames.csv"), batches(out/"batches.csv"), detections(out/"detections.jsonl");
        for(auto* f:{&frames,&batches,&detections}) { f->exceptions(std::ios::failbit|std::ios::badbit); *f<<std::setprecision(17); }
        frames<<"stream_id,slot,frame_id,batch_id,valid_mask,pts_ns,scheduled_release_ns,decoder_submit_ns,decoder_output_ns,sample_available_ns,read_end_ns,queue_enqueue_ns,batch_selected_ns,queue_depth_at_selection,preprocess_begin_ns,preprocess_end_ns,batch_ready_ns,inference_submit_ns,inference_complete_ns,postprocess_end_ns,result_available_ns,detections,due_frames_at_delivery,undelivered_due_after_delivery,cpu_prepare_end_ns,pinned_copy_begin_ns,preparation_buffer_id,output_snapshot_end_ns,result_begin_ns,result_buffer_id\n";
        batches<<"batch_id,valid_mask,real_frames,reason,batch_selected_ns,batch_ready_ns,inference_submit_ns,inference_complete_ns,h2d_ms,gpu_inference_ms,d2h_ms,cpu_prepare_end_ns,pinned_copy_begin_ns,preparation_buffer_id,output_snapshot_end_ns,result_begin_ns,result_buffer_id\n";
        const VideoReleasePlan plan{videoMonotonicRawNs()+200000000LL,o.frames,15};
        Queue queue(o.streams.size(),2,o.wait_ms*1000000LL,videoMonotonicRawNs);
        std::array<unsigned,4> decoded{},delivered{};
        std::array<std::string,4> decoder_caps{},app_caps{};
        Workers workers{queue,{}}; // Join before the per-stream state is destroyed, also on errors.
        for(unsigned s=0;s<o.streams.size();++s) workers.threads.emplace_back([&,s] {
            try {
                VideoDecoder decoder(o.streams[s].video,VideoDecodeBackend::Jetson,10000,plan);
                for(unsigned i=0;i<o.frames;++i) {
                    DecodedVideoFrame f;
                    if(!decoder.read(f)) throw std::runtime_error("Early EOF");
                    if(f.frame_id!=i || f.scheduled_release_ns!=plan.releaseNs(i) || f.width!=1280 || f.height!=720)
                        throw std::runtime_error("Frame identity/schedule/geometry mismatch");
                    ++decoded[s];
                    if(!queue.push(s,std::move(f))) return;
                }
                decoder_caps[s]=decoder.decoderOutputCaps(); app_caps[s]=decoder.applicationCaps();
                queue.close(s);
            } catch(...) {queue.fail(std::current_exception());}
        });
        std::uint64_t batch_id=0,total=0,peak_pending=0;
        std::int64_t last_delivery=0;
        auto prepare=[&](PreparedBatch& prepared) {
            auto selected=queue.pop();
            if(!selected) return false;
            prepared.batch=std::move(*selected);
            auto& b=prepared.batch;
            auto& input=prepared.input;
            prepared.real=0;
            for(unsigned s=0;s<4;++s) {
                auto start=input.begin()+s*in_size;
                if(!b.slots[s]) {std::fill(start,start+in_size,gray);continue;}
                ++prepared.real;
                auto& f=b.slots[s]->frame;
                cv::Mat image(f.height,f.width,CV_8UC3,f.bgr.data(),f.stride_bytes);
                prepared.preprocess_begin[s]=videoMonotonicRawNs();
                const auto geometry=vision::letterboxGeometry(f.width,f.height);
                if(o.preparation_mode=="baseline") {
                    auto tensor=vision::preprocessImage(image,geometry);
                    std::copy(tensor.begin(),tensor.end(),start);
                } else {
                    vision::preprocessImageInto(image,geometry,&*start,prepared.scratch);
                }
                prepared.preprocess_end[s]=videoMonotonicRawNs();
            }
            prepared.prepared_ns=videoMonotonicRawNs();
            return true;
        };
        std::unique_ptr<PreparedPipeline> pipeline;
        if(o.preparation_mode=="overlap")
            pipeline=std::make_unique<PreparedPipeline>(std::move(storage),prepare,[&]{queue.cancel();});
        const bool overlap_results=o.result_mode=="overlap";
        std::uint64_t inference_id=0;
        auto infer=[&](CompletedBatch& result) {
            // Release the previous input lease before asking for another. Input
            // frames stay owned through delivery, including optional diagnostics.
            result.input_lease.reset();
            result.prepared=nullptr;
            if(pipeline) {
                result.input_lease=pipeline->next();
                if(!result.input_lease) return false;
                result.prepared=&result.input_lease->value();
            } else {
                if(!prepare(storage[0])) return false;
                result.prepared=&storage[0];
            }
            auto& input=result.prepared->input;
            result.batch_id=inference_id++;
            result.copy_begin=videoMonotonicRawNs();
            if(o.input_mode=="copy") executor.prepareInput(input.data(),input.size());
            result.ready=videoMonotonicRawNs();
            result.submit=videoMonotonicRawNs();
            result.timing=o.input_mode=="direct" ? executor.runWithPinnedInput(*input.pinned) : executor.run();
            result.complete=videoMonotonicRawNs();
            // Snapshot the output before the single Context processes the next
            // batch. The CPU consumer never reads the Executor concurrently.
            if(overlap_results) std::copy_n(executor.output(),executor.outputCount(),result.output.data());
            result.snapshot_end=videoMonotonicRawNs();
            if(result.batch_id<o.diagnostic_batches) {
                result.device_input.resize(input.size());
                executor.copyDeviceInputToHost(result.device_input.data(),result.device_input.size());
            }
            return true;
        };
        CompletedBatch inline_result(0,0);
        std::unique_ptr<ResultPipeline> result_pipeline;
        if(overlap_results) result_pipeline=std::make_unique<ResultPipeline>(
            std::array<CompletedBatch,2>{CompletedBatch(executor.outputCount(),0),CompletedBatch(executor.outputCount(),1)},
            infer,[&]{pipeline->cancel();});
        // In overlap mode only the inference worker touches the Executor after
        // warmup. Main performs NMS/serialization while the next GPU batch runs.
        for(;;) {
            std::optional<ResultPipeline::Lease> result_lease;
            CompletedBatch* completed;
            if(result_pipeline) {
                result_lease=result_pipeline->next();
                if(!result_lease) break;
                completed=&result_lease->value();
            } else {
                if(!infer(inline_result)) break;
                completed=&inline_result;
            }
            auto& result=*completed;
            if(result.batch_id!=batch_id) throw std::runtime_error("Result handoff reordered batches");
            auto& prepared=*result.prepared;
            auto& b=prepared.batch;
            auto& input=prepared.input;
            auto& pb=prepared.preprocess_begin;
            auto& pe=prepared.preprocess_end;
            const auto real=prepared.real;
            const auto pinned_copy_begin=result.copy_begin,ready=result.ready,submit=result.submit,complete=result.complete;
            const auto timing=result.timing;
            const float* output=overlap_results ? result.output.data() : executor.output();
            const auto result_begin=videoMonotonicRawNs();
            batches<<batch_id<<','<<b.mask<<','<<real<<','<<b.reason<<','<<b.selected_ns<<','<<ready<<','<<submit<<','<<complete<<','<<timing.h2d_ms<<','<<timing.inference_ms<<','<<timing.d2h_ms<<','<<prepared.prepared_ns<<','<<pinned_copy_begin<<','<<prepared.buffer_id<<','<<result.snapshot_end<<','<<result_begin<<','<<result.buffer_id<<'\n';
            const bool diagnostic=batch_id<o.diagnostic_batches;
            const auto diagnostic_dir=batch_id==0 ? out : out/("diagnostic_batch"+std::to_string(batch_id));
            if(diagnostic && batch_id!=0) std::filesystem::create_directory(diagnostic_dir);
            for(unsigned s=0;s<o.streams.size();++s) {
                if(!b.slots[s]) continue;
                auto& item=*b.slots[s]; auto& f=item.frame;
                auto objects=vision::decodeDetections(output+s*out_size,out_size,
                    vision::letterboxGeometry(f.width,f.height).image,0.25f,0.7f,300);
                const auto post=videoMonotonicRawNs();
                detections<<"{\"stream_id\":"<<o.streams[s].id<<",\"slot\":"<<s<<",\"frame_id\":"<<f.frame_id
                    <<",\"batch_id\":"<<batch_id<<",\"valid_mask\":"<<b.mask<<",\"pts_ns\":"<<f.pts_ns
                    <<",\"scheduled_release_ns\":"<<f.scheduled_release_ns<<",\"detections\":[";
                for(std::size_t j=0;j<objects.size();++j) {
                    auto& d=objects[j]; detections<<(j?",":"")<<"{\"class_id\":"<<d.class_id<<",\"confidence\":"<<d.confidence
                        <<",\"box\":["<<d.x1<<','<<d.y1<<','<<d.x2<<','<<d.y2<<"]}";
                }
                detections<<"]}\n"; detections.flush();
                last_delivery=videoMonotonicRawNs();
                const auto due=plan.dueAt(last_delivery);
                peak_pending=std::max(peak_pending,due*o.streams.size()-total);
                ++delivered[s]; ++total;
                frames<<o.streams[s].id<<','<<s<<','<<f.frame_id<<','<<batch_id<<','<<b.mask<<','<<f.pts_ns<<','<<f.scheduled_release_ns<<','<<f.decoder_submit_ns<<','<<f.decoder_output_ns<<','<<f.sample_available_ns<<','<<f.read_end_ns<<','<<item.enqueued_ns<<','<<b.selected_ns<<','<<b.depths[s]<<','<<pb[s]<<','<<pe[s]<<','<<ready<<','<<submit<<','<<complete<<','<<post<<','<<last_delivery<<','<<objects.size()<<','<<due<<','<<due-delivered[s]<<','<<prepared.prepared_ns<<','<<pinned_copy_begin<<','<<prepared.buffer_id<<','<<result.snapshot_end<<','<<result_begin<<','<<result.buffer_id<<'\n';
                if(diagnostic) {
                    cv::Mat image(f.height,f.width,CV_8UC3,f.bgr.data(),f.stride_bytes);
                    if(!cv::imwrite((diagnostic_dir/("first_slot"+std::to_string(s)+".png")).string(),image)) throw std::runtime_error("Cannot save diagnostic image");
                    vision::saveAnnotated((diagnostic_dir/("first_slot"+std::to_string(s)+"_detection.jpg")).string(),image.clone(),objects);
                }
            }
            frames.flush(); batches.flush();
            if(diagnostic) {raw(diagnostic_dir/"first_input_b4.f32",input.data(),input.size());
                raw(diagnostic_dir/"first_output_b4.f32",output,result.output.empty()?executor.outputCount():result.output.size());
                raw(diagnostic_dir/"first_device_input_b4.f32",result.device_input.data(),result.device_input.size());}
            ++batch_id;
            result.input_lease.reset(); // Release input as soon as CPU delivery is done, not when this result slot is reused.
        }
        workers.join();
        if(total!=o.frames*o.streams.size()) throw std::runtime_error("Incomplete planned delivery");
        const auto highwater=queue.highwater();
        std::ofstream summary(out/"summary.json"); summary.exceptions(std::ios::failbit|std::ios::badbit);
        summary<<"{\"scope\":\"multi_stream_integration_observation_not_formal_performance\",\"completed\":true,\"batch\":4,\"contexts\":1,\"launch\":\"enqueue\",\"fps_offered_per_stream\":15,\"frames_per_stream\":"<<o.frames
            <<",\"batch_wait_ms\":"<<o.wait_ms<<",\"fifo_capacity_per_stream\":2,\"producer_owned_extra_frame_max\":1,\"diagnostic_first\":"<<(o.diagnostic_batches?"true":"false")
            <<",\"diagnostic_batches\":"<<o.diagnostic_batches<<",\"preparation_mode\":"<<std::quoted(o.preparation_mode)
            <<",\"input_mode\":"<<std::quoted(o.input_mode)<<",\"result_mode\":"<<std::quoted(o.result_mode)
            <<",\"result_snapshot_buffers\":"<<(overlap_results?2:0)
            <<",\"cpu_batch_buffers\":"<<(o.preparation_mode=="overlap"?2:1)
            <<",\"schedule_start_raw_ns\":"<<plan.start_raw_ns<<",\"input_window_end_raw_ns\":"<<plan.releaseNs(o.frames)
            <<",\"last_delivery_raw_ns\":"<<last_delivery<<",\"submitted_batches\":"<<batch_id<<",\"delivered_real_frames\":"<<total
            <<",\"peak_due_minus_delivered_including_inflight\":"<<peak_pending
            <<",\"engine_load_begin_raw_ns\":"<<load_begin<<",\"engine_load_end_raw_ns\":"<<load_end<<",\"warmup_end_raw_ns\":"<<warmup_end
            <<",\"delivery_boundary\":\"complete JSONL line flushed; no fsync durability claim\",\"streams\":[";
        for(unsigned s=0;s<o.streams.size();++s) summary<<(s?",":"")<<"{\"stream_id\":"<<o.streams[s].id<<",\"slot\":"<<s<<",\"decoded_frames\":"<<decoded[s]<<",\"delivered_frames\":"<<delivered[s]<<",\"fifo_highwater\":"<<highwater[s]<<",\"decoder_caps\":"<<std::quoted(decoder_caps[s])<<",\"application_caps\":"<<std::quoted(app_caps[s])<<"}";
        summary<<"]}\n";
        std::cout<<"Completed "<<total<<" real frames in "<<batch_id<<" B4 batches\n";
        return 0;
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
