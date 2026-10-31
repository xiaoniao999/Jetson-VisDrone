// Correctness-only native TensorRT comparison. Deliberately exports no timing.
#include <NvInfer.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <vector>
using namespace nvinfer1;
struct Logger : ILogger {
    void log(Severity s, char const* m) noexcept override {
        if (s<=Severity::kWARNING) std::cerr<<m<<'\n';
    }
};
void check(bool b,char const* m) { if(!b) throw std::runtime_error(m); }
void cu(cudaError_t s) { if(s!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(s)); }
std::vector<int8_t> run(char const* path,std::vector<half> const& x,std::vector<int8_t> const& r) {
    Logger logger;
    std::ifstream f(path,std::ios::binary);check(bool(f),"Engine missing");
    std::vector<char> data((std::istreambuf_iterator<char>(f)),{});
    std::unique_ptr<IRuntime> runtime(createInferRuntime(logger));check(bool(runtime),"Runtime creation failed");
    std::unique_ptr<ICudaEngine> engine(runtime->deserializeCudaEngine(data.data(),data.size()));check(bool(engine),"Deserialize failed");
    check(engine->getNbIOTensors()==3,"Unexpected bindings");
    std::unique_ptr<IExecutionContext> ctx(engine->createExecutionContext());check(bool(ctx),"Context failed");
    void *dx{},*dr{},*dy{};cudaStream_t stream{};
    cu(cudaStreamCreate(&stream));cu(cudaMalloc(&dx,x.size()*2));cu(cudaMalloc(&dr,r.size()));cu(cudaMalloc(&dy,r.size()));
    for(auto const* name:{"x","r","out"}) {
        auto shape=engine->getTensorShape(name);
        check(shape.nbDims==4 && shape.d[0]==4 && shape.d[1]==48 && shape.d[2]==160 && shape.d[3]==160,"Unexpected shape");
        check(engine->getTensorFormat(name)==TensorFormat::kCHW32,"Expected native CHW32 I/O");
    }
    check(engine->getTensorDataType("x")==DataType::kHALF && engine->getTensorDataType("r")==DataType::kINT8 && engine->getTensorDataType("out")==DataType::kINT8,"Unexpected I/O type");
    cu(cudaMemcpyAsync(dx,x.data(),x.size()*2,cudaMemcpyHostToDevice,stream));
    cu(cudaMemcpyAsync(dr,r.data(),r.size(),cudaMemcpyHostToDevice,stream));
    cu(cudaMemsetAsync(dy,0x55,r.size(),stream));
    check(ctx->setTensorAddress("x",dx)&&ctx->setTensorAddress("r",dr)&&ctx->setTensorAddress("out",dy),"Set addresses failed");
    check(ctx->enqueueV3(stream),"Enqueue failed");cu(cudaStreamSynchronize(stream));
    std::vector<int8_t> output(r.size());cu(cudaMemcpy(output.data(),dy,r.size(),cudaMemcpyDeviceToHost));
    cu(cudaFree(dx));cu(cudaFree(dr));cu(cudaFree(dy));cu(cudaStreamDestroy(stream));return output;
}
int main(int argc,char** argv) try {
    check(argc==4,"Usage: check_fixture reference.engine plugin.engine output-prefix");
    constexpr int hw=160*160;constexpr size_t count=size_t(4)*64*hw;
    std::vector<half> x(count);std::vector<int8_t> r(count);
    for(size_t i=0;i<count;++i) {
        uint16_t bits=uint16_t(i*73);
        if((bits&0x7c00)==0x7c00) bits=0; // Only finite inputs; saturation is still exercised.
        std::memcpy(&x[i],&bits,2);r[i]=int8_t((i/65536+19*i)%256-128);
    }
    auto a=run(argv[1],x,r),b=run(argv[2],x,r);size_t tested=0,mismatch=0,padding=0;int maxdiff=0;
    std::cout<<"{\"scope\":\"native_subgraph_correctness_only_no_performance\",\"examples\":[";
    for(size_t i=0;i<count;++i) {
        int c=int((i/(hw*32))%2)*32+int(i%32);
        if(c>=48) {padding+=b[i]!=0;continue;}
        ++tested;int delta=std::abs(int(a[i])-int(b[i]));if(delta>maxdiff)maxdiff=delta;
        if(delta) {
            if(mismatch<12) std::cout<<(mismatch?",":"")<<"{\"x\":"<<__half2float(x[i])<<",\"r\":"<<int(r[i])<<",\"reference\":"<<int(a[i])<<",\"plugin\":"<<int(b[i])<<"}";
            ++mismatch;
        }
    }
    std::cout<<"],\"logical_elements\":"<<tested<<",\"mismatches\":"<<mismatch<<",\"maximum_quantized_difference\":"<<maxdiff<<",\"plugin_nonzero_padding\":"<<padding<<"}\n";
    for(auto item:{std::make_pair(".reference.bin",&a),std::make_pair(".plugin.bin",&b)}) {
        std::ofstream o(std::string(argv[3])+item.first,std::ios::binary);o.write(reinterpret_cast<char const*>(item.second->data()),item.second->size());
    }
    return mismatch || padding ? 2 : 0;
} catch(std::exception const& e) {std::cerr<<e.what()<<'\n';return 1;}
