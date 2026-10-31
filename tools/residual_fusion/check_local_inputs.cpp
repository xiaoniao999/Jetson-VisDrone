// Reuse the native CHW32 execution checks, with frozen captured input files.
#define main generated_fixture_main
#include "check_fixture.cpp"
#undef main

template<class T> std::vector<T> load(char const* path, size_t count) {
    std::ifstream f(path,std::ios::binary);check(bool(f),"Input missing");
    std::vector<T> v(count);
    f.read(reinterpret_cast<char*>(v.data()),count*sizeof(T));
    check(size_t(f.gcount())==count*sizeof(T),"Input size mismatch");
    check(f.peek()==std::ifstream::traits_type::eof(),"Extra input bytes");return v;
}
int main(int argc,char** argv) try {
    check(argc==6,"Usage: check_local_inputs reference.engine plugin.engine x.bin r.bin output.bin");
    constexpr size_t count=size_t(4)*64*160*160;
    auto x=load<half>(argv[3],count);auto r=load<int8_t>(argv[4],count);
    auto a=run(argv[1],x,r),b=run(argv[2],x,r);
    size_t mismatch=0,padding=0,logical=0;
    for(size_t i=0;i<count;++i) {
        int c=int((i/(160*160*32))%2)*32+int(i%32);
        if(c>=48) {padding+=b[i]!=0;continue;}
        ++logical;mismatch+=a[i]!=b[i];
    }
    std::ofstream out(argv[5],std::ios::binary);
    out.write(reinterpret_cast<char const*>(b.data()),b.size());check(bool(out),"Output failed");
    std::cout<<"{\"scope\":\"captured_real_input_local_correctness_no_timing\",\"logical_elements\":"<<logical
             <<",\"mismatches\":"<<mismatch<<",\"nonzero_padding\":"<<padding<<"}\n";
    return mismatch||padding?2:0;
} catch(std::exception const& e) {std::cerr<<e.what()<<'\n';return 1;}
