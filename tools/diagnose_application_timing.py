#!/usr/bin/env python3
"""Preserve failed evidence and create a private, instrumented application copy.

Diagnostic runs are not performance acceptance. The original core and validators
are never patched. Both host-only and GPU-marker probes retain every sample.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')


def rows(path):
    with Path(path).open(newline='') as f:
        return list(csv.DictReader(f))


def historical(root, output):
    """Recompute all intervals, not just the first failure in each round."""
    manifest=json.loads((root/'artifact_sha256.json').read_text())
    for name, expected in manifest.items():
        if digest(root/name)!=expected:
            raise ValueError('Historical artifact changed: '+name)
    result=[];bad=[]
    for directory in sorted((root/'application').iterdir()):
        base=rows(directory/'session/timings.csv')
        cuda=rows(directory/'session/cuda_timings.csv')
        if len(base)!=400 or len(cuda)!=400:
            raise ValueError('Historical count differs')
        gaps=[]
        for i,(b,c) in enumerate(zip(base,cuda)):
            if b['request_index']!=str(i) or c['request_index']!=str(i):
                raise ValueError('Historical row mismatch')
            gap=math.fsum(float(x) for x in [c['input_stage_ms'],b['inference_ms'],b['d2h_ms']])-float(b['transfer_inference_ms'])
            gaps.append(gap)
            if gap>.01:
                bad.append(dict(round=directory.name,request=i,image_index=int(b['image_index']),
                                image=Path(b['image_path']).name,gap_ms=gap,
                                cpu_wall_ms=float(b['transfer_inference_ms']),
                                cuda_sum_ms=gap+float(b['transfer_inference_ms'])))
        result.append(dict(round=directory.name,count=len(base),violations=sum(x>.01 for x in gaps),
                           min_gap_ms=min(gaps),max_gap_ms=max(gaps),
                           first_violation=next((i for i,x in enumerate(gaps) if x>.01),None)))
    output.mkdir(parents=True,exist_ok=False)
    write(output/'summary.json',dict(status='historical_failure_reproduced_offline',
          unchanged_artifacts=len(manifest),tolerance_ms=.01,rounds=result,failures=bad,
          cause_identified=False,old_batch_accepted=False))
    return result


HEADER = r'''#pragma once
#include <cuda_runtime.h>
void jvProbeBegin();
void jvProbeMark(int,cudaStream_t);
void jvProbeCpuEnd();
void jvProbeFinish(double,double,double,double,cudaEvent_t,cudaEvent_t);
'''

CUDA_SOURCE = r'''#include "application_timing_probe.hpp"
#include <cuda_runtime.h>
#include <sys/timex.h>
#include <time.h>
#include <sched.h>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
namespace {
void check(cudaError_t e) {if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
long long ns(clockid_t c) {timespec t{};if(clock_gettime(c,&t))throw std::runtime_error("clock_gettime");
return static_cast<long long>(t.tv_sec)*1000000000LL+t.tv_nsec;}
__global__ void stamp(unsigned long long* p,int i) {unsigned long long t;
asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));p[i]=t;}
struct Row {long long raw0,raw1,mono0,mono1,real0,real1;int cpu0,cpu1;
double wall,stage,infer,d2h,event;unsigned long long gpu[4]{};};
struct State {
std::string path;bool markers=false;unsigned long long* device=nullptr;Row row{};std::vector<Row> records;
State() {const char* p=std::getenv("JV_TIMING_PROBE");if(!p)return;path=p;
const char* m=std::getenv("JV_TIMING_MARKERS");markers=m && std::string(m)=="1";
records.reserve(10000);if(markers)check(cudaMalloc(&device,4*sizeof(*device)));
timex tx{};tx.modes=0;int ret=adjtimex(&tx);std::ofstream f(path+".clock.json");
f << "{\"adjtimex_return\":" << ret << ",\"modes\":0,\"frequency_scaled_ppm\":" << tx.freq
<< ",\"offset\":" << tx.offset << ",\"tick_microseconds\":" << tx.tick << "}\n";}
~State() {if(path.empty())return;std::ofstream f(path);f << std::setprecision(17);
f << "call_index,raw_start_ns,raw_end_ns,mono_start_ns,mono_end_ns,realtime_start_ns,realtime_end_ns,cpu_start,cpu_end,wall_ms,input_stage_ms,inference_ms,d2h_ms,event_total_ms,markers,gpu0_ns,gpu1_ns,gpu2_ns,gpu3_ns\n";
for(std::size_t i=0;i<records.size();++i){const auto&r=records[i];f << i << ',' << r.raw0 << ',' << r.raw1 << ',' << r.mono0 << ',' << r.mono1 << ',' << r.real0 << ',' << r.real1 << ',' << r.cpu0 << ',' << r.cpu1 << ',' << r.wall << ',' << r.stage << ',' << r.infer << ',' << r.d2h << ',' << r.event << ',' << markers;
for(auto x:r.gpu)f << ',' << x;f << '\n';}f.close();
if(!f)std::cerr << "PROBE_WRITE_FAILED\n";if(device)cudaFree(device);}
};
State& state(){static State s;return s;}
}
void jvProbeBegin(){auto&s=state();if(s.path.empty())return;s.row={};
s.row.raw0=ns(CLOCK_MONOTONIC_RAW);s.row.mono0=ns(CLOCK_MONOTONIC);
s.row.real0=ns(CLOCK_REALTIME);s.row.cpu0=sched_getcpu();}
void jvProbeMark(int i,cudaStream_t stream){auto&s=state();if(!s.markers)return;
stamp<<<1,1,0,stream>>>(s.device,i);check(cudaGetLastError());}
void jvProbeCpuEnd(){auto&s=state();if(s.path.empty())return;s.row.cpu1=sched_getcpu();
s.row.real1=ns(CLOCK_REALTIME);s.row.mono1=ns(CLOCK_MONOTONIC);s.row.raw1=ns(CLOCK_MONOTONIC_RAW);}
void jvProbeFinish(double wall,double stage,double infer,double d2h,cudaEvent_t start,cudaEvent_t end){
auto&s=state();if(s.path.empty())return;float total{};check(cudaEventElapsedTime(&total,start,end));
s.row.wall=wall;s.row.stage=stage;s.row.infer=infer;s.row.d2h=d2h;s.row.event=total;
if(s.markers)check(cudaMemcpy(s.row.gpu,s.device,sizeof(s.row.gpu),cudaMemcpyDeviceToHost));
s.records.push_back(s.row);}
'''


def private_probe(project, output):
    output.mkdir(parents=True,exist_ok=False)
    files=[project/'CMakeLists.txt']
    for folder in ['src','runtime','include']:
        files.extend(p for p in (project/folder).rglob('*') if p.is_file())
    before={str(p.relative_to(project)):digest(p) for p in files}
    for p in files:
        dst=output/p.relative_to(project);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dst)
    src=output/'runtime/tensorrt_executor.cpp';text=src.read_text()
    text=text.replace('#include <NvInfer.h>', '#include <NvInfer.h>\n#include "application_timing_probe.hpp"')
    # Only the device-input path receives instrumentation. Numerical work,
    # producer, allocator, stream, events and existing timing formula stay intact.
    prefix,body=text.split('DeviceInferenceTiming TensorRTExecutor::runWithCudaInput',1)
    begin='const auto wall_start = std::chrono::steady_clock::now();'
    body=body.replace(begin,'jvProbeBegin();\n        '+begin,1)
    for point,event in [(0,'start'),(1,'after_input'),(2,'after_inference')]:
        anchor=next(line for line in body.splitlines() if f'cudaEventRecord(cuda.{event},' in line)
        body=body.replace(anchor,anchor+f'\n        jvProbeMark({point}, cuda.stream);',1)
    anchor=next(line for line in body.splitlines() if 'cudaEventRecord(cuda.after_output,' in line)
    body=body.replace(anchor,'        jvProbeMark(3, cuda.stream);\n'+anchor,1)
    anchor='const auto wall_end = std::chrono::steady_clock::now();'
    body=body.replace(anchor,anchor+'\n        jvProbeCpuEnd();',1)
    anchor='        impl_->output_ready = true;'
    body=body.replace(anchor,'        jvProbeFinish(std::chrono::duration<double, std::milli>(wall_end - wall_start).count(),\n'
        '                      input_stage_ms, inference_ms, d2h_ms, cuda.start, cuda.after_output);\n'+anchor,1)
    src.write_text(prefix+'DeviceInferenceTiming TensorRTExecutor::runWithCudaInput'+body)
    (output/'src/application_timing_probe.hpp').write_text(HEADER)
    (output/'src/application_timing_probe.cu').write_text(CUDA_SOURCE)
    cm=output/'CMakeLists.txt';text=cm.read_text()
    text=text.replace('add_library(jetson_visdrone_cuda_preprocess STATIC src/cuda_image_preprocess.cu)',
        'add_library(jetson_visdrone_cuda_preprocess STATIC src/cuda_image_preprocess.cu src/application_timing_probe.cu)')
    text += '\ntarget_include_directories(jetson_visdrone_runtime PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")\n'
    cm.write_text(text)
    after={k:digest(project/k) for k in before}
    if before!=after:raise ValueError('Original source changed')
    write(output/'private_source_manifest.json',dict(original=before,
          instrumented={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()},
          scope='Private timing diagnostic only, not a quality-approved deployment runner'))


def analyze_probe(path, output, warmup=50, count=400):
    data=rows(path)
    if len(data)!=warmup+count:raise ValueError('Probe request count mismatch')
    records=[]
    for i,r in enumerate(data):
        if int(r['call_index'])!=i:raise ValueError('Probe row order mismatch')
        def ms(clock):return (int(r[clock+'_end_ns'])-int(r[clock+'_start_ns']))/1e6
        v=dict(index=i,warmup=i<warmup,wall_ms=float(r['wall_ms']),raw_ms=ms('raw'),
               mono_ms=ms('mono'),realtime_ms=ms('realtime'),
               event_ms=float(r['event_total_ms']),cuda_sum_ms=math.fsum(float(r[k]) for k in
                   ['input_stage_ms','inference_ms','d2h_ms']),cpu_migrated=r['cpu_start']!=r['cpu_end'])
        v['sum_minus_direct_event_ms']=v['cuda_sum_ms']-v['event_ms']
        v['event_minus_wall_ms']=v['event_ms']-v['wall_ms']
        v['event_minus_raw_ms']=v['event_ms']-v['raw_ms']
        if r['markers']=='1':
            ts=[int(r[f'gpu{k}_ns']) for k in range(4)]
            if not all(a<=b for a,b in zip(ts,ts[1:])):raise ValueError('GPU markers not monotonic')
            v['globaltimer_ms']=(ts[3]-ts[0])/1e6
            v['globaltimer_minus_raw_ms']=v['globaltimer_ms']-v['raw_ms']
            v['event_minus_globaltimer_ms']=v['event_ms']-v['globaltimer_ms']
        records.append(v)
    formal=records[warmup:]
    summary=dict(status='diagnostic_only',samples=count,warmup=warmup,records=records,
        event_exceeds_wall_count=sum(r['event_minus_wall_ms']>.01 for r in formal),
        event_exceeds_raw_count=sum(r['event_minus_raw_ms']>.01 for r in formal),
        segmented_exceeds_wall_count=sum(r['cuda_sum_ms']-r['wall_ms']>.01 for r in formal),
        max_segmented_vs_direct_difference_ms=max(abs(r['sum_minus_direct_event_ms']) for r in formal),
        cpu_migrations=sum(r['cpu_migrated'] for r in formal),historical_cause_resolved=False)
    write(output,summary)
    return {k:v for k,v in summary.items() if k!='records'}


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    x=sub.add_parser('historical');x.add_argument('--root',type=Path,required=True);x.add_argument('--output',type=Path,required=True)
    x=sub.add_parser('private-probe');x.add_argument('--project',type=Path,required=True);x.add_argument('--output',type=Path,required=True)
    x=sub.add_parser('analyze-probe');x.add_argument('--input',type=Path,required=True);x.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.action=='historical':print(json.dumps(historical(a.root,a.output),ensure_ascii=False))
    elif a.action=='private-probe':private_probe(a.project,a.output)
    else:print(json.dumps(analyze_probe(a.input,a.output)))


if __name__=='__main__':main()
