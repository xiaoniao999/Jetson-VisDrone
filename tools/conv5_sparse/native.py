"""Bounded TensorRT sparse eligibility, execution and same-weight comparisons."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,time,statistics
import numpy as np
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def read(f):return json.loads(Path(f).read_text())
def write(f,v):
    with Path(f).open('x')as s:json.dump(v,s,indent=2);s.write('\n')
def main(r,phase):
    ready=read(r/'READY.json');plan=read(r/'PLAN.json')
    for n,h in ready['files'].items():assert sha(r/n)==h,n
    for n,h in ready['external'].items():assert sha(n)==h,n
    assert json.loads(subprocess.check_output([ready['property_probe']],text=True))==ready['device']
    for f in Path('/proc').glob('[0-9]*/cmdline'):
        try:name=Path(os.fsdecode(f.read_bytes().split(b'\0')[0])).name
        except OSError:continue
        assert name not in ['trtexec','ncu','nsys','optimization_runner','check_native','p3_cache_builder','sparse_builder']
    env=dict(os.environ,LD_PRELOAD=ready['LD_PRELOAD'],OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4')
    logs=r/'logs';logs.mkdir(exist_ok=True)
    def run(name,cmd):
        cmd=list(map(str,cmd));write(logs/(name+'.command.json'),cmd);start=time.time_ns()
        with(logs/(name+'.stdout')).open('xb')as so,(logs/(name+'.stderr')).open('xb')as se:q=subprocess.run(cmd,env=env,stdout=so,stderr=se,timeout=1200)
        write(logs/(name+'.execution.json'),dict(returncode=q.returncode,start_ns=start,end_ns=time.time_ns()));assert q.returncode==0,name
        print(name+' pass',flush=True)
    build=r/'build'
    if phase=='build':
        build.mkdir(exist_ok=False);builder=build/'sparse_builder'
        run('compile',['/usr/local/cuda/bin/nvcc','-std=c++17','-O2','-I/usr/include/aarch64-linux-gnu',r/'source/builder.cpp','-lnvinfer','-lnvonnxparser','-lnvinfer_plugin','-o',builder])
        for label in ['dense','sparse']:run('build_'+label,[builder,r/'graphs/masked.onnx',build/label,'chw32','chw32',label])
        write(build/'COMPLETE.json',dict(builder_sha256=sha(builder),engines={label:sha(build/label/'model.engine')for label in ['dense','sparse']},layers={label:read(build/label/'layers.json')for label in ['dense','sparse']}));return
    done=read(build/'COMPLETE.json')
    for label,h in done['engines'].items():assert sha(build/label/'model.engine')==h,label
    if phase=='qualify':
        out=r/'qualification';out.mkdir(exist_ok=False);rows=[]
        for mode in ['generated','real']:
            for label in ['dense','sparse']:run('qualify_'+mode+'_'+label,[ready['checker'],build/label/'model.engine',r/'fixtures'/mode,out/(mode+'_'+label)])
            a=np.fromfile(out/(mode+'_dense.cls.bin'),np.int8);b=np.fromfile(out/(mode+'_sparse.cls.bin'),np.int8);assert a.size==b.size==4915200
            delta=np.abs(a.astype(np.int16)-b.astype(np.int16));rows.append(dict(mode=mode,different=int(np.count_nonzero(delta)),max_abs_int8=int(delta.max()),mean_abs_int8=float(delta.mean())))
        write(out/'COMPLETE.json',dict(rows=rows,comparison='Same masked weights; sparse implementation correctness only, NOT original accuracy.'));return
    assert phase=='screen';read(r/'qualification/COMPLETE.json');out=r/'screen';out.mkdir(exist_ok=False)
    engines=dict(original=plan['reference_engine'],dense=str(build/'dense/model.engine'),sparse=str(build/'sparse/model.engine'))
    assets={f:sha(f)for f in [*engines.values(),'/usr/bin/trtexec',str(r/'fixtures/real/a.bin')]}
    order=['original','dense','sparse','sparse','dense','original']*2
    write(out/'PLAN.json',dict(scope='isolated_model5_sparse_unprivileged_screen',order=order,assets=assets,adoption=False,labels=dict(original='accepted weights dense kernel',dense='masked weights no sparse flag',sparse='same masked weights sparse flag')))
    rows=[]
    for j,label in enumerate(order+['profile_original','profile_dense','profile_sparse'],1):
        profile=label.startswith('profile_');name=f'{j:02d}_{label}';label=label.removeprefix('profile_');d=out/name;d.mkdir()
        cmd=['/usr/bin/trtexec','--loadEngine='+engines[label],'--loadInputs=a:'+str(r/'fixtures/real/a.bin'),'--noDataTransfers','--infStreams=1','--warmUp=1000','--duration='+('0'if profile else'3'),'--iterations='+('100'if profile else'400'),'--avgRuns=100','--exportTimes='+str(d/'times.json')]
        if profile:cmd+=['--dumpProfile','--separateProfileRun','--exportProfile='+str(d/'profile.json'),'--dumpLayerInfo','--exportLayerInfo='+str(d/'layers.json')]
        run(name,cmd);assert '&&&& PASSED TensorRT.trtexec'in(logs/(name+'.stdout')).read_text()
        values=[v['computeMs']for v in read(d/'times.json')];row=dict(id=name,label=label,profile=profile,mean_ms=statistics.mean(values),samples=len(values));rows.append(row);print(json.dumps(row),flush=True)
    assert all(sha(f)==h for f,h in assets.items())
    write(out/'COMPLETE.json',dict(rows=rows,assets_unchanged=True,accuracy_and_full_model_performance_not_accepted=True))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['build','qualify','screen']);p.add_argument('--study',type=Path,required=True);a=p.parse_args();main(a.study.resolve(),a.phase)
