"""Qualify a wrapper around the exact tested object, then bounded paired screening."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,time,statistics
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,v):
    with Path(p).open('x')as f:json.dump(v,f,indent=2);f.write('\n')
def clocks():
    result={}
    for p in Path('/sys/class/devfreq').glob('*/cur_freq'):
        try:result[str(p)]=p.read_text().strip()
        except OSError as e:result[str(p)]=str(e)
    return result
def main(r,resume_built=False):
    ready=read(r/'READY.json');pr=read(r/'plugin/READY.json');nr=read(r/'native/COMPLETE.json')
    assert nr['all_i8_exact'] and nr['s32_exact']
    assets={str(r/n):h for n,h in ready['files'].items()};assets.update(ready['external']);assets.update({str(r/'plugin'/n):h for n,h in pr['files'].items()})
    lib=r/'native/libdirect5.so';assets[str(lib)]=nr['library_sha256'];assert sha(lib)==pr['native_library_sha256']
    old=r.parent/'modelopt_conv35_pack_20261031_v1';reference=old/'build/conv5_reference/model.engine'
    assets[str(reference)]='a897e6e7689ca434c8e090219fec5e58ab71d95901c030dc078602f423eb9883'
    assets[str(Path(__file__).resolve())]=sha(__file__);assets['/usr/bin/trtexec']=sha('/usr/bin/trtexec')
    for n,h in assets.items():assert sha(n)==h,n
    assert json.loads(subprocess.check_output([ready['property_probe']],text=True))==ready['device']
    for p in Path('/proc').glob('[0-9]*/cmdline'):
        try:name=Path(os.fsdecode(p.read_bytes().split(b'\0')[0])).name
        except OSError:continue
        assert name not in ['trtexec','optimization_runner','ncu','nsys','p3_cache_builder','check_native','direct5_probe']
    d=r/'screen';logs=d/'logs'
    if resume_built:
        assert not (d/'PLAN.json').exists() and not (logs/'qualify_generated.command.json').exists(),'Already qualified or measured'
        assert read(logs/'build_candidate.execution.json')['returncode']==0
        write(d/'BUILD_RECOVERY.json',dict(reason='Inspector includes three constant-weight metadata records; no Reformat. Correct guard and reuse exact built Engine.',engine_sha256=sha(d/'candidate/model.engine'),wrapper_sha256=sha(d/'libdirect5_plugin.so'),source_sha256=sha(__file__)))
    else:d.mkdir(exist_ok=False);logs.mkdir()
    env=dict(os.environ,LD_PRELOAD=ready['LD_PRELOAD'],OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4')
    def run(name,cmd):
        cmd=list(map(str,cmd));write(logs/(name+'.command.json'),cmd);start=time.time_ns();before=clocks()
        with(logs/(name+'.stdout')).open('xb')as so,(logs/(name+'.stderr')).open('xb')as se:q=subprocess.run(cmd,env=env,stdout=so,stderr=se,timeout=240)
        write(logs/(name+'.execution.json'),dict(returncode=q.returncode,start_unix_ns=start,end_unix_ns=time.time_ns(),clocks_before=before,clocks_after=clocks()));assert q.returncode==0,name
        print(name+' pass',flush=True)
    plugin=d/'libdirect5_plugin.so'
    if not resume_built:run('compile_wrapper',['/usr/local/cuda/bin/nvcc','-std=c++17','-O2','-shared','-Xcompiler=-fPIC','-I/usr/include/aarch64-linux-gnu',r/'plugin/plugin.cpp','-L'+str(r/'native'),'-ldirect5','-Xlinker','-rpath','-Xlinker',str(r/'native'),'-lnvinfer','-lnvinfer_plugin','-o',plugin])
    env['LD_PRELOAD']+=':'+str(plugin)
    builder=next(k for k in ready['external'] if k.endswith('/p3_cache_builder'))
    if not resume_built:run('build_candidate',[builder,r/'plugin/candidate.onnx',d/'candidate','chw32','chw32'])
    layers=read(d/'candidate/layers.json')['Layers'];assert [x['LayerType']for x in layers]==['Constant']*3+['PluginV3'],'Unexpected reformats'
    candidate=d/'candidate/model.engine'
    for mode in ['generated','real']:
        prefix=d/('qualified_'+mode);run('qualify_'+mode,[ready['checker'],candidate,r/mode,prefix])
        assert Path(str(prefix)+'.cls.bin').read_bytes()==(r/mode/'reference.i8.bin').read_bytes(),'Wrapped output differs'
    assets[str(plugin)]=sha(plugin);assets[str(candidate)]=sha(candidate)
    order=['reference','candidate','candidate','reference']*2
    write(d/'PLAN.json',dict(scope='isolated_model5_direct_window_unprivileged_rejection_screen',assets=assets,order=order,adoption_evidence=False,qualified_all_outputs_byteexact=True))
    rows=[]
    for j,label in enumerate(order+['profile_reference','profile_candidate'],1):
        profile=label.startswith('profile_');name=f'{j:02d}_{label}';label=label.removeprefix('profile_');dd=d/name;dd.mkdir()
        cmd=['/usr/bin/trtexec','--loadEngine='+str(reference if label=='reference' else candidate),'--loadInputs=a:'+str(r/'real/a.bin'),'--noDataTransfers','--infStreams=1','--warmUp=1000','--duration='+('0'if profile else'3'),'--iterations='+('100'if profile else'400'),'--avgRuns=100','--exportTimes='+str(dd/'times.json')]
        if profile:cmd+=['--dumpProfile','--separateProfileRun','--exportProfile='+str(dd/'profile.json'),'--dumpLayerInfo','--exportLayerInfo='+str(dd/'layers.json')]
        run(name,cmd);assert '&&&& PASSED TensorRT.trtexec' in(logs/(name+'.stdout')).read_text()
        values=[v['computeMs']for v in read(dd/'times.json')];row=dict(id=name,label=label,profile=profile,mean_ms=statistics.mean(values),samples=len(values));rows.append(row);print(json.dumps(row),flush=True)
    assert all(sha(n)==h for n,h in assets.items())
    write(d/'COMPLETE.json',dict(rows=rows,assets_unchanged=True,full_model_or_formal_performance_accepted=False))
    write(d/'artifact_sha256.json',{str(p.relative_to(d)):sha(p)for p in sorted(d.rglob('*'))if p.is_file()})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--study',type=Path,required=True);p.add_argument('--resume-built',action='store_true');a=p.parse_args();main(a.study.resolve(),a.resume_built)
