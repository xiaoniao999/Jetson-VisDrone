"""Bounded native qualification of one exact window-packing mechanism at two shapes."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,time
import numpy as np
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def read(f):return json.loads(Path(f).read_text())
def write(f,v):
    with Path(f).open('x')as s:json.dump(v,s,ensure_ascii=False,indent=2);s.write('\n')
def packed(x):
    n,c,h,w=x.shape;return x.reshape(n,c//32,32,h,w).transpose(0,1,3,4,2).copy()
def window(x):
    n,c,h,w=x.shape;p=np.pad(x,((0,0),(0,0),(1,1),(1,1)))
    taps=np.stack([p[:,:,y:y+h:2,z:z+w:2]for y in range(3)for z in range(3)],axis=2)
    return taps.reshape(n,c//32,32,9,h//2,w//2).transpose(0,1,3,2,4,5).reshape(n,c*9,h//2,w//2)
def main(root,command):
    ready=read(root/'NATIVE_READY.json');plan=read(root/'PLAN.json')
    for n,h in ready['files'].items():assert sha(root/n)==h,n
    for n,h in ready['external'].items():assert sha(n)==h,n
    for f in Path('/proc').glob('[0-9]*/cmdline'):
        try:args=f.read_bytes().split(b'\0');name=Path(os.fsdecode(args[0])).name
        except(OSError,ValueError):continue
        assert name not in ['trtexec','optimization_runner','ncu','nsys','p3_cache_builder','check_native'],'Other GPU work active'
    assert json.loads(subprocess.check_output([ready['property_probe']],text=True))==ready['accepted_properties']
    logs=root/'native_logs';logs.mkdir(exist_ok=True)
    env=dict(os.environ,LD_PRELOAD=ready['LD_PRELOAD'],OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1')
    build=root/'build';lib=build/'libconv35_window_pack.so'
    def run(name,args):
        write(logs/(name+'.command.json'),list(map(str,args)));start=time.monotonic()
        with(logs/(name+'.stdout')).open('xb')as so,(logs/(name+'.stderr')).open('xb')as se:
            q=subprocess.run(list(map(str,args)),env=env,stdout=so,stderr=se,timeout=1200)
        write(logs/(name+'.execution.json'),dict(returncode=q.returncode,wall_seconds=time.monotonic()-start));assert q.returncode==0,name
        print(json.dumps(dict(step=name,status='pass')),flush=True)
    if command=='build':
        build.mkdir(exist_ok=False)
        run('compile_plugin',['/usr/local/cuda/bin/nvcc','-std=c++17','-O3','-arch=sm_87','-lineinfo','-Xptxas=-v','-shared','-Xcompiler=-fPIC','-I/usr/include/aarch64-linux-gnu',root/'source/window_pack.cu','-lnvinfer','-lnvinfer_plugin','-o',lib])
        env['LD_PRELOAD']+=':'+str(lib)
        for c in plan['cases']:
            for label in ['reference','candidate']:
                name=f'conv{c["index"]}_{label}'
                run(name,[ready['builder'],root/f'graphs/{name}.onnx',build/name,'chw32','chw32'])
            name=f'pack{c["index"]}';run(name,[ready['builder'],root/f'graphs/{name}.onnx',build/name,'chw32','chw32'])
        write(build/'COMPLETE.json',dict(status='built_not_numerically_qualified',library_sha256=sha(lib),engines={str(f.relative_to(build)):sha(f)for f in build.glob('*/model.engine')}));return
    done=read(build/'COMPLETE.json');assert sha(lib)==done['library_sha256']
    for n,h in done['engines'].items():assert sha(build/n)==h,n
    env['LD_PRELOAD']+=':'+str(lib)
    if command=='qualify':
        dest=root/'qualification';dest.mkdir(exist_ok=False);results=[]
        for c in plan['cases']:
            i,C,H=c['index'],c['C'],c['H']
            for mode in ['generated','real']:
                d=dest/f'conv{i}_{mode}';d.mkdir()
                if mode=='generated':
                    x=np.random.default_rng(3500+i).integers(-128,128,(4,C,H,H),dtype=np.int16).astype(np.int8);packed(x).tofile(d/'a.bin')
                else:
                    source=Path(ready['fixtures'][str(i)]);(d/'a.bin').write_bytes(source.read_bytes())
                    x=np.fromfile(d/'a.bin',np.int8).reshape(4,C//32,H,H,32).transpose(0,1,4,2,3).reshape(4,C,H,H)
                expect=packed(window(x));expect.tofile(d/'expected_pack.bin')
                run(f'pack{i}_{mode}',[ready['checker'],build/f'pack{i}/model.engine',d,d/'pack'])
                assert(d/'pack.cls.bin').read_bytes()==(d/'expected_pack.bin').read_bytes(),'Window mapping mismatch'
                for label in ['reference','candidate']:run(f'conv{i}_{mode}_{label}',[ready['checker'],build/f'conv{i}_{label}/model.engine',d,d/label])
                a=np.fromfile(d/'reference.cls.bin',np.int8);b=np.fromfile(d/'candidate.cls.bin',np.int8);assert a.shape==b.shape
                delta=np.abs(a.astype(np.int16)-b.astype(np.int16));rec=dict(index=i,fixture=mode,window_bitexact=True,output_values=a.size,different_values=int(np.count_nonzero(delta)),max_abs_int8=int(delta.max()),mean_abs_int8=float(delta.mean()),input_sha256=sha(d/'a.bin'),output_sha256={label:sha(d/(label+'.cls.bin'))for label in ['reference','candidate']})
                write(d/'COMPARISON.json',rec);results.append(rec)
        write(dest/'COMPLETE.json',dict(status='native_window_and_conv_numerics_reviewed',results=results,all_outputs_bitexact=all(x['different_values']==0 for x in results),full_model_or_performance_accepted=False));return
    raise ValueError(command)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('command',choices=['build','qualify']);a.add_argument('--study',type=Path,required=True);v=a.parse_args()
    try:main(v.study.resolve(),v.command)
    except BaseException as e:
        f=v.study/f'FAILED_{v.command}.json'
        if not f.exists():write(f,dict(error=repr(e)))
        raise
