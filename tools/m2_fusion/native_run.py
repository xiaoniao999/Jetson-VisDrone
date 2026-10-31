"""Isolated native construction and exhaustive C48 qualification; no timing."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import numpy as np

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,v):
    with Path(p).open('x') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')

def main(root, command):
    plan=read(root/'PLAN.json');ready=read(root/'NATIVE_READY.json')
    for name,h in ready['files'].items():assert sha(root/name)==h,name
    for name,h in ready['external'].items():assert sha(name)==h,name
    for f in Path('/proc').glob('[0-9]*/cmdline'):
        try:args=f.read_bytes().split(b'\0');name=Path(os.fsdecode(args[0])).name
        except (OSError,ValueError):continue
        assert name not in ['trtexec','optimization_runner','ncu','nsys','p3_cache_builder','check_native','numeric_probe'],'Other GPU work active'
    build=root/'build';logs=root/'native_logs';logs.mkdir(exist_ok=True)
    env=dict(os.environ,LD_PRELOAD=ready['LD_PRELOAD'],OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1')
    def run(name,argv,extra=None):
        write(logs/(name+'.command.json'),list(map(str,argv)))
        with (logs/(name+'.stdout')).open('xb') as so,(logs/(name+'.stderr')).open('xb') as se:
            p=subprocess.run(list(map(str,argv)),env=extra or env,stdout=so,stderr=se,timeout=1800)
        write(logs/(name+'.execution.json'),dict(returncode=p.returncode))
        assert p.returncode==0,name
        print(json.dumps(dict(step=name,status='pass')),flush=True)
    if command=='build':
        build.mkdir(exist_ok=False)
        run('compile_plugin',['/usr/local/cuda/bin/nvcc','-std=c++17','-O3','-arch=sm_87','-lineinfo','-Xptxas=-v',
            '-shared','-Xcompiler=-fPIC','-I/usr/include/aarch64-linux-gnu',root/'source/residual_pack.cu',
            '-lnvinfer','-lnvinfer_plugin','-o',build/'libm2_residual_pack.so'])
        env['LD_PRELOAD']+=':'+str(build/'libm2_residual_pack.so')
        for c in plan['cases']:
            for label in ['reference','candidate']:
                run(f'oracle_{c["index"]}_{label}',[ready['builder'],root/f'graphs/oracle_{c["index"]}_{label}.onnx',
                    build/f'oracle_{c["index"]}_{label}',','.join(['chw32']*len(c['inputs'])),'chw32'])
        write(build/'COMPLETE.json',dict(status='built_unqualified',library_sha256=sha(build/'libm2_residual_pack.so'),
            engines={str(p.relative_to(build)):sha(p)for p in build.glob('*/model.engine')}))
        return
    complete=read(build/'COMPLETE.json')
    assert sha(build/'libm2_residual_pack.so')==complete['library_sha256']
    for name,h in complete['engines'].items():assert sha(build/name)==h
    env['LD_PRELOAD']+=':'+str(build/'libm2_residual_pack.so')
    if command in ['smoke','exhaustive']:
        out=root/command;out.mkdir(exist_ok=False)
        finite=np.arange(65536,dtype=np.uint16);finite=finite[(finite&0x7c00)!=0x7c00]
        count=4*48*160*160;total=len(finite)*256
        # CHW32 physical padding contains poison values, not valid activations.
        def packed(v,pad):
            logical=v.reshape(4,48,160,160);buf=np.full((4,64,160,160),pad,dtype=v.dtype)
            buf[:,:48]=logical
            return buf.reshape(4,2,32,160,160).transpose(0,1,3,4,2).copy()
        records=[]
        for c in plan['cases']:
            chunks=range((total+count-1)//count)if command=='exhaustive'else [-1]
            for chunk in chunks:
                d=out/f'case{c["index"]}_chunk{chunk+1}';d.mkdir()
                k=np.arange(count,dtype=np.int64)
                if chunk<0:bits=finite[k%len(finite)];skips=((k*73+k//len(finite))%256).astype(np.uint8).view(np.int8)
                else:k=(k+chunk*count)%total;bits=finite[k//256];skips=(k%256).astype(np.uint8).view(np.int8)
                packed(bits,0x7e00).tofile(d/'a.bin');packed(skips,97).tofile(d/'b.bin')
                if c['concat']:packed(((np.arange(count)*37)%256).astype(np.uint8).view(np.int8),-99).tofile(d/'c.bin')
                for label in ['reference','candidate']:
                    run(f'{command}_{d.name}_{label}',[ready['checker'],build/f'oracle_{c["index"]}_{label}/model.engine',d,d/label])
                x=np.fromfile(d/'reference.cls.bin',np.int8);y=np.fromfile(d/'candidate.cls.bin',np.int8)
                channels=96 if c['concat'] else 64
                assert x.size==y.size==4*channels*160*160
                # Ignore native padding contents, require candidate padding initialized to zero.
                xx=x.reshape(4,channels//32,160,160,32).transpose(0,1,4,2,3).reshape(4,channels,160,160)
                yy=y.reshape(4,channels//32,160,160,32).transpose(0,1,4,2,3).reshape(4,channels,160,160)
                logical=96 if c['concat']else 48
                bad=np.argwhere(xx[:,:logical]!=yy[:,:logical]);padding_ok=c['concat']or bool(np.all(yy[:,48:]==0))
                record=dict(case=c['index'],chunk=chunk,different=len(bad),padding_zero=bool(padding_ok),
                    output_sha256={label:sha(d/(label+'.cls.bin'))for label in ['reference','candidate']},
                    witnesses=[dict(index=v.tolist(),native=int(xx[tuple(v)]),candidate=int(yy[tuple(v)]))for v in bad[:20]])
                write(d/'COMPARISON.json',record);records.append(record)
                assert not len(bad)and padding_ok,f'{d.name} native mismatch; retained witnesses'
                write(d/'INPUT_SHA256.json',{p.name:sha(p)for p in d.glob('[abc].bin')})
        write(out/'COMPLETE.json',dict(status='native_C48_outputs_byteexact',all_finite_Half_by_all_INT8=command=='exhaustive',
            unique_pairs_per_scale=total if command=='exhaustive'else None,cases=records,
            limitation='Primitive oracle validation only;current full native math identity and complete19Conv qualification still required.'))
        return
    if command=='neighborhood':
        assert read(root/'exhaustive/COMPLETE.json')['all_finite_Half_by_all_INT8']
        out=root/'neighborhood';out.mkdir(exist_ok=False);(out/'empty.tsv').write_text('')
        for label in ['reference','candidate']:
            args=[ready['builder'],root/f'graphs/neighborhood_{label}.onnx',out/label,'linear','chw32']
            if label=='candidate':args += [out/'reference/timing.cache',out/'empty.tsv','--new-graph-keys']
            run('neighborhood_'+label,args)
        for mode in ['generated','real']:
            d=out/mode;d.mkdir()
            if mode=='real':
                src=Path(ready['real_images']);assert src.stat().st_size==4*3*640*640*4
                (d/'images.bin').write_bytes(src.read_bytes())
            else:
                np.random.default_rng(20261031).random((4,3,640,640),dtype=np.float32).tofile(d/'images.bin')
            for label in ['reference','candidate']:
                run(mode+'_neighborhood_'+label,[ready['checker'],out/label/'model.engine',d,d/label])
            assert (d/'reference.cls.bin').read_bytes()==(d/'candidate.cls.bin').read_bytes(),mode+' outputs differ'
        write(out/'NUMERICAL_COMPLETE.json',dict(status='generated_real_original19Conv_outputs_byteexact',
            actual_tactics_formats_still_require_review=True,engines={label:sha(out/label/'model.engine')for label in ['reference','candidate']}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['build','smoke','exhaustive','neighborhood']);p.add_argument('--study',type=Path,required=True)
    a=p.parse_args()
    try:main(a.study.resolve(),a.command)
    except BaseException as e:
        f=a.study/f'FAILURE_{a.command}.json'
        if not f.exists():write(f,dict(error=repr(e)))
        raise
