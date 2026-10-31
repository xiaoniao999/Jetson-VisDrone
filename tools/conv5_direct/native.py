"""One fixed-design compile and native numeric qualification, no timing/adoption."""
from pathlib import Path
import argparse, hashlib, json, os, subprocess, time
import numpy as np
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def read(f):return json.loads(Path(f).read_text())
def write(f,v):
    with Path(f).open('x') as s:json.dump(v,s,indent=2);s.write('\n')
def main(r):
    ready=read(r/'READY.json')
    for n,h in ready['files'].items():assert sha(r/n)==h,n
    for n,h in ready['external'].items():assert sha(n)==h,n
    assert json.loads(subprocess.check_output([ready['property_probe']],text=True))==ready['device']
    for f in Path('/proc').glob('[0-9]*/cmdline'):
        try:name=Path(os.fsdecode(f.read_bytes().split(b'\0')[0])).name
        except OSError:continue
        assert name not in ['trtexec','optimization_runner','ncu','nsys','p3_cache_builder','check_native','direct5_probe']
    out=r/'native';out.mkdir(exist_ok=False);logs=out/'logs';logs.mkdir()
    write(out/'ENTRY.json',dict(source_sha256=sha(__file__),scope='one_native_design_numeric_only',ready_sha256=sha(r/'READY.json')))
    def run(name,cmd):
        cmd=list(map(str,cmd));write(logs/(name+'.command.json'),cmd);start=time.monotonic()
        with(logs/(name+'.stdout')).open('xb')as so,(logs/(name+'.stderr')).open('xb')as se:q=subprocess.run(cmd,stdout=so,stderr=se,timeout=240)
        write(logs/(name+'.execution.json'),dict(returncode=q.returncode,wall_seconds=time.monotonic()-start));assert q.returncode==0,name
        print(name+' pass',flush=True)
    lib=out/'libdirect5.so';probe=out/'direct5_probe'
    run('compile',['/usr/local/cuda/bin/nvcc','-std=c++17','-O3','-arch=sm_87','-lineinfo','-Xptxas=-v','-shared','-Xcompiler=-fPIC',r/'source/implicit.cu','-o',lib])
    run('compile_probe',['/usr/local/cuda/bin/nvcc','-std=c++17','-O2',r/'source/probe.cpp','-ldl','-o',probe])
    run('resource',[probe,lib,'--resource-only']);rows=[]
    for mode in ['generated','real']:
        for debug in [1,0]:
            prefix=out/f'{mode}_debug{debug}';run(prefix.name,[probe,lib,r/mode,r/'oracle',prefix,str(debug)])
            got=np.fromfile(str(prefix)+'.i8.bin',np.int8);ref=np.fromfile(r/mode/'reference.i8.bin',np.int8);assert got.shape==ref.shape
            delta=np.abs(got.astype(np.int16)-ref.astype(np.int16));row=dict(mode=mode,debug=debug,i8_different=int(np.count_nonzero(delta)),max_abs_i8=int(delta.max()),output_sha256=sha(str(prefix)+'.i8.bin'))
            if debug:
                actual=np.fromfile(str(prefix)+'.s32.bin',np.int32);oracle=np.fromfile(r/mode/'oracle.s32.bin',np.int32);assert actual.shape==oracle.shape
                row['s32_different']=int(np.count_nonzero(actual!=oracle));assert row['s32_different']==0,'Integer convolution mismatch'
            else:assert got.tobytes()==(out/f'{mode}_debug1.i8.bin').read_bytes(),'Debug and production output differ'
            rows.append(row);print(json.dumps(row),flush=True)
    write(out/'COMPLETE.json',dict(rows=rows,all_i8_exact=all(q['i8_different']==0 for q in rows),s32_exact=True,resource=read(logs/'resource.stdout'),library_sha256=sha(lib),probe_sha256=sha(probe),performance_measured=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--study',type=Path,required=True);a=p.parse_args();main(a.study.resolve())
