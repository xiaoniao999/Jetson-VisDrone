"""Bounded native pure-copy comparison. No model replacement or sudo."""
from pathlib import Path
import json,hashlib,os,subprocess,time,statistics
import numpy as np
read=lambda f:json.loads(f.read_text())
def sha(f):
    with Path(f).open('rb')as s:return hashlib.file_digest(s,'sha256').hexdigest()
def write(f,v):
    with f.open('x')as s:json.dump(v,s,indent=2)
def main():
    r=Path(__file__).resolve().parents[1];ready=read(r/'READY.json')
    for n,h in ready['files'].items():assert sha(r/n)==h,n
    for n,h in ready['external'].items():assert sha(n)==h,n
    assert json.loads(subprocess.check_output([ready['property_probe']],text=True))==ready['device']
    for f in Path('/proc').glob('[0-9]*/cmdline'):
        try:args=f.read_bytes().split(b'\0');name=Path(os.fsdecode(args[0])).name
        except OSError:continue
        assert name not in ['trtexec','optimization_runner','ncu','nsys','p3_cache_builder','check_native'],'GPU task active'
    v2=read(r/'V2_READY.json')
    for n,h in v2['files'].items():assert sha(r/n)==h,n
    for n,h in v2['reused_board_files'].items():assert sha(r/n)==h,n
    assert read(r/'FINITE_DOMAIN.json')['status']=='both_target_half_outputs_finite_for_all_INT8_input_values'
    assert not(r/'NUMERIC_V2.json').exists()and not(r/'screen').exists(),'V2 already started'
    env=dict(os.environ,LD_PRELOAD=ready['LD_PRELOAD'],OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENCV_FOR_THREADS_NUM='4',PYTHONDONTWRITEBYTECODE='1')
    def run(name,cmd):
        cmd=list(map(str,cmd));write(r/'logs'/f'{name}.command.json',cmd);start=time.time_ns()
        with(r/'logs'/f'{name}.log').open('x')as log:q=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,env=env,timeout=600)
        write(r/'logs'/f'{name}.execution.json',dict(returncode=q.returncode,start_ns=start,end_ns=time.time_ns()));assert q.returncode==0,name
        print(name,'pass',flush=True)
    lib=r/'build/libm19_layout.so'
    assert sha(lib)==v2['reused_board_files']['build/libm19_layout.so']
    env['LD_PRELOAD']+=':'+str(lib);numeric=[]
    for c in [384,768]:
        for label in ['reference','candidate']:
            if (c,label)!=(384,'reference'):run(f'build_c{c}_{label}',[ready['builder'],r/f'graphs/c{c}_{label}.onnx',r/f'build/c{c}_{label}','chw32','hwc8'])
            for mode in ['all_bits','address_random','finite']:
                d=r/f'fixtures/c{c}_{mode}';out=r/'build'/f'v2_c{c}_{label}_{mode}'
                run(f'v2_check_c{c}_{label}_{mode}',[ready['checker'],r/f'build/c{c}_{label}/model.engine',d,out])
                expected=np.fromfile(d/'expected.bin',np.uint16);actual=np.fromfile(Path(str(out)+'.cls.bin'),np.uint16)
                assert actual.size==expected.size==4*c*1600
                if label=='candidate' or mode=='finite':assert np.array_equal(expected,actual),(c,label,mode)
                else:
                    nan=((expected&0x7c00)==0x7c00)&((expected&0x3ff)!=0)
                    assert np.array_equal(expected[~nan],actual[~nan]) and np.all(actual[nan]==0x7fff),(c,label,mode)
                numeric.append(dict(channels=c,label=label,mode=mode,half_bitpatterns_compared=4*c*1600,expected_sha256=sha(d/'expected.bin'),actual_sha256=sha(Path(str(out)+'.cls.bin'))))
    write(r/'NUMERIC_V2.json',dict(status='candidate_all_bits_exact_reference_finite_exact_NaN_canonicalization_retained',rows=numeric,library_sha256=sha(lib)))
    (r/'screen').mkdir();rows=[]
    for c in [384,768]:
        for i,label in enumerate(['reference','candidate','candidate','reference']*2,1):
            name=f'c{c}_{i:02d}_{label}';d=r/'screen'/name;d.mkdir();cmd=['/usr/bin/trtexec','--loadEngine='+str(r/f'build/c{c}_{label}/model.engine'),'--loadInputs=a:'+str(r/f'fixtures/c{c}_finite/a.bin'),'--noDataTransfers','--infStreams=1','--warmUp=1000','--duration=2','--iterations=1000','--avgRuns=100','--exportTimes='+str(d/'times.json')]
            run(name,cmd);vals=[x['computeMs']for x in read(d/'times.json')];row=dict(channels=c,id=name,label=label,mean_ms=statistics.mean(vals),samples=len(vals));rows.append(row);print(json.dumps(row),flush=True)
    write(r/'COMPLETE.json',dict(status='numeric_and_paired_pure_copy_screen_complete',rows=rows,full_module_unmeasured=True,no_adoption=True,formal_resources_qualified=False))
if __name__=='__main__':main()
