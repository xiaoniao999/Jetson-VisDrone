"""Bounded native model8 build, numeric qualification and exploratory screen."""
from pathlib import Path
import argparse,json,hashlib,os,subprocess,time,statistics
import numpy as np
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,x):
    with p.open('x') as f:json.dump(x,f,indent=2);f.write('\n')
def main(r,phase):
    for n,h in read(r/'bound/READY.json')['files'].items():assert sha(r/n)==h,n
    plan=read(r/'oracle_v2/PLAN.json');ready=read(r/'READY.json')
    for n,h in read(r/'oracle_v2/READY.json')['files'].items():assert sha(r/n)==h,n
    for n,h in ready['files'].items():assert sha(r/n)==h,n
    for n,h in ready['external'].items():assert sha(n)==h,n
    assert json.loads(subprocess.check_output([ready['property_probe']],text=True))==ready['device']
    for f in Path('/proc').glob('[0-9]*/cmdline'):
        try:n=Path(os.fsdecode(f.read_bytes().split(b'\0')[0])).name
        except OSError:continue
        assert n not in ['trtexec','ncu','nsys','optimization_runner','check_native','p3_cache_builder']
    env=dict(os.environ,LD_PRELOAD=ready['LD_PRELOAD'],OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1')
    logs=r/'logs';logs.mkdir(exist_ok=True)
    def run(name,cmd):
        cmd=list(map(str,cmd));write(logs/(name+'.command.json'),cmd);start=time.time_ns()
        with (logs/(name+'.stdout')).open('xb') as so,(logs/(name+'.stderr')).open('xb') as se:
            q=subprocess.run(cmd,env=env,stdout=so,stderr=se,timeout=1800)
        write(logs/(name+'.execution.json'),dict(returncode=q.returncode,start_ns=start,end_ns=time.time_ns()))
        assert q.returncode==0,name
        print(name+' pass',flush=True)
    build=r/'oracle_v2/build';lib=r/'build/libm8_residual_pack.so'
    if phase=='build':
        build.mkdir(exist_ok=False)
        assert sha(lib)==read(r/'build/COMPLETE.json')['library_sha256']
        env['LD_PRELOAD']+=':'+str(lib)
        for c in plan['cases']:
            for label in ['reference','candidate']:
                name=f'oracle_{c["index"]}_{label}'
                run('v2_'+name,[ready['builder'],r/'oracle_v2/graphs'/(name+'.onnx'),build/name,','.join(['chw32']*len(c['inputs'])),'chw32,linear,linear' if label=='reference' else 'chw32'])
        write(build/'COMPLETE.json',dict(library_sha256=sha(lib),engines={str(p.relative_to(build)):sha(p) for p in build.glob('*/model.engine')}));return
    done=read(build/'COMPLETE.json');assert sha(lib)==done['library_sha256']
    for n,h in done['engines'].items():assert sha(build/n)==h,n
    env['LD_PRELOAD']+=':'+str(lib)
    if phase in ['smoke','exhaustive']:
        out=r/('v2_'+phase);out.mkdir(exist_ok=False);records=[]
        finite=np.arange(65536,dtype=np.uint16);finite=finite[(finite&0x7c00)!=0x7c00]
        count=4*192*20*20;total=len(finite)*256
        for c in plan['cases']:
            for chunk in (range((total+count-1)//count) if phase=='exhaustive' else [-1]):
                d=out/f'case{c["index"]}_chunk{chunk+1}';d.mkdir();k=np.arange(count,dtype=np.int64)
                if chunk<0:bits=finite[k%len(finite)];skip=((k*73+k//len(finite))%256).astype(np.uint8)
                else:k=(k+chunk*count)%total;bits=finite[k//256];skip=(k%256).astype(np.uint8)
                bits.tofile(d/'a.bin');skip.tofile(d/'b.bin')
                if c['concat']:finite[(np.arange(count)*37)%len(finite)].tofile(d/'c.bin')
                for label in ['reference','candidate']:run(f'v2_{phase}_{d.name}_{label}',[ready['checker'],build/f'oracle_{c["index"]}_{label}/model.engine',d,d/label])
                a=np.fromfile(d/'reference.cls.bin',np.int8);b=np.fromfile(d/'candidate.cls.bin',np.int8)
                assert a.size==b.size==count*(1+c['concat']);bad=np.flatnonzero(a!=b)
                row=dict(case=c['index'],chunk=chunk,different=len(bad),elements=a.size,witnesses=[dict(offset=int(i),reference=int(a[i]),candidate=int(b[i])) for i in bad[:20]],files={p.name:sha(p) for p in d.glob('*.bin')})
                write(d/'COMPARISON.json',row);records.append(row)
                assert not len(bad),str(d)+' numerical mismatch'
        write(out/'COMPLETE.json',dict(status='byteexact',all_finite_half_by_all_int8=phase=='exhaustive',unique_pairs_per_case=total if phase=='exhaustive' else None,cases=records));return
    if phase=='fixture':
        out=r/'fixture_build';out.mkdir(exist_ok=False)
        run('fixture_build',[ready['builder'],r/'graphs/fixture_prefix.onnx',out/'prefix','chw32','chw32'])
        run('fixture_execute',[ready['checker'],out/'prefix/model.engine',r/'fixtures/prefix',out/'prefix_output'])
        f=out/'prefix_output.cls.bin';assert f.stat().st_size==4*768*20*20
        dest=r/'fixtures/real';dest.mkdir(exist_ok=False);(dest/'a.bin').write_bytes(f.read_bytes())
        write(dest/'IDENTITY.json',dict(sha256=sha(dest/'a.bin'),source='Current graph model7 applied to historical model6 output. Not performance evidence.',prefix_engine_sha256=sha(out/'prefix/model.engine'),prefix_input_sha256={n:sha(r/'fixtures/prefix'/n)for n in ['a.bin']}));return
    if phase=='neighborhood':
        assert read(r/'v2_exhaustive/COMPLETE.json')['all_finite_half_by_all_int8']
        out=r/'neighborhood_bound';out.mkdir(exist_ok=False);(out/'empty.tsv').write_text('')
        for label in ['reference','candidate']:
            cmd=[ready['builder'],r/f'graphs/neighborhood_{label}.onnx',out/label,'chw32','chw32']
            cmd += [r/f'neighborhood/{label}/timing.cache',r/'bound/patch.tsv']
            run('bound_neighborhood_'+label,cmd)
        rows=[]
        for mode in ['generated','real']:
            d=out/mode;d.mkdir()
            if mode=='real':
                assert sha(r/'fixtures/real/a.bin')==read(r/'fixtures/real/IDENTITY.json')['sha256']
                (d/'a.bin').write_bytes((r/'fixtures/real/a.bin').read_bytes())
            else:np.random.default_rng(20261031).integers(-128,128,4*768*20*20,dtype=np.int8).tofile(d/'a.bin')
            for label in ['reference','candidate']:run('bound_neighborhood_'+mode+'_'+label,[ready['checker'],out/label/'model.engine',d,d/label])
            a=np.fromfile(d/'reference.cls.bin',np.int8);b=np.fromfile(d/'candidate.cls.bin',np.int8)
            assert a.size==b.size==4*768*20*20
            row=dict(mode=mode,elements=a.size,different=int(np.count_nonzero(a!=b)));rows.append(row)
        write(out/'COMPLETE.json',dict(rows=rows,engines={label:sha(out/label/'model.engine') for label in ['reference','candidate']}))
        assert all(x['different']==0 for x in rows),'Whole model8 differs';return
    assert phase=='screen';done=read(r/'neighborhood_bound/COMPLETE.json');assert all(x['different']==0 for x in done['rows'])
    for label,h in done['engines'].items():assert sha(r/f'neighborhood_bound/{label}/model.engine')==h
    out=r/'screen_bound';out.mkdir(exist_ok=False);order=['reference','candidate','candidate','reference']*2;rows=[]
    write(out/'PLAN.json',dict(order=order,scope=plan['scope'],formal_power_thermal_RSS_acceptance=False))
    for j,label in enumerate(order+['profile_reference','profile_candidate'],1):
        profile=label.startswith('profile_');name=f'{j:02d}_{label}';label=label.removeprefix('profile_');d=out/name;d.mkdir()
        cmd=['/usr/bin/trtexec','--loadEngine='+str(r/f'neighborhood_bound/{label}/model.engine'),'--loadInputs=a:'+str(r/'fixtures/real/a.bin'),'--noDataTransfers','--infStreams=1','--warmUp=1000','--duration='+('0' if profile else '5'),'--iterations='+('100' if profile else '400'),'--avgRuns=100','--exportTimes='+str(d/'times.json')]
        if profile:cmd+=['--dumpProfile','--separateProfileRun','--exportProfile='+str(d/'profile.json'),'--dumpLayerInfo','--exportLayerInfo='+str(d/'layers.json')]
        run('bound_'+name,cmd);assert '&&&& PASSED TensorRT.trtexec' in (logs/('bound_'+name+'.stdout')).read_text()
        vals=[x['computeMs'] for x in read(d/'times.json')];row=dict(id=name,label=label,profile=profile,mean_ms=statistics.mean(vals),samples=len(vals));rows.append(row);print(json.dumps(row),flush=True)
    write(out/'COMPLETE.json',dict(rows=rows,no_adoption=True))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['build','smoke','exhaustive','fixture','neighborhood','screen']);p.add_argument('--study',type=Path,required=True);a=p.parse_args();main(a.study.resolve(),a.phase)
