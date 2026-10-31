"""Single bounded, unprivileged rejection screen; never an adoption benchmark."""
from pathlib import Path
import argparse, hashlib, json, os, subprocess, time

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text())
def write(p,v):
    with Path(p).open('x') as f: json.dump(v,f,indent=2);f.write('\n')
def clocks():
    paths=list(Path('/sys/class/devfreq').glob('*/cur_freq'))
    paths+=list(Path('/sys/devices/system/cpu/cpufreq').glob('policy*/scaling_cur_freq'))
    result={}
    for p in paths:
        try: result[str(p)]=p.read_text().strip()
        except OSError as e: result[str(p)]=str(e)
    return result
def main(root):
    ready=read(root/'NATIVE_READY.json');done=read(root/'build/COMPLETE.json')
    assert read(root/'qualification/COMPLETE.json')['all_outputs_bitexact']
    assets={str(root/n):h for n,h in ready['files'].items()}
    assets.update(ready['external'])
    assets.update({str(root/'build'/n):h for n,h in done['engines'].items()})
    current=read(root/'build/CURRENT_REFERENCE.json')
    assert current['tactic']=='0x698ab7d6de17ffeb' and current['byteexact_cases']==['real','generated']
    assets[str(root/'build/conv3_reference_current/model.engine')]=current['engine_sha256']
    lib=root/'build/libconv35_window_pack.so';assets[str(lib)]=done['library_sha256']
    assets[str(Path(__file__).resolve())]=sha(__file__)
    assets['/usr/bin/trtexec']=sha('/usr/bin/trtexec')
    for n,h in assets.items(): assert sha(n)==h,n
    for p in Path('/proc').glob('[0-9]*/cmdline'):
        try: name=Path(os.fsdecode(p.read_bytes().split(b'\0')[0])).name
        except OSError: continue
        assert name not in ['trtexec','ncu','nsys','optimization_runner','p3_cache_builder','check_native'],name
    out=root/'diagnostic';out.mkdir(exist_ok=False)
    env=dict(os.environ,LD_PRELOAD=ready['LD_PRELOAD']+':'+str(lib),OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4')
    specs=[]
    for i in [3,5]:
        for j,label in enumerate(['reference','candidate','candidate','reference']): specs.append((i,f'{j+1:02d}_{label}',label,False))
        for label in ['reference','candidate']: specs.append((i,'profile_'+label,label,True))
    write(out/'PLAN.json',dict(scope='unprivileged_isolated_conv_including_pack_rejection_screen',order=specs,formal_adoption_evidence=False,assets=assets))
    rows=[]
    for i,name,label,profile in specs:
        d=out/f'conv{i}_{name}';d.mkdir()
        engine=f'conv{i}_{label}'+('_current' if i==3 and label=='reference' else '')
        cmd=['/usr/bin/trtexec','--loadEngine='+str(root/f'build/{engine}/model.engine'),'--loadInputs=a:'+ready['fixtures'][str(i)],'--noDataTransfers','--infStreams=1','--warmUp=1000','--duration='+('0' if profile else '3'),'--iterations='+('100' if profile else '400'),'--avgRuns=100','--exportTimes='+str(d/'times.json')]
        if profile: cmd+=['--dumpProfile','--separateProfileRun','--exportProfile='+str(d/'profile.json'),'--dumpLayerInfo','--exportLayerInfo='+str(d/'layers.json')]
        write(d/'command.json',cmd);before=clocks();start=time.time_ns()
        with (d/'run.log').open('xb') as log: q=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,env=env,timeout=120)
        write(d/'execution.json',dict(returncode=q.returncode,start_ns=start,end_ns=time.time_ns(),clocks_before=before,clocks_after=clocks()))
        assert q.returncode==0 and '&&&& PASSED TensorRT.trtexec' in (d/'run.log').read_text()
        values=[v['computeMs'] for v in read(d/'times.json')]
        row=dict(index=i,id=name,label=label,profile=profile,mean_ms=sum(values)/len(values),samples=len(values));rows.append(row);print(json.dumps(row),flush=True)
    assert all(sha(n)==h for n,h in assets.items())
    write(out/'COMPLETE.json',dict(rows=rows,assets_unchanged=True,formal_adoption_evidence=False,limitations=['Isolated target including pack; no producer/consumer scope or full model.','Unprivileged exploratory measurement, not original monitored formal protocol.','No full validation or application FPS claim.']))
    write(out/'artifact_sha256.json',{str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file()})
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--study',type=Path,required=True);args=parser.parse_args();main(args.study.resolve())
