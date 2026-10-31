"""One cached complete16Conv build, all-Half output check and paired screen."""
from pathlib import Path
import json,hashlib,subprocess,os,time,statistics,re
read=lambda f:json.loads(f.read_text())
def sha(f):
    with Path(f).open('rb')as s:return hashlib.file_digest(s,'sha256').hexdigest()
def write(f,v):
    with f.open('x')as s:json.dump(v,s,indent=2)
def main():
    d=Path(__file__).resolve().parent;r=d.parent;proof=read(d/'READY.json');old=read(r/'READY.json')
    for n,h in proof['files'].items():assert sha(d/n)==h,n
    for v in proof['references'].values():assert sha(v['path'])==v['sha256']
    for n,h in old['external'].items():assert sha(n)==h,n
    lib=r/'build/libm2_compact.so';assert sha(lib)==proof['library_sha256']
    for f in Path('/proc').glob('[0-9]*/cmdline'):
        try:name=Path(os.fsdecode(f.read_bytes().split(b'\0')[0])).name
        except OSError:continue
        assert name not in ['trtexec','optimization_runner','ncu','nsys','p3_cache_builder','check_native','check_and_screen'],'Other GPU work active'
    out=r/'unary_run';out.mkdir(exist_ok=False);env=dict(os.environ,LD_PRELOAD=old['LD_PRELOAD']+':'+str(lib),OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENCV_FOR_THREADS_NUM='4',PYTHONDONTWRITEBYTECODE='1');refs=proof['references']
    def run(name,cmd):
        cmd=list(map(str,cmd));write(out/(name+'.command.json'),cmd);start=time.time_ns()
        with(out/(name+'.log')).open('x')as log:q=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=1800)
        write(out/(name+'.execution.json'),dict(returncode=q.returncode,start_ns=start,end_ns=time.time_ns()));assert q.returncode==0,name;print(name,'pass',flush=True)
    run('build',[old['builder'],d/'neighborhood_candidate.onnx',out/'candidate','linear','chw32',refs['timing_cache']['path'],d/'empty.tsv','--new-graph-keys'])
    engines=dict(reference=refs['reference_engine']['path'],candidate=str(out/'candidate/model.engine'));results=[]
    for mode in ['generated','real']:
        fixture=Path(refs[mode+'_input']['path']).parent
        for label,engine in engines.items():
            prefix=out/f'{mode}_{label}';run(mode+'_'+label,[old['checker'],engine,fixture,prefix]);actual=Path(str(prefix)+'.cls.bin');assert sha(actual)==refs['expected_'+mode]['sha256'],(mode,label)
            results.append(dict(mode=mode,label=label,sha256=sha(actual)))
    layers={label:read(out/f'real_{label}.layers.json')['Layers']for label in engines}
    def sig(x):
        return {k:v for k,v in x.items()if k not in ['Name','Metadata','StreamId','Inputs','Outputs']},[[{k:v for k,v in z.items()if k!='Name'}for z in x[io]]for io in ['Inputs','Outputs']]
    for name in proof['Conv_nodes']:
        found={k:[v for v in ls if v['LayerType']in ['CaskConvolution','CaskJitConv','CaskGemmConvolution']and name in re.findall(r'\[ONNX Layer: ([^\]]+)\]',v.get('Metadata',''))]for k,ls in layers.items()}
        assert all(len(v)==1 for v in found.values())and sig(found['reference'][0])==sig(found['candidate'][0]),('Conv changed',name)
    write(out/'NUMERIC_COMPLETE.json',dict(status='whole19Conv_INT8_bitexact',rows=results,engines={k:dict(path=v,sha256=sha(v))for k,v in engines.items()}))
    rows=[]
    for i,label in enumerate(['reference','candidate','candidate','reference']*2,1):
        name=f'{i:02d}_{label}';folder=out/name;folder.mkdir();run(name,['/usr/bin/trtexec','--loadEngine='+engines[label],'--loadInputs=images:'+refs['real_input']['path'],'--useCudaGraph','--noDataTransfers','--infStreams=1','--warmUp=1000','--duration=5','--iterations=400','--avgRuns=100','--exportTimes='+str(folder/'times.json')]);vals=[x['computeMs']for x in read(folder/'times.json')];row=dict(id=name,label=label,mean_ms=statistics.mean(vals),samples=len(vals));rows.append(row);print(json.dumps(row),flush=True)
    write(out/'COMPLETE.json',dict(rows=rows,formal_resources_qualified=False,no_full_engine_build=True))
if __name__=='__main__':main()
