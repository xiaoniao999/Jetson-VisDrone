"""Two explicit eligibility hypotheses; never equate sparse weights with sparse math."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,time
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def read(f):return json.loads(Path(f).read_text())
def write(f,v):
    with Path(f).open('x')as s:json.dump(v,s,indent=2);s.write('\n')
def main(r):
    ready=read(r/'READY.json');p=read(r/'eligibility_probes/PLAN.json');build=read(r/'build/COMPLETE.json')
    assert(r/'screen/COMPLETE.json').exists(),'First screen not complete'
    for n,h in ready['files'].items():assert sha(r/n)==h,n
    for n,h in ready['external'].items():assert sha(n)==h,n
    for n,h in p['files'].items():assert sha(r/'eligibility_probes'/n)==h,n
    assert sha(p['window_library'])==p['window_library_sha256']
    builder=r/'build/sparse_builder';assert sha(builder)==build['builder_sha256']
    for f in Path('/proc').glob('[0-9]*/cmdline'):
        try:name=Path(os.fsdecode(f.read_bytes().split(b'\0')[0])).name
        except OSError:continue
        assert name not in ['trtexec','ncu','nsys','optimization_runner','sparse_builder','p3_cache_builder','check_native']
    d=r/'probe_build';d.mkdir(exist_ok=False);logs=d/'logs';logs.mkdir();env=dict(os.environ,LD_PRELOAD=ready['LD_PRELOAD']+':'+p['window_library'],OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4')
    for label in ['conv_only','pack_sparse']:
        cmd=list(map(str,[builder,r/'eligibility_probes'/(label+'.onnx'),d/label,'chw32','chw32','sparse']));write(logs/(label+'.command.json'),cmd);start=time.time_ns()
        with(logs/(label+'.stdout')).open('xb')as so,(logs/(label+'.stderr')).open('xb')as se:q=subprocess.run(cmd,env=env,stdout=so,stderr=se,timeout=1200)
        write(logs/(label+'.execution.json'),dict(returncode=q.returncode,start_ns=start,end_ns=time.time_ns()));assert q.returncode==0,label
        print(label+' build complete',flush=True)
    write(d/'COMPLETE.json',dict(status='two_eligibility_probes_built',source_sha256=sha(__file__),layers={label:read(d/label/'layers.json')for label in ['conv_only','pack_sparse']},engines_sha256={label:sha(d/label/'model.engine')for label in ['conv_only','pack_sparse']},not_accuracy_or_performance_accepted=True))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--study',type=Path,required=True);a=p.parse_args();main(a.study.resolve())
