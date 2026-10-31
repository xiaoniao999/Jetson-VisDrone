"""No rebuild: all-image Graph parity, then one bounded paired launch screen."""
from pathlib import Path
import json,hashlib,os,subprocess,time,traceback
R=Path(__file__).resolve().parent;P=R.parents[1]
read=lambda f:json.loads(f.read_text())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
def write(f,v):
    with f.open('x')as s:json.dump(v,s,indent=2)
def verify():
    for n,h in read(R/'READY.json').items():assert sha(R/n)==h,n
    plan=read(R/'PLAN.json');identity=read(R/'runner_identity.json');libs=read(R/'runtime_extensions.json')
    for x in [plan['engine'],identity,*libs['extensions'].values()]:assert sha(Path(x['path']))==x['sha256']
    for n,h in identity['source_sha256'].items():assert sha(P/n)==h,n
    assert os.environ.get('LD_PRELOAD')==libs['LD_PRELOAD']
    assert all(os.environ.get(k)=='4'for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OPENCV_FOR_THREADS_NUM'])
    probe=read(R/'board_property_probe.json');assert sha(Path(probe['path']))==probe['sha256'];assert json.loads(subprocess.check_output([probe['path']],text=True))==probe['accepted_properties']
    for f in Path('/proc').glob('[0-9]*/cmdline'):
        try:args=[s.decode()for s in f.read_bytes().split(b'\0')if s]
        except(OSError,UnicodeDecodeError):continue
        assert not args or Path(args[0]).name not in ['trtexec','optimization_runner','ncu','nsys','check_native'],'GPU work active'
    return plan,identity
def execute(d,cmd):
    d.mkdir(exist_ok=False);write(d/'command.json',cmd);start=time.time_ns()
    with(d/'run.log').open('x')as f:q=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,timeout=600)
    write(d/'execution.json',dict(returncode=q.returncode,start_ns=start,end_ns=time.time_ns()));assert q.returncode==0,d
    return read(d/'session/summary.json')
def main():
    plan,identity=verify();assert not(R/'quality').exists()and not(R/'screen').exists(),'Already started;do not repeat'
    (R/'quality').mkdir();old=read(R/'reference_full_run.json');assert len(old['records'])==548
    assert old['engine_sha256']==plan['engine']['sha256']and old['runner_sha256']==identity['sha256']
    results=[]
    for c,records in [(1,old['records']),(2,old['records'][:8])]:
        d=R/'quality'/f'graph_c{c}';images=R/'quality'/f'images_c{c}.txt'
        paths=[P/'outputs/trt_quality_20261019_v2/images/val'/x['image']for x in records]
        for f,x in zip(paths,records):assert sha(f)==x['image_sha256']
        images.write_text('\n'.join(map(str,paths))+'\n')
        cmd=[identity['path'],plan['engine']['path'],str(d/'session'),'--mode','quality','--batch','4','--contexts',str(c),'--launch','graph','--image-list',str(images),'--dump-input-count','8','--nvtx','none','--trace-range','off']
        print('Graph quality parity context',c,'images',len(records),flush=True);s=execute(d,cmd)
        assert s['launch_mode']=='graph'and s['cuda_graph']and s['image_count']==len(records)
        assert 'captured nodes: 0'not in(d/'run.log').read_text()
        checked=[]
        for i,x in enumerate(records):
            f=d/'session'/f'{i:04d}';assert sha(f/'raw.bin')==x['raw_sha256']and sha(f/'raw.json')==x['raw_metadata_sha256'],x['image']
            checked.append(dict(image=x['image'],raw_sha256=sha(f/'raw.bin'),metadata_sha256=sha(f/'raw.json')))
        write(d/'parity.json',dict(status='pass',images=len(records),records=checked));results.append(dict(contexts=c,images=len(records),bitexact=True))
    write(R/'QUALITY_PARITY.json',dict(status='all548_graph_C1_and8_graph_C2_bitexact_to_accepted_enqueue',results=results,engine_sha256=plan['engine']['sha256'],AP_unchanged=True))
    (R/'screen').mkdir()
    for i,launch in enumerate(plan['screen_order'],1):
        verify();d=R/'screen'/f'{i:02d}_{launch}';print('Exploratory same-Engine launch screen',d.name,flush=True)
        cmd=[identity['path'],plan['engine']['path'],str(d/'session'),'--batch','4','--contexts','1','--launch',launch,'--input',str(R/'input4.bin'),'--duration-ms','10000','--min-jobs','400','--warmup-ms','2000','--nvtx','none','--trace-range','off']
        s=execute(d,cmd);assert s['launch_mode']==launch and s['cuda_graph']==(launch=='graph')
    verify();write(R/'NATIVE_COMPLETE.json',dict(status='quality_and_exploratory_launch_screen_complete',formal_resource_measurement=False,no_rebuild=True))
    print('Graph parity and bounded launch screen completed.',flush=True)
if __name__=='__main__':
    try:main()
    except BaseException:
        (R/'FAILED.txt').write_text(traceback.format_exc());raise
