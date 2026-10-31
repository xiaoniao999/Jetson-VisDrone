"""Qualify same-Engine Graph outputs, then a bounded 2x2 exploratory screen."""
from pathlib import Path
import json,hashlib,subprocess,time
from native_full import verify
R=Path(__file__).resolve().parent
read=lambda f:json.loads(f.read_text())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
def write(f,v):
    with f.open('x')as s:json.dump(v,s,indent=2)
def run(d,cmd):
    d.mkdir(exist_ok=False);write(d/'command.json',cmd);start=time.time_ns()
    with(d/'run.log').open('x')as f:q=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,timeout=600)
    write(d/'execution.json',dict(returncode=q.returncode,start_ns=start,end_ns=time.time_ns()));assert q.returncode==0,d
    return read(d/'session/summary.json')
def main():
    plan,identity,_=verify();assert(R/'QUALITY_EXPORTED.txt').is_file()
    engines=read(R/'engine_manifest.json');root=R/'graph_quality';root.mkdir(exist_ok=False);rows=[]
    for label,c,scope in [('m613_fused_l5',1,'smoke'),('m613_fused_l5',2,'smoke'),('m19_fused_l5',1,'full'),('m19_fused_l5',2,'smoke')]:
        reference=R/'quality'/label/f'{scope}_context{c}';old=read(reference/'run.json');assert old['engine_sha256']==engines[label]['sha256']
        dest=root/f'{label}_{scope}_c{c}';images=reference/'images.txt'
        print('Full Graph parity',label,c,len(old['records']),flush=True)
        cmd=[identity['path'],engines[label]['path'],str(dest/'session'),'--mode','quality','--batch','4','--contexts',str(c),'--launch','graph','--image-list',str(images),'--dump-input-count','8','--nvtx','none','--trace-range','off']
        s=run(dest,cmd);assert s['cuda_graph']and s['launch_mode']=='graph'and s['image_count']==len(old['records'])
        records=[]
        for i,row in enumerate(old['records']):
            d=dest/'session'/f'{i:04d}';assert sha(d/'raw.bin')==row['raw_sha256']and sha(d/'raw.json')==row['raw_metadata_sha256'],(label,i)
            records.append(dict(image=row['image'],raw_sha256=sha(d/'raw.bin'),raw_metadata_sha256=sha(d/'raw.json')))
        value=dict(label=label,contexts=c,images=len(records),bitexact_to_same_engine_enqueue=True,engine_sha256=engines[label]['sha256'],records=records)
        write(dest/'PARITY.json',value);rows.append(value)
    write(root/'COMPLETE.json',dict(status='same_engine_full_graph_parity_pass',rows=rows,control_full548_requires_graph613_reused_identity=True))
    # All four cases use identical resident B4 input, binary and11 preloaded libraries.
    d=R/'launch_screen';d.mkdir(exist_ok=False)
    cases=[('m613_fused_l5','enqueue'),('m613_fused_l5','graph'),('m19_fused_l5','enqueue'),('m19_fused_l5','graph')]
    order=cases+list(reversed(cases));write(d/'PLAN.json',dict(order=order,contexts=1,formal_resource_acceptance=False))
    for i,(label,launch)in enumerate(order,1):
        verify();dest=d/f'{i:02d}_{label}_{launch}';print('Full exploratory launch screen',dest.name,flush=True)
        cmd=[identity['path'],engines[label]['path'],str(dest/'session'),'--batch','4','--contexts','1','--launch',launch,'--input',str(R/'input4.bin'),'--duration-ms','10000','--min-jobs','400','--warmup-ms','2000','--nvtx','none','--trace-range','off']
        s=run(dest,cmd);assert s['launch_mode']==launch and s['cuda_graph']==(launch=='graph')
    write(d/'COMPLETE.json',dict(status='bounded_2x2_screen_complete',no_formal_FPS_acceptance=True,no_deployment=True))
if __name__=='__main__':main()
