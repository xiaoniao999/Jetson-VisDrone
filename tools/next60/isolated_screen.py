"""One predeclared eight-round repeat after the first screen overlapped retrieval.

Keep every original round. No rebuilding, output change, or slow-round exclusion.
Do not transfer board artifacts or launch another board workload until this exits.
"""
from pathlib import Path
import hashlib,json,sys,time

ROOT=Path('/home/zhang/Jetson-VisDrone/outputs/modelopt_next60_20261031_v1')
D=ROOT/'full_model'
sys.path.insert(0,str(D))
from native_full import verify
from native_graph_full import run
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()

def write(p,v):
    with p.open('x')as f:json.dump(v,f,indent=2)

def no_transfer():
    for f in Path('/proc').glob('[0-9]*/cmdline'):
        try:a=[x.decode()for x in f.read_bytes().split(b'\0')if x]
        except (OSError,UnicodeDecodeError):continue
        assert not a or Path(a[0]).name not in ['rsync','scp','sftp-server'],a[:1]

def main():
    _,identity,_=verify();no_transfer()
    engines=read(D/'engine_manifest.json')
    assert engines['m19_fused_l5']['sha256']=='6b4a342266d7c2b794640cdf6cf26f9908c94113d60bc05821aa6adca452954d'
    assert engines['m8_m2unary_l5']['sha256']=='7b2058c21fa6a10af9615c96c1bad58bfba403149a572deed9965a7c91d64ab3'
    for e in engines.values():assert sha(Path(e['path']))==e['sha256']
    old=read(D/'launch_screen/PLAN.json');assert (D/'launch_screen/COMPLETE.json').is_file()
    if '--preflight-only'in sys.argv:
        print('Isolated repeat assets pass; no inference.');return
    dest=D/'launch_screen_isolated';dest.mkdir(exist_ok=False)
    write(dest/'PLAN.json',dict(old,reason='First screen overlapped host-triggered board rsync; repeat all eight once without transfer. Original results retained; no causal attribution from unmonitored first screen.',first_plan_sha256=sha(D/'launch_screen/PLAN.json'),driver_sha256=sha(Path(__file__)),engine_sha256={k:v['sha256']for k,v in engines.items()},repeat_count=1))
    for i,(label,launch)in enumerate(old['order'],1):
        verify();no_transfer();case=dest/f'{i:02d}_{label}_{launch}'
        original=read(D/'launch_screen'/case.name/'command.json')
        cmd=list(original);assert cmd[:2]==[identity['path'],engines[label]['path']]
        cmd[2]=str(case/'session')
        print('Isolated fixed-order screen',case.name,flush=True)
        s=run(case,cmd);assert s['launch_mode']=='graph'and s['cuda_graph']
        no_transfer()
    verify();no_transfer()
    write(dest/'COMPLETE.json',dict(status='bounded_graph_pair_screen_complete',no_formal_FPS_acceptance=True,no_deployment=True,original_results_retained=True))

if __name__=='__main__':main()
