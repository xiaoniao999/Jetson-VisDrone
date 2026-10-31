"""Independent all-RAW readback for graph reuse and fresh candidate; no metric changes."""
from pathlib import Path
from copy import deepcopy
import json,hashlib,re,shutil,sys
import numpy as np
import cv2
P=Path(__file__).resolve().parents[2];R=P/'outputs/modelopt_m19_20261031_v1';D=R/'full_model';N=R/'full_pull';G=P/'outputs/modelopt_graph613_20261031_v1/native_pull'
sys.path.insert(0,str(P/'tools'))
from evaluate_visdrone import preprocess
read=lambda f:json.loads(f.read_text())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
def write(f,v):
    with f.open('x')as out:json.dump(v,out,indent=2)
def check_run(d,records,engine,runner,c):
    cmd=read(d/'command.json');assert cmd[0]==runner and cmd[1]==engine
    assert cmd[cmd.index('--contexts')+1]==str(c) and cmd[cmd.index('--launch')+1]=='graph'
    assert read(d/'execution.json')['returncode']==0
    s=read(d/'session/summary.json');assert s['image_count']==len(records) and s['contexts']==c and s['cuda_graph'] and s['launch_mode']=='graph' and s['batch']==4
    captures=re.findall(r'Prepared launch mode (graph|enqueue), captured nodes: (\d+)',(d/'run.log').read_text());assert len(captures)==c and all(m=='graph' and int(n)>0 for m,n in captures)
    for i,x in enumerate(records):
        f=d/'session'/f'{i:04d}';assert sha(f/'raw.bin')==x['raw_sha256'] and sha(f/'raw.json')==x['raw_metadata_sha256'],(d,i)
    return dict(images=len(records),contexts=c,bitexact=True,captured_nodes=[int(n)for m,n in captures],files_sha256={str(f.relative_to(d)):sha(f)for f in d.rglob('*')if f.is_file()})
def main():
    gate=read(D/'quality_gate.json');engines=read(D/'engine_manifest.json');identity=read(D/'runner_identity.json')
    assert all(x['enqueue']['quality_pass'] for x in gate['models'].values())
    assert set(next(iter(gate['models'].values())))=={'enqueue'},'Already bound'
    for n,h in read(G/'READY.json').items():assert sha(G/n)==h
    assert read(G/'runner_identity.json')==identity
    assert sha(G/'reference_full_run.json')==sha(P/'outputs/modelopt_m613_20261031_v1/full_pull/quality/m613_fused_l5/full_context1/run.json')
    assert sha(G/'reference_quality_gate.json')==sha(P/'outputs/modelopt_m613_20261031_v1/full_model/quality_gate.json')
    parent=read(G/'reference_full_run.json');assert parent['engine_sha256']==engines['m613_fused_l5']['sha256'] and len(parent['records'])==548
    assert read(G/'PLAN.json')['engine']['sha256']==parent['engine_sha256']
    oldlibs=read(G/'runtime_extensions.json')['extensions'];newlibs=read(D/'runtime_extensions.json')['extensions']
    assert all(newlibs[k]==v for k,v in oldlibs.items()) and len(newlibs)==len(oldlibs)+1
    reused=check_run(G/'quality/graph_c1',parent['records'],engines['m613_fused_l5']['path'],identity['path'],1)
    rows=[]
    assert read(N/'graph_quality/COMPLETE.json')['status']=='same_engine_full_graph_parity_pass'
    for label,c,scope in [('m613_fused_l5',1,'smoke'),('m613_fused_l5',2,'smoke'),('m19_fused_l5',1,'full'),('m19_fused_l5',2,'smoke')]:
        enq=N/'quality'/label/f'{scope}_context{c}';record=read(enq/'run.json');assert record['engine_sha256']==engines[label]['sha256'] and record['runner_sha256']==identity['sha256']
        d=N/'graph_quality'/f'{label}_{scope}_c{c}'
        result=check_run(d,record['records'],engines[label]['path'],identity['path'],c)
        for i in range(8):
            # Full-val and selected smoke lists differ; bind each dumped input to its own image.
            row=record['records'][i];image=P.parent/'visdrone-assets/data/DET/VisDrone2019-DET-val/images'/row['image']
            assert sha(image)==row['image_sha256']
            expected,_=preprocess(cv2.imread(str(image)))
            actual=np.fromfile(d/'session'/f'{i:04d}'/'input.bin',dtype='<f4').reshape(1,3,640,640)
            assert np.array_equal(actual,expected),(label,scope,c,row['image'])
        rows.append(dict(label=label,scope=scope,**result))
    proof=dict(status='independently_read_back_full548_graph_per_engine',control_same_engine_full548_reused=reused,fresh_under_eleven_libraries=rows,engine_sha256={k:v['sha256']for k,v in engines.items()},runner_sha256=identity['sha256'],runtime_extension_assets=gate['runtime_extension_assets'],formal_performance_accepted=False)
    write(D/'GRAPH_QUALITY_REVIEW.json',proof)
    shutil.copy2(D/'quality_gate.json',D/'quality_gate_enqueue_only.json')
    for label,modes in gate['models'].items():
        q=deepcopy(modes['enqueue']);q.update(full548_bitexact_to_enqueue=True,graph_capture_verified=True,launch_mode='graph')
        q['evidence_files'].update({'GRAPH_QUALITY_REVIEW.json':sha(D/'GRAPH_QUALITY_REVIEW.json')})
        modes['graph']=q
    (D/'quality_gate.json').write_text(json.dumps(gate,indent=2))
    print('Both engines full548 Graph parity qualified; fresh11-library smoke and capture counts pass.')
if __name__=='__main__':main()
