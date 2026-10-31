"""Read back both fresh548 Graph exports against same-engine enqueue outputs."""
from pathlib import Path
from copy import deepcopy
import hashlib,json,sys,shutil,re
import numpy as np
import cv2
P=Path(__file__).resolve().parents[2];R=P/'outputs/modelopt_next60_20261031_v1';D=R/'full_model';N=R/'full_pull'
sys.path.insert(0,str(P/'tools'));from evaluate_visdrone import preprocess
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 gate=read(D/'quality_gate.json');engines=read(D/'engine_manifest.json');identity=read(D/'runner_identity.json');assert all(v['enqueue']['quality_pass']for v in gate['models'].values());assert len(gate['runtime_extension_assets'])==13
 assert read(N/'graph_quality/COMPLETE.json')['control_full548_fresh'];rows=[]
 for label in ['m19_fused_l5','m8_m2unary_l5']:
  for scope,c in [('full',1),('smoke',2)]:
   record=read(N/f'quality/{label}/{scope}_context{c}/run.json');d=N/f'graph_quality/{label}_{scope}_c{c}';cmd=read(d/'command.json');assert cmd[0]==identity['path']and cmd[1]==engines[label]['path']and cmd[cmd.index('--contexts')+1]==str(c)and cmd[cmd.index('--launch')+1]=='graph'
   assert read(d/'execution.json')['returncode']==0;s=read(d/'session/summary.json');assert s['image_count']==len(record['records'])and s['contexts']==c and s['batch']==4 and s['cuda_graph']and s['launch_mode']=='graph'
   captures=re.findall(r'Prepared launch mode (graph|enqueue), captured nodes: (\d+)',(d/'run.log').read_text());assert len(captures)==c and all(m=='graph'and int(n)>0 for m,n in captures)
   assert record['engine_sha256']==engines[label]['sha256']and record['runner_sha256']==identity['sha256']
   for i,row in enumerate(record['records']):
    f=d/'session'/f'{i:04d}';assert sha(f/'raw.bin')==row['raw_sha256']and sha(f/'raw.json')==row['raw_metadata_sha256'],(label,c,i)
    if i<8:
     image=P.parent/'visdrone-assets/data/DET/VisDrone2019-DET-val/images'/row['image'];assert sha(image)==row['image_sha256'];expected,_=preprocess(cv2.imread(str(image)));actual=np.fromfile(f/'input.bin',dtype='<f4').reshape(1,3,640,640);assert np.array_equal(actual,expected)
   rows.append(dict(label=label,scope=scope,contexts=c,images=len(record['records']),bitexact=True,captured_nodes=[int(n)for _,n in captures],files_sha256={str(f.relative_to(d)):sha(f)for f in d.rglob('*')if f.is_file()}))
 proof=dict(status='both_fresh548_Graph_exports_bitexact_to_enqueue',rows=rows,engine_sha256={k:v['sha256']for k,v in engines.items()},runtime_extension_assets=gate['runtime_extension_assets'],formal_performance_accepted=False)
 with(D/'GRAPH_QUALITY_REVIEW.json').open('x')as f:json.dump(proof,f,indent=2)
 shutil.copy2(D/'quality_gate.json',D/'quality_gate_enqueue_only.json')
 for label,modes in gate['models'].items():
  assert set(modes)=={'enqueue'};q=deepcopy(modes['enqueue']);q.update(full548_bitexact_to_enqueue=True,graph_capture_verified=True,launch_mode='graph');q['evidence_files']['GRAPH_QUALITY_REVIEW.json']=sha(D/'GRAPH_QUALITY_REVIEW.json');modes['graph']=q
 (D/'quality_gate.json').write_text(json.dumps(gate,indent=2));print('Both fresh548 Graph outputs, C2 smoke, inputs and captures pass.')
if __name__=='__main__':main()
