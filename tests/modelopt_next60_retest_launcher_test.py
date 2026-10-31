"""Owned terminal stubs check authentication order and failure preservation."""
from pathlib import Path
import json,hashlib,sys,shutil,tempfile,unittest
P=Path(__file__).resolve().parents[1];sys.path.insert(0,str(P/'tests'))
import modelopt_m2_full_launcher_test as prior
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
class Launcher(prior.Launcher):
 def fixture(self,tmp,mutate=False,quality=True):
  d,env,trace,_=super().fixture(tmp,quality=quality);f=d/'full_model';p=d.parents[1]
  shutil.copy2(P/'outputs/modelopt_next60_retest_20261031_v1/run_final.sh',d/'run_full.sh')
  base=json.loads((f/'quality_gate.json').read_text());assets=dict(base['runtime_extension_assets'])
  for k in ['m6','m13','m19','m8','m2compact']:assets['/home/zhang/Jetson-VisDrone/outputs/fixture/lib'+k+'.so']='cd'*32
  assert len(assets)==13;engines={n:dict(sha256=str(i)*64)for i,n in enumerate(['m19_fused_l5','m8_m2unary_l5'],1)}
  gate=dict(scope='native_next60_full_val_and_context_smoke',image_count=548,runtime_extension_assets=assets,LD_PRELOAD=':'.join(assets),models={n:{'enqueue':dict(quality_pass=quality,input_checks_pass=True,engine_sha256=v['sha256'],context_checks={str(c):dict(pass_check=True)for c in [1,2]})}for n,v in engines.items()})
  for modes in gate['models'].values():modes['graph']=dict(modes['enqueue'],full548_bitexact_to_enqueue=True)
  for name,value in [('quality_gate.json',gate),('engine_manifest.json',engines),('runtime_extensions.json',dict(LD_PRELOAD=gate['LD_PRELOAD']))]:(f/name).write_text(json.dumps(value))
  auditor=f/'measurement_callers/modelopt_next60_full_study.py';shutil.copy2(f/'measurement_callers/modelopt_m2_full_study.py',auditor)
  files=[f/name for name in ['quality_gate.json','engine_manifest.json','runtime_extensions.json']]+[auditor];(f/'READY_FOR_TERMINAL.json').write_text(json.dumps(dict(host_files={str(x.relative_to(p)):sha(x)for x in files})))
  if mutate:(f/'quality_gate.json').write_text('{}')
  return d,env,trace,gate['LD_PRELOAD']
 def test_host_preflight_has_no_network(self):
  with tempfile.TemporaryDirectory()as tmp:
   d,e,t,_=self.fixture(tmp);code,text=self.execute(d,e,['--preflight-only']);self.assertEqual(code,0,text);self.assertFalse(t.exists())
 def test_Graph_parity_failure_stops_with_matching_hash(self):
  with tempfile.TemporaryDirectory()as tmp:
   d,e,t,_=self.fixture(tmp);f=d/'full_model';gate=json.loads((f/'quality_gate.json').read_text());gate['models']['m8_m2unary_l5']['graph']['full548_bitexact_to_enqueue']=False;(f/'quality_gate.json').write_text(json.dumps(gate));ready=json.loads((f/'READY_FOR_TERMINAL.json').read_text());ready['host_files'][str((f/'quality_gate.json').relative_to(d.parents[1]))]=sha(f/'quality_gate.json');(f/'READY_FOR_TERMINAL.json').write_text(json.dumps(ready));code,text=self.execute(d,e);self.assertNotEqual(code,0);self.assertFalse(t.exists())
if __name__=='__main__':unittest.main()
