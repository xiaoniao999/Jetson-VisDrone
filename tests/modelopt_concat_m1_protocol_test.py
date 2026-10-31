#!/usr/bin/env python3
"""Protocol guards and regression of the unchanged existing timing/resource helpers."""
from pathlib import Path
from copy import deepcopy
import importlib.util,json,sys,tempfile,unittest
P=Path(__file__).resolve().parents[1];R=P/'outputs/modelopt_concat_m1_20261028_v1';sys.path.insert(0,str(R/'callers'))
import modelopt_concat_m1_local as protocol
class Guards(unittest.TestCase):
 def setUp(self):
  study=Path('/home/zhang/Jetson-VisDrone/outputs/modelopt_concat_m1_20261028_v1');root=study/'local_measurement';identity=json.loads((R/'measurement_identity.json').read_text())
  self.plan=dict(scope=protocol.SCOPE,study_on_board=str(study),identity=identity,order=protocol.ORDER,environment={'LD_PRELOAD':identity['LD_PRELOAD']},minimum_local_reduction_percent=5.,rounds=[dict(id=f'{i:02d}_{n}',label=n,command=protocol.command(study,identity,n,root/f'{i:02d}_{n}')) for i,n in enumerate(protocol.ORDER,1)],profiles=[dict(id='profile_'+n,label=n,command=protocol.command(study,identity,n,root/('profile_'+n),True)) for n in protocol.LABELS])
 def test_qualified_plan(self):protocol.validate_plan(self.plan)
 def test_reject_wrong_scope(self):
  self.plan['scope']='old_m0'
  with self.assertRaises(ValueError):protocol.validate_plan(self.plan)
 def test_reject_missing_pair(self):
  self.plan['rounds'].pop()
  with self.assertRaises(ValueError):protocol.validate_plan(self.plan)
 def test_reject_wrong_warmup(self):
  c=self.plan['rounds'][0]['command'];c[c.index('--warmUp=2000')]='--warmUp=0'
  with self.assertRaises(ValueError):protocol.validate_plan(self.plan)
 def test_reject_wrong_input(self):
  c=self.plan['rounds'][0]['command'];i=next(i for i,v in enumerate(c) if v.startswith('--loadInputs='));c[i]='--loadInputs=images:/tmp/random.bin'
  with self.assertRaises(ValueError):protocol.validate_plan(self.plan)
 def test_reject_extra_profile(self):
  self.plan['profiles'].append(deepcopy(self.plan['profiles'][0]))
  with self.assertRaises(ValueError):protocol.validate_plan(self.plan)
 def test_reject_relaxed_gate(self):
  self.plan['minimum_local_reduction_percent']=0.
  with self.assertRaises(ValueError):protocol.validate_plan(self.plan)
 def test_reject_environment_difference(self):
  self.plan['environment']['LD_PRELOAD']='other.so'
  with self.assertRaises(ValueError):protocol.validate_plan(self.plan)
 def test_prior_real_data_timing_resources_unchanged(self):
  # Test the common parser/resource code on closed old data, without changing any old file/status.
  old=P/'outputs/modelopt_concat_20261027_v1';expected=json.loads((old/'host_local_review_repaired_v1/summary.json').read_text());saved=protocol.SCOPE
  try:
   protocol.SCOPE=expected['scope']
   with tempfile.TemporaryDirectory() as folder:
    out=Path(folder)/'review';protocol.audit(old/'local_raw_qualified',out);actual=json.loads((out/'summary.json').read_text())
    self.assertEqual(actual['groups'],expected['groups']);self.assertEqual(actual['rounds'],expected['rounds']);self.assertEqual(actual['profiles'],expected['profiles']);self.assertEqual(actual['comparison'],expected['comparison'])
  finally:protocol.SCOPE=saved
if __name__=='__main__':unittest.main()
