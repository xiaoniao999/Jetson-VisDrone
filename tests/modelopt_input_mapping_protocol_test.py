#!/usr/bin/env python3
"""Protocol guards and regression of the unchanged existing timing/resource helpers."""
from pathlib import Path
from copy import deepcopy
import importlib.util,json,sys,tempfile,unittest
P=Path(__file__).resolve().parents[1];R=P/'outputs/modelopt_input_mapping_20261028_v1';sys.path.insert(0,str(P/'tools'))
import modelopt_input_mapping_local as protocol
import modelopt_input_mapping_counters as counters
class Guards(unittest.TestCase):
 def setUp(self):
  study=Path('/home/zhang/Jetson-VisDrone/outputs/modelopt_input_mapping_20261028_v1');root=study/'local_measurement';identity=json.loads((R/'measurement_identity.json').read_text())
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
  old=P/'outputs/modelopt_concat_20261027_v1';expected=json.loads((old/'host_local_review_repaired_v1/summary.json').read_text());saved=protocol.SCOPE;count=protocol.LIBRARY_COUNT
  try:
   protocol.SCOPE=expected['scope'];protocol.LIBRARY_COUNT=len(expected['plan']['identity']['libraries'])
   with tempfile.TemporaryDirectory() as folder:
    out=Path(folder)/'review';protocol.audit(old/'local_raw_qualified',out);actual=json.loads((out/'summary.json').read_text())
    self.assertEqual(actual['groups'],expected['groups']);self.assertEqual(actual['rounds'],expected['rounds']);self.assertEqual(actual['profiles'],expected['profiles']);self.assertEqual(actual['comparison'],expected['comparison'])
  finally:protocol.SCOPE=saved;protocol.LIBRARY_COUNT=count
 def test_missing_library_rejected(self):
  self.plan['identity']['libraries'].pop('input_pack_piece')
  with self.assertRaises(ValueError):protocol.validate_plan(self.plan)
 def test_library_order_rejected(self):
  self.plan['identity']['libraries']=dict(reversed(list(self.plan['identity']['libraries'].items())))
  with self.assertRaises(ValueError):protocol.validate_plan(self.plan)
class CounterGuards(unittest.TestCase):
 def setUp(self):
  old=json.loads((P/'outputs/modelopt_concat_20261027_v1/exec_repair_v1/ncu_plan.json').read_text())['metrics']
  added=['smsp__inst_executed.sum','smsp__thread_inst_executed_per_inst_executed.ratio','smsp__thread_inst_executed_pred_on.sum','smsp__sass_thread_inst_executed_op_integer_pred_on.sum','smsp__sass_inst_executed_op_global_ld.sum','smsp__sass_inst_executed_op_global_st.sum']
  self.plan=dict(scope=counters.SCOPE,metrics=old+added,original_twenty_metrics=old,diagnostic_cases={'reference':{},'packed':{}},targets=[dict(id='reference_memory_schedule',label='reference',selector={'kernel_contains':'visdrone_input_pack::inputQuantizePack'}),dict(id='packed_memory_schedule',label='packed',selector={'kernel_contains':'visdrone_input_pack_piece::inputQuantizePack'})])
 def test_actual_bounded_scope(self):counters.validate_counter_plan(self.plan)
 def test_missing_metric_rejected(self):
  self.plan['metrics'].pop()
  with self.assertRaises(ValueError):counters.validate_counter_plan(self.plan)
 def test_extra_target_rejected(self):
  self.plan['targets'].append(deepcopy(self.plan['targets'][0]))
  with self.assertRaises(ValueError):counters.validate_counter_plan(self.plan)
 def test_wrong_function_rejected(self):
  self.plan['targets'][1]['selector']['kernel_contains']='other'
  with self.assertRaises(ValueError):counters.validate_counter_plan(self.plan)
if __name__=='__main__':unittest.main()
