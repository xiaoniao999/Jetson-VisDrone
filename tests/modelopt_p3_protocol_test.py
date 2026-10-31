#!/usr/bin/env python3
"""P3 multi-input/multi-output scope and retained real-data audit regression."""
from pathlib import Path
import hashlib,json,sys,tempfile,unittest
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
import modelopt_p3_local as local
import modelopt_p3_counters as counters
import modelopt_input_pack_local as sampling
import fp16_engine_profile as fp

class ProtocolTests(unittest.TestCase):
 def test_existing_sampler_reused(self):self.assertIs(local.sampling.monitored_local,sampling.monitored_local)
 def test_two_fixed_inputs(self):
  c=local.command(Path('/study'),{'engines':{'reference':{'path':'/model.engine'}}},'reference',Path('/result'))
  self.assertIn('--loadInputs=a:/study/real_neighborhood/a.bin,b:/study/real_neighborhood/b.bin',c);self.assertIn('--iterations=400',c);self.assertIn('--warmUp=2000',c);self.assertIn('--duration=10',c)
 def test_profile_is_separate(self):
  c=local.command(Path('/study'),{'engines':{'packed':{'path':'/model.engine'}}},'packed',Path('/result'),True)
  self.assertIn('--separateProfileRun',c);self.assertIn('--duration=0',c)
 def test_balanced_order_and_unchanged_screen(self):
  self.assertEqual(local.ORDER,['reference','packed','packed','reference']*2);self.assertEqual(local.MIN_REDUCTION_PERCENT,5.0)
 def test_counter_controls(self):
  c=counters.command(Path('/ncu'),Path('/check_p3'),Path('/launch.sh'),Path('/case'),['m'],False,'a(b)')
  for a,b in [('--app-replay-mode','strict'),('--app-replay-match','grid'),('--clock-control','none'),('--cache-control','none'),('--pipeline-boost-state','dynamic'),('--launch-count','1'),('--nvtx-include','P3Diagnostic/')]:self.assertEqual(c[c.index(a)+1],b)
  self.assertEqual(c[c.index('--kernel-name')+1],r'regex:^a\(b\)$')
 def test_mapping_is_bounded(self):
  c=counters.command(Path('/ncu'),Path('/check_p3'),Path('/launch.sh'),Path('/case'),['m'],True);self.assertEqual(c[c.index('--launch-count')+1],'64')
 def test_selected_mapping_unique_range(self):
  r={'kernel_name':'copy','nvtx_layer':'P3EntryLayoutPlugin','nvtx_domains':[{'ranges':['P3Diagnostic']}]}
  self.assertIs(counters.selected_mapping([r],{'layer_contains':'P3EntryLayoutPlugin'}),r)
  with self.assertRaises(ValueError):counters.selected_mapping([r,r],{'layer_contains':'P3EntryLayoutPlugin'})
 def test_cleanup_only_own_case(self):
  self.assertTrue(counters.own_runner(['/check_p3','/engine','/input','/case/passes/a/out','--diagnostic'],Path('/check_p3'),Path('/case')))
  self.assertFalse(counters.own_runner(['/check_p3','/engine','/input','/other/passes/a/out','--diagnostic'],Path('/check_p3'),Path('/case')))
 def replay(self,folder):
  d=folder/'passes/pass.123';d.mkdir(parents=True);(d/'stdout.json').write_text(json.dumps(dict(diagnostic=True,formal_batches=1,warm_batches=50,warm_RAW_seconds=2.01)))
  expected={}
  for n in ['cls','reg','neck']:
   value=n.encode();(d/('out.'+n+'.bin')).write_bytes(value);expected[n]=hashlib.sha256(value).hexdigest()
  return d,expected
 def test_all_three_replay_outputs(self):
  with tempfile.TemporaryDirectory() as t:
   d,e=self.replay(Path(t));self.assertEqual(counters.replay_audit(Path(t),e),['passes/pass.123'])
 def test_third_replay_output_cannot_be_ignored(self):
  with tempfile.TemporaryDirectory() as t:
   d,e=self.replay(Path(t));(d/'out.neck.bin').write_bytes(b'bad')
   with self.assertRaises(ValueError):counters.replay_audit(Path(t),e)
 def test_old_actual_data_pooling_and_resources_unchanged(self):
  r=ROOT/'outputs/modelopt_input_mapping_20261028_v1';s=json.loads((r/'host_local_review/summary.json').read_text());raw=r/'pulled/local_measurement'
  for label in ['reference','packed']:
   values=[]
   for row in s['rounds']:
    if row['label']!=label:continue
    d=raw/row['id'];trace=json.loads((d/'times.json').read_text());values += [x['computeMs'] for x in trace]
    actual,proc,_,_=fp.resource_stats(d,row['window']);self.assertEqual(actual,row['telemetry']);self.assertEqual(proc,row['process'])
   self.assertEqual(sampling.ms(values),s['groups'][label]['compute'])
 def test_scalar_fix_uses_qualified_dtype_logic(self):
  s=(ROOT/'outputs/modelopt_p3_20261028_v1/checker_scalarfix/check_p3.cpp').read_text()
  self.assertIn('int vec = axis == -1 ? 1 : engine.getTensorComponentsPerElement(name);',s)
  self.assertIn('dtype == DataType::kHALF ? 2',s);self.assertIn('fmt == TensorFormat::kHWC16 && axis == 1 && vec == 16',s)

if __name__=='__main__':unittest.main()
