"""Real retained-data and failed-subprocess guards; CPU only."""
from pathlib import Path
from types import SimpleNamespace
import ast,hashlib,json,shutil,sys,tempfile,unittest
P=Path(__file__).resolve().parents[1];S=P/'outputs/modelopt_m4_20261030_v1';R=S/'formal_recovery_v1'
sys.path.insert(0,str(R/'measurement_callers'))
import fp16_engine_profile as fp
import modelopt_m4_recovery_support as support
import modelopt_m4_full_study as study

class Recovery(unittest.TestCase):
 def test_missing_subprocess_caller_fails_without_GPU(self):
  with tempfile.TemporaryDirectory()as d:
   with self.assertRaisesRegex(ValueError,'Missing required subprocess caller'):support.probe_observer(Path(d))
 def test_early_observer_exit_stops_before_GPU(self):
  with self.assertRaisesRegex(ValueError,'exited before formal'):support.wait_observer_ready(SimpleNamespace(poll=lambda:2),Path('/tmp/unused-m4-clock'),timeout=.01)
 def test_no_ntp_or_single_sample_is_not_ready(self):
  with tempfile.TemporaryDirectory()as d:
   f=Path(d)/'samples.jsonl';f.write_text('{}\n{}\n')
   with self.assertRaisesRegex(ValueError,'not ready'):support.wait_observer_ready(SimpleNamespace(poll=lambda:None),Path(d),timeout=.01)
 def test_two_samples_and_ntp_are_required(self):
  with tempfile.TemporaryDirectory()as d:
   (Path(d)/'samples.jsonl').write_text('{"ntp_properties":{}}\n{}\n')
   self.assertEqual(support.wait_observer_ready(SimpleNamespace(poll=lambda:None),Path(d),timeout=.01),2)
 def test_actual_retained_profiles_are_bound(self):
  rows=support.check_reused_profiles(R,fp.read(R/'engine_manifest.json'));self.assertEqual(len(rows),2)
 def test_retained_profile_tamper_refused(self):
  with tempfile.TemporaryDirectory()as d:
   x=Path(d);shutil.copytree(R/'reused_profiles',x/'reused_profiles');shutil.copy2(R/'PROFILE_REUSE.json',x/'PROFILE_REUSE.json')
   with (x/'reused_profiles/profile_s2d_l5/run.log').open('a')as f:f.write('tamper')
   with self.assertRaisesRegex(ValueError,'raw differs'):support.check_reused_profiles(x,fp.read(R/'engine_manifest.json'))
 def test_subprocess_dependencies_explicit_in_staging(self):
  source=(R/'measurement_callers/modelopt_tactic_collect.py').read_text();names=set()
  for node in ast.walk(ast.parse(source)):
   if isinstance(node,ast.Call)and isinstance(node.func,ast.Attribute)and node.func.attr=='with_name'and node.args and isinstance(node.args[0],ast.Constant)and str(node.args[0].value).endswith('.py'):names.add(node.args[0].value)
  self.assertEqual(names,{'modelopt_clock_observer.py','export_ncu_report.py'})
  ready=fp.read(R/'READY_FOR_TERMINAL.json');self.assertTrue(all('measurement_callers/'+n in ready['board_files']for n in names))
 def test_observer_readiness_before_first_formal_loop(self):
  source=(R/'measurement_callers/modelopt_tactic_collect.py').read_text();self.assertLess(source.index("wait_observer_ready(observer,root/'clock_observation')"),source.index('        for spec in rounds:'))
 def test_original_strict_auditor_unchanged(self):
  a=R/'measurement_callers/modelopt_tactic_study.py';b=S/'full_model/measurement_callers/modelopt_tactic_study.py';self.assertEqual(a.read_bytes(),b.read_bytes());self.assertEqual(fp.sha256(a),'c36510fa0767856d1d8bb2bacc4ce90bd7cdeee68f1cfb9082a0756fff8751f6')
 def test_original_failed_capture_cannot_pass_strict_audit(self):
  with tempfile.TemporaryDirectory()as d:
   # Recovery adapter additionally requires explicit Profile provenance,so call the unchanged original paired strict auditor.
   from modelopt_tactic_study import audit
   with self.assertRaisesRegex(ValueError,'Clock observer incomplete'):audit(S/'formal_pull',Path(d)/'review',plan_validator=study.validate_plan)
   self.assertFalse((Path(d)/'review/TACTIC_RAW_DATA_AUDITED.txt').exists())
 def test_formal_round_commands_and_RAW_binary_unchanged(self):
  old=(S/'full_model/measurement_callers/modelopt_tactic_collect.py').read_text();new=(R/'measurement_callers/modelopt_tactic_collect.py').read_text()
  a=old[old.index('    for i,spec in enumerate('):old.index('    profiles=[]')];b=new[new.index('    for i,spec in enumerate('):new.index('    profiles=[]')];self.assertEqual(a,b)
  self.assertEqual(fp.read(R/'runner_identity.json')['sha256'],'7bf4bc8e2450ffa932b8830d659c005f147ab6cd9f833efaec53f61c04e56f9f')
 def test_incomplete_results_never_adopt(self):
  x=fp.read(S/'full_incomplete_analysis/result.json');self.assertFalse(x['adopt_candidate']);self.assertFalse(x['formal_protocol_accepted']);self.assertTrue(all(not v['adoption_criteria_pass']for v in x['single_factor_comparisons']));self.assertFalse((S/'formal_pull/review/TACTIC_RAW_DATA_AUDITED.txt').exists())
if __name__=='__main__':unittest.main()
