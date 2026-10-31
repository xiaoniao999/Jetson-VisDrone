#!/usr/bin/env python3
"""Target identity, numerical isolation and bounded hardware protocol guards."""
from pathlib import Path
import hashlib,json,re,sys,tempfile,unittest
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
import modelopt_conv2_local as local
import modelopt_conv2_counters as counters
import modelopt_input_pack_local as sampling
import fp16_engine_profile as fp
R=ROOT/'outputs/modelopt_conv2_20261028_v1'
read=lambda f:json.loads(f.read_text())

class ProtocolTests(unittest.TestCase):
 def row(self,layer=None,kernel='target',formal=True):return dict(kernel_name=kernel,nvtx_layer=layer or 'model.2.cv2.conv.weight + /model.2/cv2/conv/Conv',nvtx_domains=[dict(ranges=['ConcatDiagnostic'] if formal else [])])
 def selector(self):return dict(expected_kernel='target',nvtx_filter=counters.NVTX_TARGET)
 def test_existing_sampler_reused(self):self.assertIs(local.sampling.monitored_local,sampling.monitored_local)
 def test_fixed_real_input_and_minimum_work(self):
  c=local.command(Path('/study'),dict(engines={'reference':dict(path='/model.engine')}),'reference',Path('/result'))
  for x in ['--loadInputs=images:/study/real_neighborhood/images.bin','--warmUp=2000','--duration=10','--iterations=400','--infStreams=1']:self.assertIn(x,c)
 def test_separate_instrumented_profile(self):
  c=local.command(Path('/study'),dict(engines={'packed':dict(path='/model.engine')}),'packed',Path('/result'),True);self.assertIn('--separateProfileRun',c);self.assertIn('--duration=0',c)
 def test_original_pair_order_and_screen(self):self.assertEqual(local.ORDER,['reference','packed','packed','reference']*2);self.assertEqual(local.MIN_REDUCTION_PERCENT,5)
 def test_exact_target_not_unique_function(self):
  target=self.row();other=self.row('model.2.m.0.cv1.conv.weight');self.assertIs(counters.selected_mapping([other,target],self.selector()),target)
 def test_same_function_wrong_layer_rejected(self):
  with self.assertRaises(ValueError):counters.selected_mapping([self.row('other')],self.selector())
 def test_two_target_actions_rejected(self):
  with self.assertRaises(ValueError):counters.selected_mapping([self.row(),self.row()],self.selector())
 def test_warmup_rejected(self):
  with self.assertRaises(ValueError):counters.selected_mapping([self.row(formal=False)],self.selector())
 def test_wrong_target_function_rejected(self):
  with self.assertRaises(ValueError):counters.selected_mapping([self.row(kernel='other')],self.selector())
 def test_wrong_report_layer_rejected(self):
  with self.assertRaises(ValueError):counters.verify_target(self.row('model.2.m.0.cv1.conv.weight'),self.selector(),self.row())
 def test_missing_layer_scope_rejected(self):
  with self.assertRaises(ValueError):counters.selected_mapping([self.row()],dict(expected_kernel='target',nvtx_filter='ConcatDiagnostic/'))
 def test_target_command_has_formal_API_boundary_and_SASS(self):
  c=counters.command(Path('/ncu'),Path('/checker'),Path('/launcher'),Path('/case'),['m'],False,'a(b)',counters.NVTX_TARGET)
  for a,b in [('--profile-from-start','off'),('--import-sass','on'),('--launch-count','1'),('--nvtx-include',counters.NVTX_TARGET),('--replay-mode','application'),('--app-replay-mode','strict'),('--app-replay-match','grid'),('--cache-control','none'),('--clock-control','none'),('--pipeline-boost-state','dynamic')]:self.assertEqual(c[c.index(a)+1],b)
  self.assertEqual(c[c.index('--kernel-name')+1],r'regex:^a\(b\)$')
 def test_mapping_is_bounded_and_separate(self):
  c=counters.command(Path('/ncu'),Path('/checker'),Path('/launcher'),Path('/case'),['m'],True)
  for a,b in [('--launch-count','64'),('--import-sass','off'),('--nvtx-include','ConcatDiagnostic/'),('--profile-from-start','off')]:self.assertEqual(c[c.index(a)+1],b)
 def test_cleanup_scoped_to_owned_output(self):
  self.assertTrue(counters.own_runner(['/checker','/engine','/input','/case/passes/a/out.bin','--diagnostic'],Path('/checker'),Path('/case')))
  self.assertFalse(counters.own_runner(['/checker','/engine','/input','/else/passes/a/out.bin','--diagnostic'],Path('/checker'),Path('/case')))
 def test_source_boundary_only_delta(self):
  a=(ROOT/'outputs/modelopt_concat_20261027_v1/probe_pull/checker_src/check_concat.cpp').read_text();b=(R/'diagnostic_src/check_cv2.cpp').read_text();b=b.replace('#include <cuda_profiler_api.h>\n','').replace('        cu(cudaProfilerStart());\n','').replace('    if (diagnostic) { nvtxRangePop(); cu(cudaProfilerStop()); }','    if (diagnostic) nvtxRangePop();');self.assertEqual(a,b)
 def test_warmup_before_profiler_boundary(self):
  s=(R/'diagnostic_src/check_cv2.cpp').read_text();self.assertLess(s.index('while (warmBatches < 50'),s.index('cudaProfilerStart()'));self.assertLess(s.index('cudaProfilerStart()'),s.index('nvtxRangePushA'));self.assertLess(s.index('nvtxRangePop()'),s.index('cudaProfilerStop()'))
 def test_all_actual_runtime_layers_single_change(self):
  raw=R/'native_qualified_pull/correctness_v2';a=read(raw/'real_reference.bin.layers.json')['Layers'];b=read(raw/'real_candidate.bin.layers.json')['Layers'];diff=[(x,y) for x,y in zip(a,b) if x!=y];self.assertEqual(len(a),41);self.assertEqual(len(diff),1);self.assertEqual({k for k in diff[0][0] if diff[0][0][k]!=diff[0][1][k]},{'TacticName','TacticValue'})
 def test_exactly_one_real_cache_key_changed(self):
  r=R/'native_qualified_pull';a={x['key']:x for x in read(r/'baseline_locked_v2/cache_after.json')['entries']};b={x['key']:x for x in read(r/'candidate_tactic_v2/cache_after.json')['entries']};self.assertEqual(a.keys(),b.keys());self.assertEqual([k for k in a if a[k]!=b[k]],[read(R/'candidate_plan.json')['key']])
 def test_four_actual_byteexact_groups(self):
  for name,row in read(R/'native_review.json')['results'].items():
   a=R/'native_qualified_pull/correctness_v2'/(name+'_reference.bin');b=a.with_name(name+'_candidate.bin');self.assertEqual(a.read_bytes(),b.read_bytes());self.assertEqual(a.stat().st_size,row['bytes'])
 def test_two_actual_bounded_diagnostic_entries(self):
  q=read(R/'bounded_qualified_pull/diagnostic_bounded/summary.json');self.assertFalse(q['performance_claim']);self.assertEqual(q['profile_from_start_required'],'off')
  for label,row in q['cases'].items():
   self.assertEqual(row['meta']['formal_batches'],1);self.assertGreaterEqual(row['meta']['warm_batches'],50);self.assertGreaterEqual(row['meta']['warm_RAW_seconds'],2);self.assertEqual(row['output_sha256']['out'],hashlib.sha256((R/'bounded_qualified_pull/diagnostic_bounded'/label/'out.bin').read_bytes()).hexdigest())
 def test_historical_metric_visibility_is_only_inventory(self):
  q=ROOT/'outputs/modelopt_p3_20261028_v1';metrics=read(q/'ncu_plan.json')['metrics']+counters.EXTRA_METRICS;text=(q/'counter_measurement_qualified/metric_query.log').read_text();available=set(re.findall(r'^([A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)+)\s',text,re.M));self.assertEqual(len(set(metrics)),38);self.assertTrue(set(metrics)<=available)
 def test_old_actual_report_without_sass_rejected(self):
  text=(R/'diagnostic_pull/ncu_interface/negative_source.stdout').read_text()
  with self.assertRaises(ValueError):counters.parse_sass(text,'kernel')
 def test_kernel_name_alone_not_sass(self):
  with self.assertRaises(ValueError):counters.parse_sass('kernel IMMA.16832','kernel')
 def test_positive_SASS_parser_fixture_and_static_scope(self):
  text='kernel\n'+'\n'.join(f'0x{i*16:x} IMMA.16832.S8.S8 R0, R1, R2, R3;' for i in range(16));v=counters.parse_sass(text,'kernel');self.assertEqual(v['recognized_static_instructions'],16);self.assertIn('static',v['scope'])
 def test_existing_actual_resource_math_unchanged(self):
  r=ROOT/'outputs/modelopt_p3_20261028_v1';s=read(r/'host_local_review/summary.json');raw=r/'pulled/local_measurement'
  for row in s['rounds']:
   t,p,_,_=fp.resource_stats(raw/row['id'],row['window']);self.assertEqual(t,row['telemetry']);self.assertEqual(p,row['process'])
 def test_no_full_model_quality_claim(self):self.assertFalse(read(R/'native_review.json')['full_model_quality_pass'])

if __name__=='__main__':unittest.main()
