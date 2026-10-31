#!/usr/bin/env python3
"""Guard the complete neighborhood, exact target binding and original promotion gates."""
from pathlib import Path
import copy,csv,hashlib,io,json,re,sys,unittest
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
import modelopt_conv3_reuse_local as local
import modelopt_conv3_reuse_counters as counters
import modelopt_input_pack_local as sampling
R=ROOT/'outputs/modelopt_conv3_reuse_20261029_v1'
read=lambda p:json.loads(p.read_text())
class Protocol(unittest.TestCase):
 def plan(self):
  study=Path('/home/zhang/Jetson-VisDrone/outputs')/R.name;i=read(R/'measurement_identity.json');root=study/'local_measurement'
  return dict(scope=local.SCOPE,study_on_board=str(study),identity=i,order=local.ORDER,environment={'LD_PRELOAD':i['LD_PRELOAD']},minimum_local_reduction_percent=5.0,rounds=[dict(id=f'{n:02d}_{v}',label=v,command=local.command(study,i,v,root/f'{n:02d}_{v}')) for n,v in enumerate(local.ORDER,1)],profiles=[dict(id='profile_'+v,label=v,command=local.command(study,i,v,root/('profile_'+v),True)) for v in local.LABELS])
 def reject(self,mutate):
  p=self.plan();mutate(p)
  with self.assertRaises(ValueError):local.validate_plan(p)
 def row(self,label='packed',formal=True):
  x=read(R/'ncu_plan.json')['targets'][label=='packed']['selector'];layer='Model3SpatialReusePlugin' if label=='packed' else 'model.3.conv.weight + /model.3/conv/Conv'
  return dict(kernel_name=x['expected_kernel'] or 'spatial3::conv3SpatialReuse(const signed char *, const signed char *, const float *, const float *, float, signed char *, int *)',nvtx_layer=layer,nvtx_domains=[dict(ranges=['ConcatDiagnostic'] if formal else [])])
 def selector(self,label='packed'):return read(R/'ncu_plan.json')['targets'][label=='packed']['selector']
 def test_current_plan(self):local.validate_plan(self.plan())
 def test_existing_monitor(self):self.assertIs(local.sampling.monitored_local,sampling.monitored_local)
 def test_C2_not_primary_local(self):self.reject(lambda p:p['rounds'][0]['command'].append('--infStreams=2'))
 def test_short_warmup_rejected(self):self.reject(lambda p:p['rounds'][0]['command'].__setitem__(6,'--warmUp=0'))
 def test_short_formal_rejected(self):self.reject(lambda p:p['rounds'][0]['command'].append('--iterations=4'))
 def test_omitted_profile_rejected(self):self.reject(lambda p:p['profiles'].pop())
 def test_weakened_gate_rejected(self):self.reject(lambda p:p.__setitem__('minimum_local_reduction_percent',4.9))
 def test_fewer_pairs_rejected(self):self.reject(lambda p:p['rounds'].pop())
 def test_wrong_preload_rejected(self):self.reject(lambda p:p['environment'].__setitem__('LD_PRELOAD','/wrong.so'))
 def test_omitted_library_rejected(self):self.reject(lambda p:p['identity']['libraries'].pop('spatial3'))
 def test_counters_plan(self):counters.validate_counter_plan(read(R/'ncu_plan.json'))
 def test_missing_metric_rejected(self):
  p=read(R/'ncu_plan.json');p['metrics'].pop()
  with self.assertRaises(ValueError):counters.validate_counter_plan(p)
 def test_plugin_layer_binding(self):self.assertEqual(counters.selected_mapping([self.row()],self.selector()),self.row())
 def test_native_layer_binding(self):self.assertEqual(counters.selected_mapping([self.row('reference')],self.selector('reference')),self.row('reference'))
 def test_other_plugin_layer_rejected(self):
  with self.assertRaises(ValueError):counters.selected_mapping([dict(self.row(),nvtx_layer='OtherPlugin')],self.selector())
 def test_wrong_function_rejected(self):
  with self.assertRaises(ValueError):counters.selected_mapping([dict(self.row(),kernel_name='wrong')],self.selector())
 def test_ambiguous_mapping_rejected(self):
  with self.assertRaises(ValueError):counters.selected_mapping([self.row(),self.row()],self.selector())
 def test_warmup_mapping_rejected(self):
  with self.assertRaises(ValueError):counters.selected_mapping([self.row(formal=False)],self.selector())
 def test_wrong_metric_layer_rejected(self):
  with self.assertRaises(ValueError):counters.verify_target(dict(self.row(),nvtx_layer='wrong'),self.selector(),self.row())
 def test_actual_prior_complete_SASS_parser(self):
  f=ROOT/'outputs/modelopt_conv3_20261028_v1/counter_raw_qualified/reference_tensor_schedule/sass.stdout';s=f.read_text();k=next(csv.reader(io.StringIO(s)))[1];self.assertEqual(counters.parse_sass(s,k)['recognized_static_instructions'],6984)
 def test_cleanup_cannot_kill_other_case(self):self.assertFalse(counters.own_runner(['/checker','/e','/in','/other/out','--diagnostic'],Path('/checker'),Path('/case')))
 def test_current_neighborhood_full_scope(self):
  import onnx
  a=onnx.load(R/'graph/neighborhood.onnx');b=onnx.load(R/'plugin_v1/graph/neighborhood.onnx');self.assertEqual(sum(n.op_type=='Conv' for n in a.graph.node),18);self.assertEqual(sum(n.op_type=='Conv' for n in b.graph.node),17);self.assertEqual(sum(n.op_type=='VisDroneSpatial3' for n in b.graph.node),1)
  old={n.name:n.SerializeToString() for n in a.graph.node};self.assertTrue(all(n.SerializeToString()==old[n.name] for n in b.graph.node if n.op_type!='VisDroneSpatial3'))
 def test_exact_target_and_neighborhood_evidence(self):
  q=read(R/'probe_sync_v1/COMPLETE.json');self.assertTrue(all(z['int8_mismatches']==0 and z.get('acc_mismatches',0)==0 for v in q['results'].values() for z in v.values()));self.assertTrue(all(x['byteexact'] for x in read(R/'native_review.json')['results'].values()))
 def test_sanitizer_unavailable_not_pass(self):self.assertEqual(read(R/'native_review.json')['sanitizer_status'],'unavailable_GPU_debugging_disabled_not_a_pass')
 def test_public_source_is_actual_compiled_source(self):
  sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();self.assertEqual(sha(ROOT/'tools/spatial_conv/conv3_spatial_reuse.cu'),sha(R/'register_repair_v1/candidate_src/spatial_reuse.cu'));self.assertEqual(sha(ROOT/'tools/spatial_conv/spatial3_plugin.cpp'),sha(R/'plugin_v1/spatial3_plugin.cpp'))
 def test_no_spill_same_twoCTA_hypothesis(self):
  q=read(R/'native_review.json')['resource'];self.assertEqual(q['local_bytes'],0);self.assertEqual(q['occupancy_API_max_blocks'],2);self.assertEqual(q['user_shared_bytes'],81280)
if __name__=='__main__':unittest.main(verbosity=2)
