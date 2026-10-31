#!/usr/bin/env python3
"""Guard native-reference promotion, three controls and current-only hardware capture."""
from pathlib import Path
import copy,json,hashlib,sys,csv,io,unittest
P=Path(__file__).resolve().parents[1];sys.path.insert(0,str(P/'tools'))
import modelopt_conv3_address_local as local
import modelopt_conv3_address_counters as counter
import modelopt_input_pack_local as sampling
R=P/'outputs/modelopt_conv3_address_20261029_v1';read=lambda f:json.loads(f.read_text())
class Protocol(unittest.TestCase):
 def plan(self):
  s=Path('/home/zhang/Jetson-VisDrone/outputs')/R.name;i=read(R/'measurement_identity.json');root=s/'local_measurement'
  return dict(scope=local.SCOPE,study_on_board=str(s),identity=i,order=local.ORDER,environment={'LD_PRELOAD':i['LD_PRELOAD']},minimum_local_reduction_percent=5.0,rounds=[dict(id=f'{n:02d}_{l}',label=l,command=local.command(s,i,l,root/f'{n:02d}_{l}')) for n,l in enumerate(local.ORDER,1)],profiles=[dict(id='profile_'+l,label=l,command=local.command(s,i,l,root/('profile_'+l),True)) for l in local.PROFILE_LABELS])
 def reject(self,fn):
  p=self.plan();fn(p)
  with self.assertRaises(ValueError):local.validate_plan(p)
 def selector(self):return read(R/'ncu_plan.json')['targets'][0]['selector']
 def row(self):return dict(kernel_name='spatial3addr::conv3AddressPrecomputed(const signed char *, const signed char *, const float *, const float *, float, signed char *, int *)',nvtx_layer='Model3AddressPrecomputePlugin',nvtx_domains=[dict(ranges=['ConcatDiagnostic'])])
 def test_current_plan(self):local.validate_plan(self.plan())
 def test_existing_sampler(self):self.assertIs(local.sampling.monitored_local,sampling.monitored_local)
 def test_three_controls_four_each(self):self.assertEqual(local.ORDER,['reference','slow','packed','packed','slow','reference']*2)
 def test_C2_rejected(self):self.reject(lambda p:p['rounds'][0]['command'].append('--infStreams=2'))
 def test_short_round_rejected(self):self.reject(lambda p:p['rounds'][0]['command'].append('--iterations=4'))
 def test_missing_native_control_rejected(self):self.reject(lambda p:p['rounds'].pop(0))
 def test_weakened_gate_rejected(self):self.reject(lambda p:p.__setitem__('minimum_local_reduction_percent',4))
 def test_preload_change_rejected(self):self.reject(lambda p:p['environment'].__setitem__('LD_PRELOAD','/wrong.so'))
 def test_missing_library_rejected(self):self.reject(lambda p:p['identity']['libraries'].pop('spatial3_address'))
 def test_only_two_needed_profiles(self):self.assertEqual(local.PROFILE_LABELS,['reference','packed'])
 def test_missing_profile_rejected(self):self.reject(lambda p:p['profiles'].pop())
 def test_hardware_plan(self):counter.validate_counter_plan(read(R/'ncu_plan.json'))
 def test_old_hardware_recapture_rejected(self):
  p=read(R/'ncu_plan.json');p['targets'].append(dict(p['targets'][0],id='reference_tensor_schedule',label='reference'))
  with self.assertRaises(ValueError):counter.validate_counter_plan(p)
 def test_missing_metric_rejected(self):
  p=read(R/'ncu_plan.json');p['metrics'].pop()
  with self.assertRaises(ValueError):counter.validate_counter_plan(p)
 def test_unique_actual_map(self):self.assertEqual(counter.selected_mapping([self.row()],self.selector()),self.row())
 def test_wrong_layer_rejected(self):
  with self.assertRaises(ValueError):counter.selected_mapping([dict(self.row(),nvtx_layer='Model3SpatialReusePlugin')],self.selector())
 def test_wrong_function_rejected(self):
  with self.assertRaises(ValueError):counter.selected_mapping([dict(self.row(),kernel_name='oldkernel')],self.selector())
 def test_duplicate_map_rejected(self):
  with self.assertRaises(ValueError):counter.selected_mapping([self.row(),self.row()],self.selector())
 def test_warmup_map_rejected(self):
  with self.assertRaises(ValueError):counter.selected_mapping([dict(self.row(),nvtx_domains=[])],self.selector())
 def test_payload_function_bound_to_actual_map(self):
  with self.assertRaises(ValueError):counter.verify_target(dict(self.row(),kernel_name='wrong'),self.selector(),self.row())
 def test_cleanup_only_own_case(self):self.assertFalse(counter.own_runner(['/checker','/e','/in','/other/output','--diagnostic'],Path('/checker'),Path('/case')))
 def test_previous_complete_sass_parse(self):
  f=P/'outputs/modelopt_conv3_reuse_20261029_v1/counter_raw_qualified/packed_tensor_schedule/sass.stdout';s=f.read_text();k=next(csv.reader(io.StringIO(s)))[1];self.assertEqual(counter.parse_sass(s,k)['recognized_static_instructions'],3880)
 def test_exact_geometry_model_and_bounded_selection(self):
  x=read(R/'ADDRESS_DEPENDENCY_BUDGET.json');self.assertEqual(x['address_checks']['fragment_lane_tap_checks'],921600);self.assertTrue(x['address_checks']['all_physical_src_dst_and_padding_identical']);self.assertEqual(read(R/'candidate_plan.json')['candidate_count'],1)
 def test_no_spill_and_actual_loop_evidence(self):
  r=read(R/'native_review.json')['resource'];self.assertEqual(r['local_bytes'],0);self.assertEqual(r['occupancy_API_max_blocks'],2);self.assertEqual(r['user_shared_bytes'],81280);self.assertFalse(read(R/'STATIC_LOOP_QUALIFICATION.json')['metadata_inside_MMA_loops'])
 def test_complete18_all_three_outputs_exact(self):self.assertTrue(all(x['reference_sha256']==x['slow_sha256']==x['candidate_sha256'] for x in read(R/'native_review.json')['results'].values()))
 def test_public_source_matches_actual_object_source(self):
  sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();self.assertEqual(sha(P/'tools/spatial_conv/conv3_address_precompute.cu'),read(R/'NATIVE_PROTOTYPE_COMPLETE.json')['source_sha256'])
 def test_unchanged_graph_outside_plugin(self):
  import onnx
  a=onnx.load(P/'outputs/modelopt_conv3_reuse_20261029_v1/plugin_v1/graph/neighborhood.onnx');b=onnx.load(R/'plugin_v1/graph/neighborhood.onnx');self.assertEqual([t.SerializeToString() for t in a.graph.initializer],[t.SerializeToString() for t in b.graph.initializer]);self.assertEqual([n.SerializeToString() for n in a.graph.node if n.op_type!='VisDroneSpatial3'],[n.SerializeToString() for n in b.graph.node if n.op_type!='VisDroneSpatial3Address'])
if __name__=='__main__':unittest.main(verbosity=2)
