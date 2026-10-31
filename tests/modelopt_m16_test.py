"""Offline model16 scope,source,scale and dependency acceptance checks."""
from pathlib import Path
import copy,hashlib,json,sys,unittest
import numpy as np
import onnx
P=Path(__file__).resolve().parents[1];R=P/'outputs/modelopt_m16_20261030_v1';S=P/'outputs/modelopt_m4_20261030_v1'
read=lambda f:json.loads(f.read_text());sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
class Model16(unittest.TestCase):
 def test_parent_reference_and_protected_sources(self):
  self.assertEqual(read(R/'SOURCE_BINDING.json')['engine_sha256'],'1deeb7387e836238bbcb4be3083ff77cf7801e76943f630f2d8ba3fb6a668110')
  for n,h in read(R/'original_runner_identity.json')['source_sha256'].items():self.assertEqual(sha(P/n),h)
 def test_full_fixed_scope25_and16core(self):
  x=read(R/'OFFLINE_SCOPE.json');self.assertEqual(len(x['neighborhood_Conv_nodes']),25);self.assertEqual(len(x['original_model16_Conv_nodes']),16)
 def test_both_heads_and_other_downsample_consumer_preserved(self):
  m=onnx.load(R/'graph/neighborhood_reference.onnx');n={x.name for x in m.graph.node};self.assertTrue({'/model.14/Resize','/model.15/Concat','/model.18/Concat','P3EntryLayoutPlugin','/model.17/conv/Conv'}<=n)
  self.assertEqual([x.name for x in m.graph.output],['cls','reg','neck'])
 def test_all_original25Conv_and_weights_unchanged(self):
  parent=onnx.load(S/'full_pull/graph/model.onnx');pn={n.name:n.SerializeToString()for n in parent.graph.node};pi={v.name:v.SerializeToString()for v in parent.graph.initializer};m=onnx.load(R/'graph/neighborhood_reference.onnx')
  scope=read(R/'OFFLINE_SCOPE.json');ports=dict(zip(['a','b','cls','reg','neck'],[v['name']for v in scope['source_inputs']+scope['source_outputs']]))
  for n in m.graph.node:
   if n.op_type=='Conv':
    restored=copy.deepcopy(n)
    for seq in [restored.input,restored.output]:
     for i,name in enumerate(seq):seq[i]=ports.get(name,name)
    self.assertEqual(restored.SerializeToString(),pn[n.name])
  for v in m.graph.initializer:self.assertEqual(v.SerializeToString(),pi[v.name])
 def test_budget_excludes_shared_metadata_externalConv(self):
  a=read(R/'ANALYSIS.json');rows=[v for v in a['fixed25_known_native_layer_set']if v['type']in['CaskConvolution','CaskJitConv']];self.assertEqual(len(rows),25)
  self.assertFalse(any('/model.5/conv/Conv'in v['onnx_metadata']for v in rows))
 def test_copy_only_rejected_and_candidate_scenario_is_conditional(self):
  b=read(R/'BUDGET.json');self.assertLess(b['ideal_zero_four_Half_copy_reduction_percent'],5);self.assertGreater(b['conditional_same_cost_scenario_reduction_percent'],5);self.assertTrue(b['prior_cost_not_m16_prediction'])
 def test_actual_current_native_text_identity_not_just_function_name(self):
  q=read(R/'NATIVE_TEXT_IDENTITY.json');h={v['text_sha256']for x in q['engines'].values()for v in x['matches']};self.assertEqual(len(h),1);self.assertEqual(len(q['engines']['current_m4_linear']['matches']),4)
  self.assertEqual({v['registers_from_sh_info']for x in q['engines'].values()for v in x['matches']},{38})
 def test_all_four_actual_mapping_invocations_bound(self):
  a=read(R/'ANALYSIS.json')
  for r in a['residual_paths']:
   rows=r['actual_kernels']['math'];self.assertEqual(len(rows),1);self.assertEqual(rows[0]['kernel_name'],a['native_math_functions'][0]);self.assertEqual(rows[0]['metrics']['launch__grid_size']['value'],1200)
 def test_original_four_scales_and_finite_bounds(self):
  a=read(R/'ANALYSIS.json');c=read(R/'candidate_v1/NATIVE_CASES.json')['cases'];self.assertEqual(len(c),4)
  for r,v in zip(a['residual_paths'],c):
   self.assertEqual(r['skip_DQ']['scale'],v['residual_scale']);self.assertEqual(r['output_Q']['scale'],v['output_scale']);self.assertLess(r['source_rawConv']['conservative_all_INT8_raw_Half_bound'],65504)
 def test_oracle_scales_and_original_half_dtypes(self):
  for c in read(R/'candidate_v1/NATIVE_CASES.json')['cases']:
   f=R/f"candidate_v1/graphs/oracle_{c['index']}.onnx";self.assertEqual(sha(f),c['oracle_sha256']);m=onnx.load(f);onnx.checker.check_model(m);v={x.name:onnx.numpy_helper.to_array(x)for x in m.graph.initializer};self.assertEqual(v['rs'].dtype,np.float16);self.assertEqual(float(v['os']),c['output_scale']);self.assertEqual(int(v['zero']),0)
 def test_native_actual_process_dependencies_covered(self):
  q=read(R/'NUMERIC_READY.json');need=['native_numeric.py','candidate_v1/source/numeric_run.py','candidate_v1/source/oracle0_embedded_1.cubin','candidate_v1/source/SASS_MATH_BINDING.json','NATIVE_TEXT_IDENTITY.json']
  for n in need:self.assertIn(n,q['files_sha256']);self.assertEqual(sha(R/n),q['files_sha256'][n])
 def test_no_new_kernel_or_performance_claim(self):
  x=read(R/'candidate_v1/CHOICE.json');self.assertTrue(x['same_device_code']);self.assertTrue(x['no_parameter_search']);self.assertFalse(x['candidate_adopted']);self.assertEqual(x['required_local_scope_Conv'],25)
 def test_one_candidate_only_four_model16_sites(self):
  g=read(R/'candidate_v1/GRAPH_DERIVATION.json');self.assertEqual(len(g['changes']),4);self.assertTrue(all(x['stem'].startswith('/model.16/')for x in g['changes']));self.assertEqual(sum(x['direct_Q']for x in g['changes']),2)
 def test_all_original_initializers_and_surviving_full_nodes_unchanged(self):
  before=onnx.load(S/'full_pull/graph/model.onnx');after=onnx.load(R/'graph/full_candidate.onnx');old={n.name:n.SerializeToString()for n in before.graph.node}
  self.assertEqual([v.SerializeToString()for v in before.graph.initializer],[v.SerializeToString()for v in after.graph.initializer])
  self.assertTrue(all(n.SerializeToString()==old[n.name]for n in after.graph.node if n.name in old))
 def test_current_full25Conv_compare_is_exact(self):
  sys.path.insert(0,str(R));from native_scope_support import compare
  layers=read(R/'CURRENT_FULL_LAYERS.json')['Layers'];self.assertTrue(compare(layers,layers,read(R/'OFFLINE_SCOPE.json')['neighborhood_Conv_nodes'])['pass_check'])
 def test_changed_tactic_and_format_are_rejected(self):
  sys.path.insert(0,str(R));from native_scope_support import compare,conv_layers
  layers=read(R/'CURRENT_FULL_LAYERS.json')['Layers'];names=read(R/'OFFLINE_SCOPE.json')['neighborhood_Conv_nodes'];rows=copy.deepcopy(layers);target=conv_layers(rows,names)[names[0]];target['TacticValue']='0x0';self.assertFalse(compare(rows,layers,names)['pass_check'])
  rows=copy.deepcopy(layers);conv_layers(rows,names)[names[0]]['Outputs'][0]['Format/Datatype']='wrong';self.assertFalse(compare(rows,layers,names)['pass_check'])
 def test_missing_original_conv_rejected(self):
  sys.path.insert(0,str(R));from native_scope_support import compare,conv_layers
  layers=read(R/'CURRENT_FULL_LAYERS.json')['Layers'];names=read(R/'OFFLINE_SCOPE.json')['neighborhood_Conv_nodes'];name=conv_layers(layers,names)[names[0]]['Name']
  with self.assertRaises(AssertionError):compare([x for x in layers if x['Name']!=name],layers,names)
 def test_native_qualified_before_full_graph_rewrite(self):
  x=read(R/'NUMERIC_REVIEW.json');self.assertEqual(x['finite_blocks'],28);self.assertTrue(x['all3_ports_bitwise_equal']);self.assertTrue(read(R/'candidate_v1/GRAPH_DERIVATION.json')['no_performance_claim'])
if __name__=='__main__':unittest.main()
