"""Protect the four-site scope, actual implementation binding and original gate."""
from pathlib import Path
from copy import deepcopy
from collections import Counter
import ast,json,sys,tempfile,unittest
import onnx
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
import modelopt_fp16_layout_family as graph
import modelopt_fp16_layout_family_local as local
import modelopt_fp16_layout_local as previous
import modelopt_input_pack_local as sampling
R=ROOT/'outputs/modelopt_fp16_family_20261029_v1'
read=lambda f:json.loads(Path(f).read_text())
class Protocol(unittest.TestCase):
 def model(self):return onnx.load(str(R/'graph/neighborhood.onnx'))
 def plan(self):
  identity=read(R/'measurement_identity.json');s=Path('/study');root=s/'local_measurement'
  return dict(scope=local.SCOPE,study_on_board=str(s),identity=identity,order=local.ORDER,minimum_local_reduction_percent=5.0,environment=dict(LD_PRELOAD=identity['LD_PRELOAD']),rounds=[dict(id=f'{i:02d}_{n}',label=n,command=local.command(s,identity,n,root/f'{i:02d}_{n}')) for i,n in enumerate(local.ORDER,1)],profiles=[dict(id='profile_'+n,label=n,command=local.command(s,identity,n,root/('profile_'+n),True)) for n in local.LABELS])
 def test_reuses_monitor_not_new_timing_framework(self):self.assertIs(local.sampling.monitored_local,sampling.monitored_local)
 def test_formal_commands_unchanged_from_prior(self):
  s=Path('/study');i=read(R/'measurement_identity.json')
  for label in local.LABELS:
   for profile in [False,True]:self.assertEqual(local.command(s,i,label,s/'result',profile),previous.command(s,i,label,s/'result',profile))
 def test_preserves_existing_resource_audits(self):
  a=ast.parse(Path(local.__file__).read_text());b=ast.parse(Path(previous.__file__).read_text())
  def node(m,name):return next(n for n in m.body if isinstance(n,ast.FunctionDef) and n.name==name)
  # Only reporting scope/narrative/status changes in the exact existing audit.
  x=ast.dump(node(a,'audit'));y=ast.dump(node(b,'audit')).replace('native_FP16_layout_local_raw_audited','native_FP16_four_copy_local_raw_audited').replace('One FP16 format-copy replacement','Four matched FP16 format-copy replacements')
  self.assertEqual(x,y)
 def test_complete_original_scope_and_four_edges(self):
  a=self.model();b=graph.rewrite(a);old={n.name:n.SerializeToString() for n in a.graph.node}
  changes=[n for n in b.graph.node if n.name in old and n.SerializeToString()!=old[n.name]]
  self.assertEqual(len(changes),8);self.assertEqual(sum(n.op_type=='Conv' for n in b.graph.node),15)
  self.assertEqual(Counter(n.op_type for n in b.graph.node)-Counter(n.op_type for n in a.graph.node),Counter({graph.PLUGIN:4}))
  for attr in ['initializer','input','output']:self.assertEqual([v.SerializeToString() for v in getattr(a.graph,attr)],[v.SerializeToString() for v in getattr(b.graph,attr)])
 def test_full_graph_and_local_rule_same_four_sites(self):
  full=onnx.load(str(R/'graph/full_model_candidate.onnx'));local_graph=onnx.load(str(R/'graph/neighborhood_candidate.onnx'))
  for m in [full,local_graph]:self.assertEqual([n.input[0] for n in m.graph.node if n.op_type==graph.PLUGIN],list(graph.SITES));onnx.checker.check_model(m)
 def test_unknown_consumer_rejected(self):
  for site in graph.SITES:
   a=self.model();a.graph.node.append(onnx.helper.make_node('Identity',[site],['unknown'],name='UnexpectedConsumer'))
   with self.assertRaises(ValueError):graph.rewrite(a)
 def test_wrong_shape_rejected(self):
  a=self.model();next(v for v in a.graph.value_info if v.name==graph.SITES[0]).type.tensor_type.shape.dim[1].dim_value=64
  with self.assertRaises(ValueError):graph.rewrite(a)
 def test_wrong_dtype_rejected(self):
  a=self.model();next(v for v in a.graph.value_info if v.name==graph.SITES[2]).type.tensor_type.elem_type=onnx.TensorProto.FLOAT
  with self.assertRaises(ValueError):graph.rewrite(a)
 def test_extra_existing_site_plugin_rejected(self):
  with self.assertRaises(ValueError):graph.rewrite(onnx.load(str(R/'graph/neighborhood_candidate.onnx')))
 def test_valid_plan(self):local.validate_plan(self.plan())
 def test_original_gate_cannot_be_reduced(self):
  p=self.plan();p['minimum_local_reduction_percent']=2.5
  with self.assertRaises(ValueError):local.validate_plan(p)
 def test_order_cannot_be_shortened(self):
  p=self.plan();p['rounds'].pop()
  with self.assertRaises(ValueError):local.validate_plan(p)
 def test_input_cannot_be_random(self):
  p=self.plan();p['rounds'][0]['command']=[x for x in p['rounds'][0]['command'] if not x.startswith('--loadInputs=')]
  with self.assertRaises(ValueError):local.validate_plan(p)
 def test_C1_cannot_be_C2(self):
  p=self.plan();c=p['rounds'][0]['command'];c[c.index('--infStreams=1')]='--infStreams=2'
  with self.assertRaises(ValueError):local.validate_plan(p)
 def test_profiles_separate(self):
  p=self.plan();p['profiles'][0]['command'].remove('--separateProfileRun')
  with self.assertRaises(ValueError):local.validate_plan(p)
 def test_preload_must_match_identity(self):
  p=self.plan();p['environment']['LD_PRELOAD']=''
  with self.assertRaises(ValueError):local.validate_plan(p)
 def test_current_native_outputs_and_all_Conv_preserved(self):
  v=read(R/'native_review.json');self.assertEqual(v['conv_count'],15);self.assertEqual(v['conv_tactic_changes'],0);self.assertEqual(len(v['copies']),4);self.assertEqual(sum(v['unchanged_native_kgen_Tactics'].values()),6)
  for kind in ['generated','real']:self.assertEqual((R/f'qualified_outputs/{kind}_reference.bin').read_bytes(),(R/f'qualified_outputs/{kind}_candidate.bin').read_bytes())
 def test_reference_descriptor_difference_explicit(self):
  for v in read(R/'native_review.json')['copies'].values():self.assertIn('% 16',v['reference_copy']['Outputs'][0]['Format/Datatype']);self.assertIn('% 8',v['candidate_plugin']['Outputs'][0]['Format/Datatype'])
 def test_exact_reused_library_machinecode(self):
  a=read(R/'measurement_identity.json');b=read(ROOT/'outputs/modelopt_fp16_layout_20261029_v1/measurement_identity.json');self.assertEqual(a['libraries'],b['libraries']);self.assertEqual(a['checker_sha256'],b['checker_sha256']);self.assertEqual(read(R/'SASS_IDENTITY.json')['production_library_sha256'],a['libraries']['fp16_layout']['sha256'])
 def test_actual_mapping_not_NoOp_launch_count(self):
  v=read(R/'CURRENT_KERNEL_BINDINGS.json');self.assertEqual(v['mapping_kernels'],dict(reference=33,packed=33));self.assertEqual(len(v['copies']),4);self.assertTrue(v['other29_actual_kernel_signatures_unchanged'])
  self.assertEqual(v['candidate'],graph.read_single_batch_mapping(R/'diagnostic_packed/timeline.sqlite'))
 def test_cache_existing_values_unchanged(self):
  v=read(R/'native_review.json');self.assertTrue(v['cache_existing_values_unchanged']);self.assertEqual(v['cache_old_keys'],1713);self.assertEqual(v['cache_new_keys'],3)
 def test_no_full_quality_or_performance_claim(self):self.assertFalse(read(R/'native_review.json')['full_model_quality_pass']);self.assertEqual(local.MIN_REDUCTION_PERCENT,5.0);self.assertEqual(local.ORDER,['reference','packed','packed','reference']*2)
 def test_ready_cannot_omit_required_asset(self):
  with tempfile.TemporaryDirectory() as d:
   r=Path(d);(r/'LOCAL_READY.json').write_text(json.dumps(dict(scope=local.SCOPE,hardware_reports=0,sites=4,callers={},board_files={})))
   with self.assertRaisesRegex(ValueError,'required inputs omitted'):local.preflight(r)
if __name__=='__main__':unittest.main()
