"""Study guards for bit preservation, real format boundaries and bounded profiling."""
from pathlib import Path
import csv,io,json,sys,unittest,copy,re
import onnx
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
import modelopt_fp16_layout as graph
import modelopt_fp16_layout_local as local
import modelopt_fp16_layout_counters as counters
import modelopt_input_pack_local as sampling
R=ROOT/'outputs/modelopt_fp16_layout_20261029_v1'
read=lambda f:json.loads(f.read_text())
class Protocol(unittest.TestCase):
 def plan(self):return read(R/'ncu_plan.json')
 def selector(self):return self.plan()['targets'][0]['selector']
 def row(self,layer=None,formal=True):
  s=self.selector();return dict(kernel_name=s['expected_kernel'],nvtx_layer=layer or s['layer_contains'],nvtx_domains=[dict(ranges=['ConcatDiagnostic'] if formal else [])])
 def test_reuses_existing_monitor(self):self.assertIs(local.sampling.monitored_local,sampling.monitored_local)
 def test_fixed_real_input_and_C1(self):
  c=local.command(Path('/study'),dict(engines={'reference':dict(path='/e')}),'reference',Path('/result'))
  for x in ['--loadInputs=images:/study/real_neighborhood/images.bin','--infStreams=1','--warmUp=2000','--duration=10','--iterations=400','--noDataTransfers']:self.assertIn(x,c)
 def test_separate_instrumented_profile(self):
  c=local.command(Path('/study'),dict(engines={'packed':dict(path='/e')}),'packed',Path('/result'),True)
  for x in ['--separateProfileRun','--duration=0','--iterations=100']:self.assertIn(x,c)
 def test_original_gate_balanced_pairs_and_libraries(self):
  self.assertEqual(local.ORDER,['reference','packed','packed','reference']*2);self.assertEqual(local.MIN_REDUCTION_PERCENT,5);self.assertEqual(local.LIBRARY_COUNT,5)
 def test_graph_changes_only_two_original_input_edges(self):
  a=onnx.load(str(R/'graph/neighborhood.onnx'));b=graph.candidate(a);old={x.name:x.SerializeToString() for x in a.graph.node}
  self.assertEqual([x.name for x in b.graph.node if x.name in old and x.SerializeToString()!=old[x.name]],['/model.2/m.1/m/m.0/cv2/act/Sigmoid','/model.2/m.1/m/m.0/cv2/act/Mul'])
  self.assertEqual([v.SerializeToString() for v in a.graph.initializer],[v.SerializeToString() for v in b.graph.initializer]);self.assertEqual(sum(x.op_type=='Conv' for x in b.graph.node),15)
 def test_unknown_consumer_rejected(self):
  a=onnx.load(str(R/'graph/neighborhood.onnx'));a.graph.node.append(onnx.helper.make_node('Identity',[graph.TARGET],['other'],name='unexpected'))
  with self.assertRaises(AssertionError):graph.candidate(a)
 def test_native_bit_oracles_and_machinecode_binding(self):
  review=read(R/'native_review.json');self.assertTrue(review['all_half_bitpatterns_B1to4']);self.assertTrue(review['oracle_device_machine_code_identical']);self.assertFalse(review['full_model_quality_pass'])
  for n in [1,2,3,4]:self.assertEqual((R/f'qualified_outputs/oracle_b{n}.bin').read_bytes(),(R/f'oracle_inputs_b{n}/expected_hwc8.bin').read_bytes())
 def test_complete15Conv_and_native_arithmetic_preserved(self):
  v=read(R/'native_review.json');self.assertEqual(v['conv_count'],15);self.assertEqual(v['conv_tactic_changes'],0);self.assertEqual(sum(v['unchanged_native_kgen_Tactics'].values()),6)
  for kind in ['generated','real']:self.assertEqual((R/f'qualified_outputs/{kind}_reference.bin').read_bytes(),(R/f'qualified_outputs/{kind}_candidate.bin').read_bytes())
 def test_actual_C48_formats_and_required_copy(self):
  v=read(R/'native_review.json');self.assertEqual(v['candidate_plugin']['Inputs'][0]['Dimensions'],[4,48,160,160]);self.assertIn('Thirty-two',v['candidate_plugin']['Inputs'][0]['Format/Datatype']);self.assertIn('% 8',v['candidate_plugin']['Outputs'][0]['Format/Datatype'])
  self.assertEqual(v['runtime_types']['reference']['Reformat'],v['runtime_types']['packed']['Reformat']+1)
 def test_sector_budget_and_no_padding_access(self):
  a=read(R/'candidate_address_review.json');self.assertTrue(all(x['padding_not_read'] and x['destination_complete_once'] and x['bits_equal_independent_oracle'] for x in a['batches'].values()))
  self.assertTrue(all(x['read_32B_sectors']==x['write_32B_sectors']==16 for x in a['warps']))
 def test_actual_current_kernel_bindings(self):
  x=read(R/'CURRENT_KERNEL_BINDINGS.json')['cases'];self.assertEqual(x['reference']['mapping_kernels'],33);self.assertEqual(x['packed']['mapping_kernels'],33)
  self.assertIn('permutationKernelPLC3',x['reference']['record']['kernel']['kernel_name']);self.assertIn('visdrone_fp16_layout::copyC48ToHWC8',x['packed']['record']['kernel']['kernel_name'])
 def test_valid_counter_plan(self):counters.validate_counter_plan(self.plan())
 def test_missing_metric_rejected(self):
  p=self.plan();p['metrics'].pop()
  with self.assertRaises(ValueError):counters.validate_counter_plan(p)
 def test_wrong_copy_scope_rejected(self):
  p=self.plan();p['targets'][0]['selector']['layer_contains']='Reformatting CopyNode unrelated'
  with self.assertRaises(ValueError):counters.validate_counter_plan(p)
 def test_unique_exact_function_mapping(self):self.assertEqual(counters.selected_mapping([self.row('other'),self.row()],self.selector()),self.row())
 def test_same_function_wrong_layer_rejected(self):
  with self.assertRaises(ValueError):counters.selected_mapping([self.row('other')],self.selector())
 def test_duplicate_and_warmup_rejected(self):
  for rows in [[self.row(),self.row()],[self.row(formal=False)]]:
   with self.assertRaises(ValueError):counters.selected_mapping(rows,self.selector())
 def test_wrong_function_rejected(self):
  row=self.row();row['kernel_name']='other'
  with self.assertRaises(ValueError):counters.selected_mapping([row],self.selector())
 def test_strict_singlebatch_and_source_capture(self):
  c=counters.command(Path('/ncu'),Path('/checker'),Path('/launcher'),Path('/case'),['m'],False,'a(b)',self.selector()['nvtx_filter'])
  for flag,value in [('--profile-from-start','off'),('--import-sass','on'),('--launch-count','1'),('--replay-mode','application'),('--app-replay-mode','strict'),('--app-replay-match','grid'),('--cache-control','none'),('--clock-control','none')]:self.assertEqual(c[c.index(flag)+1],value)
 def test_bounded_mapping_and_cleanup_ownership(self):
  c=counters.command(Path('/ncu'),Path('/checker'),Path('/launcher'),Path('/case'),['m'],True);self.assertEqual(c[c.index('--launch-count')+1],'64');self.assertFalse(counters.own_runner(['/checker','/e','/in','/unrelated/out','--diagnostic'],Path('/checker'),Path('/case')))
 def test_actual_previous_complete_csv_sass_parser(self):
  f=ROOT/'outputs/modelopt_conv5_20261028_v1/counter_raw_qualified/reference_tensor_schedule/sass.stdout';text=f.read_text();kernel=next(csv.reader(io.StringIO(text)))[1];self.assertEqual(counters.parse_sass(text,kernel)['recognized_static_instructions'],6496)
 def test_source_export_and_machinecode_identity_guard(self):
  self.assertIn("'--metrics','smsp__inst_executed.sum','--csv'",(ROOT/'tools/modelopt_fp16_layout_counters.py').read_text());self.assertEqual(read(R/'SASS_IDENTITY.json')['status'],'exact_instruction_PC_opcode_and_encoding_identity')
if __name__=='__main__':unittest.main()
