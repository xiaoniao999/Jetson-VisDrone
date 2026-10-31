"""Guard wrong-layer, warmup, scope and serialization failures before GPU collection."""
from pathlib import Path
import copy,json,sys,unittest
P=Path(__file__).resolve().parents[1];sys.path.insert(0,str(P/'tools'))
import modelopt_conv1_evidence as study
R=P/'outputs/modelopt_conv1_20261029_v1'

class Guards(unittest.TestCase):
    def setUp(self):
        self.plan=json.loads((R/'ncu_plan.json').read_text())
        self.selector=self.plan['targets'][0]['selector']
        # Parser-only synthetic identity, not actual model1 hardware evidence.
        self.row=dict(nvtx_layer='model.1.conv.weight + /model.1/conv/Conv',
                      kernel_name=self.selector['expected_kernel'],
                      nvtx_domains=[dict(ranges=['ConcatDiagnostic'])])

    def test_actual_prepared_plan(self):study.validate_plan(self.plan)
    def test_exact_layer(self):self.assertIs(study.select([self.row],self.selector),self.row)
    def test_other_layer_same_function(self):
        other=copy.deepcopy(self.row);other['nvtx_layer']='model.3.conv.weight + /model.3/conv/Conv'
        self.assertIs(study.select([other,self.row],self.selector),self.row)
    def test_ambiguous_same_layer(self):
        with self.assertRaises(ValueError):study.select([self.row,self.row],self.selector)
    def test_wrong_function(self):
        self.row['kernel_name']='different'
        with self.assertRaises(ValueError):study.select([self.row],self.selector)
    def test_wrong_onnx_node(self):
        self.row['nvtx_layer']='model.1.conv.weight + /model.3/conv/Conv'
        with self.assertRaises(ValueError):study.select([self.row],self.selector)
    def test_outside_single_batch(self):
        self.row['nvtx_domains']=[]
        with self.assertRaises(ValueError):study.select([self.row],self.selector)
    def test_c2_rejected(self):
        self.plan['C1_primary']=False
        with self.assertRaises(ValueError):study.validate_plan(self.plan)
    def test_candidate_not_allowed(self):
        self.plan['candidate_selected']=True
        with self.assertRaises(ValueError):study.validate_plan(self.plan)
    def test_missing_metric(self):
        self.plan['metrics'].pop()
        with self.assertRaises(ValueError):study.validate_plan(self.plan)
    def test_changed_filter(self):
        self.selector['nvtx_filter']='ConcatDiagnostic/'
        with self.assertRaises(ValueError):study.validate_plan(self.plan)
    def test_incomplete_warmup(self):
        self.plan['diagnostic_cases']['reference']['meta']['warm_batches']=49
        with self.assertRaises(ValueError):study.validate_plan(self.plan)
    def test_multiple_batches(self):
        self.plan['diagnostic_cases']['reference']['meta']['formal_batches']=100
        with self.assertRaises(ValueError):study.validate_plan(self.plan)
    def test_incomplete_consumer(self):
        self.plan['diagnostic_cases']['reference']['meta']['output_bytes']=19660800
        with self.assertRaises(ValueError):study.validate_plan(self.plan)
    def test_changed_preload_order(self):
        self.plan['LD_PRELOAD']=':'.join(reversed(self.plan['LD_PRELOAD'].split(':')))
        with self.assertRaises(ValueError):study.validate_plan(self.plan)
    def test_whitespace_not_layer_change(self):
        rows=json.loads((R/'native_pull/correctness/real_reference_locked.bin.layers.json').read_text())['Layers']
        self.assertEqual(study.layers_identity(rows),study.layers_identity(json.loads(json.dumps(rows,indent=7))))
        self.assertEqual(study.layers_identity(rows),self.plan['qualified_profile_layers_sha256'])
    def test_actual_tactic_change_detected(self):
        rows=json.loads((R/'native_pull/correctness/real_reference_locked.bin.layers.json').read_text())['Layers']
        target=next(x for x in rows if '/model.1/conv/Conv' in x.get('Metadata',''));target['TacticValue']='0x214bdfa026549ff2'
        self.assertNotEqual(study.layers_identity(rows),self.plan['qualified_profile_layers_sha256'])
    def test_no_formal_capacity_flags(self):
        command=study.profile_command(Path(self.plan['study_on_board']),self.plan)
        self.assertIn('--duration=0',command);self.assertIn('--separateProfileRun',command)
        self.assertIn('--iterations=100',command);self.assertNotIn('--useCudaGraph',command)

if __name__=='__main__':unittest.main(verbosity=2)
