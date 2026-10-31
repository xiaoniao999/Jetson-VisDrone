"""Protect reuse,first-Conv identity and bounded work before actual missing-report collection."""
from pathlib import Path
import copy,json,sys,unittest
P=Path(__file__).resolve().parents[1];sys.path.insert(0,str(P/'tools'))
import modelopt_conv0_evidence as evidence
R=P/'outputs/modelopt_conv0_20261029_v1'

class Guards(unittest.TestCase):
    def setUp(self):self.plan=json.loads((R/'ncu_plan.json').read_text())
    def test_prepared_actual_plan(self):evidence.validate_plan(self.plan)
    def test_bound_reference_matches_plan(self):
        reference=json.loads((R/'REUSED_REFERENCE.json').read_text())
        self.assertEqual(self.plan['reused_reference'],reference)
        self.assertFalse(any(n.endswith('.sh') for n in reference['installed_assets']))
    def test_actual_qualified_map(self):
        row=evidence.reused_mapping(self.plan)
        self.assertEqual(row['metrics']['launch__grid_size']['value'],3200)
        self.assertIn('/model.0/conv/Conv',row['nvtx_layer'])
    def reject_plan(self,key,value):
        self.plan[key]=value
        with self.assertRaises(ValueError):evidence.validate_plan(self.plan)
    def test_no_c2(self):self.reject_plan('C1_primary',False)
    def test_no_candidate(self):self.reject_plan('candidate_selected',True)
    def test_no_new_Profile(self):self.reject_plan('new_Profile',True)
    def test_no_new_mapping(self):self.reject_plan('new_mapping',True)
    def test_no_new_build(self):self.reject_plan('new_native_build',True)
    def test_no_missing_metric(self):
        self.plan['metrics'].pop()
        with self.assertRaises(ValueError):evidence.validate_plan(self.plan)
    def test_no_wrong_NVTX(self):
        self.plan['targets'][0]['selector']['nvtx_filter']='ConcatDiagnostic/'
        with self.assertRaises(ValueError):evidence.validate_plan(self.plan)
    def test_no_wrong_function(self):
        self.plan['targets'][0]['selector']['expected_kernel']='other'
        with self.assertRaises(ValueError):evidence.validate_plan(self.plan)
    def test_no_replay100batches(self):
        self.plan['diagnostic_cases']['reference']['meta']['formal_batches']=100
        with self.assertRaises(ValueError):evidence.validate_plan(self.plan)
    def test_warmup_count(self):
        self.plan['diagnostic_cases']['reference']['meta']['warm_batches']=49
        with self.assertRaises(ValueError):evidence.validate_plan(self.plan)
    def test_complete_original_consumer(self):
        self.plan['diagnostic_cases']['reference']['meta']['output_bytes']=19660800
        with self.assertRaises(ValueError):evidence.validate_plan(self.plan)
    def test_wrong_same_function_layer(self):
        self.plan['reused_reference']['map_record']['nvtx_layer']='model.3.conv.weight + /model.3/conv/Conv'
        with self.assertRaises(ValueError):evidence.reused_mapping(self.plan)
    def test_wrong_range(self):
        self.plan['reused_reference']['map_record']['nvtx_domains']=[]
        with self.assertRaises(ValueError):evidence.reused_mapping(self.plan)
    def test_actual_command_single_target(self):
        s=self.plan['targets'][0]['selector'];b=Path(self.plan['study_on_board']);cmd=evidence.counter.command(Path(self.plan['binary']),Path(self.plan['runner']),b/'ncu_launchers/reference_first_conv.sh',b/'evidence_measurement/reference_first_conv',self.plan['metrics'],False,s['expected_kernel'],s['nvtx_filter'])
        self.assertEqual(cmd[cmd.index('--launch-count')+1],'1');self.assertEqual(cmd[cmd.index('--import-sass')+1],'on');self.assertEqual(cmd[cmd.index('--clock-control')+1],'none')
    def test_ledger_hypotheses_not_measurements(self):
        ledger=json.loads((R/'WORK_LEDGER.json').read_text());self.assertEqual(ledger['logical_MACs_B4'],1061683200);self.assertFalse(ledger['candidate_selected']);self.assertIn('Hypotheses only',ledger['scope'])

if __name__=='__main__':unittest.main(verbosity=2)
