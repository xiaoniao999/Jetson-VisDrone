"""Mutation tests for actual prepared commands, replay bounds and first-Conv identity."""
from pathlib import Path
import copy,json,sys,unittest
P=Path(__file__).resolve().parents[1];sys.path.insert(0,str(P/'tools'))
import modelopt_conv0_s2d_local as local
import modelopt_conv0_s2d_counters as counter
R=P/'outputs/modelopt_conv0_20261029_v1'
read=lambda p:json.loads(p.read_text())

class Protocol(unittest.TestCase):
    def setUp(self):
        self.local=read(R/'s2d_local_plan.json');self.ncu=read(R/'s2d_ncu_plan.json')
    def test_prepared_plans(self):local.validate_plan(self.local);counter.validate_plan(self.ncu)
    def reject_local(self,change):
        change(self.local)
        with self.assertRaises(ValueError):local.validate_plan(self.local)
    def reject_ncu(self,change):
        change(self.ncu)
        with self.assertRaises(ValueError):counter.validate_plan(self.ncu)
    def test_no_gate_relaxation(self):self.reject_local(lambda p:p.update(minimum_local_reduction_percent=4))
    def test_no_round_deletion(self):self.reject_local(lambda p:p['rounds'].pop())
    def test_no_Profile_deletion(self):self.reject_local(lambda p:p['profiles'].pop())
    def test_no_C2_local(self):self.reject_local(lambda p:p['rounds'][0]['command'].__setitem__(8,'--infStreams=2'))
    def test_no_warmup_shortening(self):
        self.reject_local(lambda p:p['rounds'][0]['command'].__setitem__(p['rounds'][0]['command'].index('--warmUp=2000'),'--warmUp=100'))
    def test_no_generated_input_swap(self):
        self.reject_local(lambda p:p['rounds'][0]['command'].__setitem__(p['rounds'][0]['command'].index(next(x for x in p['rounds'][0]['command'] if x.startswith('--loadInputs='))),'--loadInputs=images:other.bin'))
    def test_no_sixth_library_omission(self):self.reject_local(lambda p:p['identity']['libraries'].pop('stem_s2d'))
    def test_no_preload_difference(self):self.reject_local(lambda p:p['environment'].update(LD_PRELOAD='other'))
    def test_no_old_reference_recapture(self):self.reject_ncu(lambda p:p.update(new_reference_report=True))
    def test_no_metric_query_recapture(self):self.reject_ncu(lambda p:p.update(new_metric_query=True))
    def test_no_missing_metric(self):self.reject_ncu(lambda p:p['metrics'].pop())
    def test_no_C2_hardware(self):self.reject_ncu(lambda p:p.update(C1_primary=False))
    def test_no_unbounded_replay(self):self.reject_ncu(lambda p:p['diagnostic_cases']['packed']['meta'].update(formal_batches=100))
    def test_warmup_count(self):self.reject_ncu(lambda p:p['diagnostic_cases']['packed']['meta'].update(warm_batches=49))
    def test_warmup_RAW(self):self.reject_ncu(lambda p:p['diagnostic_cases']['packed']['meta'].update(warm_RAW_seconds=1.99))
    def test_complete_original_consumer(self):self.reject_ncu(lambda p:p['diagnostic_cases']['packed']['meta'].update(output_bytes=19660800))
    def test_no_broad_NVTX(self):self.reject_ncu(lambda p:p['targets'][0]['selector'].update(nvtx_filter='ConcatDiagnostic/'))
    def test_no_wrong_function(self):self.reject_ncu(lambda p:p['targets'][0]['selector'].update(expected_kernel='other'))
    def test_actual_same_function_wrong_layer_rejected(self):
        source=read(R/'REUSED_REFERENCE.json')['map_record'];row=copy.deepcopy(source)
        selector=self.ncu['targets'][0]['selector'];row['kernel_name']=selector['expected_kernel']
        self.assertEqual(counter.select([row],selector),row)
        row['nvtx_layer']=row['nvtx_layer'].replace('model.0','model.3')
        with self.assertRaises(ValueError):counter.select([row],selector)
    def test_diagnostic_file_interface_regression(self):
        identity=self.local['identity'];diag=read(R/'s2d_diagnostic/summary.json')
        for label in ['reference','packed']:
            f=R/'s2d_diagnostic'/label
            self.assertTrue(f.is_file());self.assertEqual(f.stat().st_size,39321600)
            self.assertEqual(read(R/'s2d_diagnostic'/(label+'.stdout')),diag['cases'][label]['meta'])
            self.assertEqual(local.fp.sha256(f),identity['output_sha256'])
    def test_profile_layer_payload_identity(self):
        a=[{'Name':'layer','TacticValue':'first'}];b=copy.deepcopy(a);b[0]['TacticValue']='second'
        self.assertNotEqual(local.layers_identity(a),local.layers_identity(b))
    def test_full_FP32_neighborhood_boundary(self):
        for case in read(R/'s2d_diagnostic/summary.json')['cases'].values():
            self.assertEqual(case['meta']['io'][0]['logical_shape'],[4,3,640,640])
            self.assertEqual(case['meta']['io'][0]['dtype'],0)
            self.assertEqual(case['meta']['io'][1]['logical_shape'],[4,384,160,160])
    def test_launchers_use_out_file_and_redirect_stdout(self):
        for name in counter.NAMES:
            text=(R/'ncu_launchers'/(name+'.sh')).read_text()
            self.assertIn('"$pass/out.bin" --diagnostic > "$pass/stdout.json"',text)
            self.assertIn(self.ncu['LD_PRELOAD'],text)

if __name__=='__main__':unittest.main()
