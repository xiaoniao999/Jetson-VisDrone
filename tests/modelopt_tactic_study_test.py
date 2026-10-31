#!/usr/bin/env python3
"""Guard one-factor/quality qualification and kernel-counter attribution."""
import sys,unittest,tempfile,csv,copy,json
from unittest.mock import patch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from modelopt_tactic_study import validate_plan,parse_counter_csv,TIMING
from modelopt_tactic_collect import own_case_runner,verified_target,capture_ncu,mapping_rows
from modelopt_counter_retry import first_payload_gate

def plan():
    models={n:{'enqueue':dict(quality_pass=True,input_checks_pass=True,engine_sha256=str(level)*64,context_checks={str(c):{'pass_check':True} for c in [1,2]})} for n,level in [('control_l3',3),('builder_l5',5)]}
    configs=[dict(label=n,contexts=c,batch=4,launch='enqueue',quality_pass=True) for c in [1,2] for n in ['control_l3','builder_l5']]
    return dict(scope='native_builder_level3_level5_not_video',timing_policy=TIMING,configurations=configs,rounds=[dict(x,id=str(i)) for i,x in enumerate(configs+list(reversed(configs)))],minimum_batches=400,minimum_duration_ms=10000,warmup_ms=2000,quality_gate={'models':models},engines={n:dict(builder_level=l,tiling_level=0,batch=4,sha256=str(l)*64,onnx_sha256='a'*64) for n,l in [('control_l3',3),('builder_l5',5)]},diagnostic_quality_failed_allowed=True)

class TacticStudyTests(unittest.TestCase):
    def test_first_failed_capture_cannot_start_remaining_budget(self):
        with tempfile.TemporaryDirectory() as d,patch('modelopt_counter_retry.counter_audit') as audit:
            with self.assertRaisesRegex(ValueError,'did not finish'):
                first_payload_gate(Path(d),{}, {'first':{'status':'capture_failed'}},'first')
            audit.assert_not_called()
    def test_first_export_with_missing_metrics_fails_gate(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);case=root/'ncu/first';case.mkdir(parents=True)
            cmd=['--clock-control','none','--cache-control','none','--replay-mode','application','--app-replay-mode','strict','--profile-from-start','off','--launch-count','1']
            (case/'command.json').write_text(json.dumps(cmd))
            (case/'metrics.csv').write_text('"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"\n"0","kernel","gpu__time_duration.sum","ns","1234"\n')
            p=dict(counter_cases=[dict(id='first')],counter_metrics=['gpu__time_duration.sum','sm__throughput.avg.pct_of_peak_sustained_elapsed'])
            with self.assertRaisesRegex(ValueError,'Missing requested metric'):
                first_payload_gate(root,p,{'first':{'status':'exported'}},'first')
    def test_first_gate_requires_audited_payload_before_continuing(self):
        with tempfile.TemporaryDirectory() as d,patch('modelopt_counter_retry.counter_audit',return_value={'first':{'status':'counter_payload_audited'}}) as audit:
            first_payload_gate(Path(d),{}, {'first':{'status':'exported'}},'first')
            audit.assert_called_once()
    def test_malformed_rich_NVTX_CSV_cannot_shift_counter_columns(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'bad.csv'
            p.write_text('"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"\n"0","kernel","gpu__time_duration.sum","ns","1234","unexpected"\n')
            with self.assertRaisesRegex(ValueError,'Malformed'):parse_counter_csv(p,['gpu__time_duration.sum'])
            with self.assertRaisesRegex(ValueError,'Malformed'):mapping_rows(p)
    def test_canonical_API_CSV_preserves_kernel_names_with_commas_and_quotes(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'canonical.csv';name='layer/templated_kernel("x,y", int, float)'
            with p.open('w',newline='') as f:
                w=csv.writer(f,quoting=csv.QUOTE_ALL);w.writerow(['ID','Kernel Name','Metric Name','Metric Unit','Metric Value']);w.writerow(['0',name,'gpu__time_duration.sum','ns','1234'])
            self.assertEqual(mapping_rows(p)['0']['Kernel Name'],name)
            self.assertEqual(parse_counter_csv(p,['gpu__time_duration.sum'])['kernel_name'],name)
    def test_shell_launcher_tracks_only_the_real_runner(self):
        with tempfile.TemporaryDirectory() as temp:
            spec=dict(id='mapping',label='control_l3',target='mapping',mapping_only=True,launcher='map.sh')
            with patch('modelopt_tactic_collect.monitored',side_effect=RuntimeError('Offline; no processes launched')),patch('modelopt_tactic_collect.cleanup_case',return_value=[]):
                result=capture_ncu(Path(temp),Path('/study'),spec,Path('/qualified/optimization_runner'),Path('/tool/ncu'),[])
            c=result['command']
            self.assertEqual(c[c.index('--target-processes')+1],'all')
            self.assertEqual(c[c.index('--target-processes-filter')+1],'optimization_runner')
            self.assertEqual(c[c.index('--replay-mode')+1],'application')
            self.assertEqual(c[c.index('--clock-control')+1],'none')
            self.assertEqual(result['status'],'capture_failed')
    def test_unbalanced_matrix_rejected(self):
        p=plan();validate_plan(p);p['rounds'][-1]=p['rounds'][0]
        with self.assertRaises(ValueError):validate_plan(p)
    def test_extra_tiling_or_builder_factor_rejected(self):
        for field,value in [('tiling_level',1),('builder_level',4)]:
            p=plan();p['engines']['builder_l5'][field]=value
            with self.assertRaises(ValueError):validate_plan(p)
    def test_failed_candidate_requires_explicit_diagnostic_label(self):
        p=plan();p['quality_gate']['models']['builder_l5']['enqueue']['quality_pass']=False
        with self.assertRaises(ValueError):validate_plan(p)
        for x in p['rounds']:
            if x['label']=='builder_l5':x['quality_pass']=False
        validate_plan(p);p['diagnostic_quality_failed_allowed']=False
        with self.assertRaises(ValueError):validate_plan(p)
    def test_failed_control_cannot_qualify_as_diagnostic(self):
        p=plan();p['quality_gate']['models']['control_l3']['enqueue']['quality_pass']=False
        for x in p['rounds']:
            if x['label']=='control_l3':x['quality_pass']=False
        with self.assertRaises(ValueError):validate_plan(p)
    def test_engine_hash_cannot_reuse_other_quality(self):
        p=plan();p['engines']['builder_l5']['sha256']='0'*64
        with self.assertRaises(ValueError):validate_plan(p)
    def test_quantized_graph_change_cannot_claim_builder_only(self):
        p=plan();p['engines']['builder_l5']['onnx_sha256']='b'*64
        with self.assertRaises(ValueError):validate_plan(p)
    def parse(self,extra=None):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'metrics.csv';rows=[['0','kernel','gpu__time_duration.sum','nsecond','1234'],['0','kernel','sm__throughput.avg.pct_of_peak_sustained_elapsed','%','101.2']]
            if extra:extra(rows)
            with p.open('w') as f:
                w=csv.writer(f,quoting=csv.QUOTE_ALL);w.writerow(['ID','Kernel Name','Metric Name','Metric Unit','Metric Value']);w.writerows(rows)
            return parse_counter_csv(p,['gpu__time_duration.sum','sm__throughput.avg.pct_of_peak_sustained_elapsed'])
    def test_counter_above_peak_is_retained_without_clamping(self):
        r=self.parse();self.assertEqual(r['metrics']['sm__throughput.avg.pct_of_peak_sustained_elapsed']['value'],101.2);self.assertEqual(len(r['percentage_over_100_observations']),1)
    def test_missing_NA_or_nonfinite_is_rejected(self):
        for value in ['N/A','nan','inf','-1']:
            with self.assertRaises(ValueError):self.parse(lambda r:r[0].__setitem__(4,value))
        with self.assertRaises(ValueError):self.parse(lambda r:r.pop())
    def test_multiple_kernel_results_cannot_be_merged(self):
        with self.assertRaises(ValueError):self.parse(lambda r:r[0].__setitem__(0,'1'))
        with self.assertRaises(ValueError):self.parse(lambda r:r.append(r[0]))
    def test_cleanup_does_not_match_other_sessions_or_path_escape(self):
        runner=Path('/tmp/known_runner');case=Path('/tmp/study/ncu/case1')
        self.assertTrue(own_case_runner([str(runner),'engine',str(case/'passes/pass.A/session')],runner,case))
        for binary,out in [('/tmp/other_runner',case/'passes/pass.A/session'),(str(runner),case.parent/'case2/passes/session'),(str(runner),case/'passes/../outside/session')]:
            self.assertFalse(own_case_runner([binary,'engine',str(out)],runner,case))
    def test_mapping_cannot_substitute_other_layer_with_same_kernel(self):
        spec=dict(expected_nvtx_substring='model.2.cv2.conv.weight',target='conv')
        raw={'0':{'Kernel Name':'same_xmma'},'1':{'Kernel Name':'same_xmma'}};nvtx={'0':{'Kernel Name':'model.1.conv.weight'},'1':{'Kernel Name':'model.2.cv2.conv.weight + fused'}}
        v=verified_target(spec,raw,nvtx);self.assertEqual(v['mapping_result_id'],'1')
        with self.assertRaises(ValueError):verified_target(spec,{'0':raw['0']},{'0':nvtx['0']})
    def test_copy_target_checks_real_kernel_despite_cast_alias(self):
        spec=dict(required_kernel_substring='ncqhw4ToNc32hw32',target='input_copy')
        raw={'0':{'Kernel Name':'nchwToNcqhw4'},'1':{'Kernel Name':'cuInt8::ncqhw4ToNc32hw32(...)'}};nvtx={i:{'Kernel Name':'images_cast_to_fp16'} for i in raw}
        v=verified_target(spec,raw,nvtx);self.assertEqual(v['mapping_result_id'],'1');self.assertIn('images_cast_to_fp16',v['nvtx_include']);self.assertIn('ncqhw4ToNc32hw32',v['kernel_filter'])

if __name__=='__main__':unittest.main(verbosity=2)
