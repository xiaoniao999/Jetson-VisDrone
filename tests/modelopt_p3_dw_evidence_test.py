"""Regression guards for full-Engine targeted evidence and generic (non-IMMA) SASS."""
from pathlib import Path
import copy,csv,io,json,os,subprocess,sys,tempfile,unittest
P=Path(__file__).resolve().parents[1];sys.path.insert(0,str(P/'tools'))
import modelopt_p3_dw_evidence as evidence
R=P/'outputs/modelopt_p3_dw_20261030_v1'

class EvidenceGuards(unittest.TestCase):
    def setUp(self):self.p=json.loads((R/'ncu_plan.json').read_text())
    def test_actual_qualified_plan(self):evidence.validate_plan(self.p)
    def test_bounded_commands(self):
        cmd=evidence.command(self.p,Path(self.p['study_on_board']),'map_reference',['gpu__time_duration.sum'])
        self.assertEqual(cmd[cmd.index('--launch-count')+1],'1024')
        self.assertEqual(cmd[cmd.index('--profile-from-start')+1],'off')
        row=dict(kernel_name='actual function(int*)');s=self.p['targets'][1]
        cmd=evidence.command(self.p,Path(self.p['study_on_board']),'native_silu',self.p['metrics'],row,s)
        self.assertEqual(cmd[cmd.index('--launch-count')+1],'1');self.assertEqual(cmd[cmd.index('--import-sass')+1],'on')
        self.assertEqual(cmd[cmd.index('--kernel-name')+1],r'regex:^actual\ function\(int\*\)$')
    def reject(self,change):
        change(self.p)
        with self.assertRaises(ValueError):evidence.validate_plan(self.p)
    def test_no_candidate(self):self.reject(lambda p:p.update(candidate_selected=True))
    def test_fixed_reference(self):self.reject(lambda p:p['engine'].update(sha256='0'*64))
    def test_no_truncated_metric_set(self):self.reject(lambda p:p['metrics'].pop())
    def test_no_unbounded_batches(self):self.reject(lambda p:p['diagnostic_case']['meta'].update(formal_batches=100))
    def test_no_rank4_output_assumption(self):self.reject(lambda p:p['diagnostic_case']['meta'].update(output_bytes=19660800))
    def test_full_scope_not_shrunk(self):self.reject(lambda p:p.update(original_full_scope_Conv_count=1))
    def test_no_broad_target_filter(self):self.reject(lambda p:p['targets'][1].update(nvtx_filter='ConcatDiagnostic/'))
    def test_mapping_exact_layer_not_same_function(self):
        s=self.p['targets'][1];row=dict(nvtx_layer=s['layer_name'],kernel_name='actual',nvtx_domains=[dict(ranges=['ConcatDiagnostic'])])
        self.assertEqual(evidence.mapped_target([row,dict(row,nvtx_layer='other_layer')],s),row)
        with self.assertRaises(ValueError):evidence.mapped_target([row,row],s)
        with self.assertRaises(ValueError):evidence.mapped_target([dict(row,nvtx_layer='other_layer')],s)
    def test_wrong_layer_same_function_rejected(self):
        s=self.p['targets'][1];m=dict(nvtx_layer=s['layer_name'],kernel_name='actual',nvtx_domains=[dict(ranges=['ConcatDiagnostic'])])
        with self.assertRaises(ValueError):evidence.target_identity(dict(m,nvtx_layer='another SiLU'),m,s)
    def test_actual_non_tensor_SASS(self):
        f=P/'outputs/modelopt_fp16_layout_20261029_v1/pulled/counter_measurement_repaired_v1/packed_copy_schedule/sass.stdout'
        text=f.read_text();kernel=next(csv.reader(io.StringIO(text)))[1];a=evidence.parse_sass(text,kernel)
        self.assertGreater(a['recognized_static_instructions'],16)
        self.assertFalse(any(k.startswith('IMMA') for k in a['static_opcode_counts']))
    def test_SASS_gap_and_wrong_function_rejected(self):
        w=io.StringIO();out=csv.writer(w);out.writerow(['Kernel Name','k'])
        for i in range(8):out.writerow([hex(i*16),'EXIT;' if i==7 else 'NOP;'])
        text=w.getvalue();self.assertEqual(evidence.parse_sass(text,'k')['recognized_static_instructions'],8)
        with self.assertRaises(ValueError):evidence.parse_sass(text,'wrong')
        with self.assertRaises(ValueError):evidence.parse_sass(text.replace('0x30,','0x38,'),'k')
    def test_executable_launcher_env_and_argv(self):
        # Real shell execution catches the historical PRELOAD replacement bug;
        # paths with spaces also prove that this is shell quoting, not JSON quoting.
        with tempfile.TemporaryDirectory(prefix='p3 dw launcher ') as tmp:
            root=Path(tmp);stub=root/'owned caller';stub.write_text('#!/usr/bin/env python3\nimport os,json,sys\njson.dump(dict(argv=sys.argv[1:],preload=os.environ.get("LD_PRELOAD")),sys.stdout)\n');stub.chmod(0o755)
            p=copy.deepcopy(self.p);p.update(study_on_board=str(root),runner=str(stub),LD_PRELOAD='libc.so.6:libc.so.6');p['engine']['path']='engine with spaces';p['diagnostic_case']['input_directory']='input with spaces'
            for name in ['map_reference','native_depthwise','native_silu']:
                f=root/(name+'.sh');f.write_text(evidence.launcher(p,name));subprocess.run(['bash',str(f)],check=True,capture_output=True,text=True)
                files=list((root/'evidence_measurement'/name/'passes').glob('pass.*/stdout.json'));self.assertEqual(len(files),1)
                x=json.loads(files[0].read_text());self.assertEqual(x['preload'],p['LD_PRELOAD']);self.assertEqual(x['argv'][:2],['engine with spaces','input with spaces']);self.assertEqual(x['argv'][3],'--diagnostic');self.assertTrue(x['argv'][2].endswith('/out.bin'))
    def test_current_graph_and_RAW_caller_qualification(self):
        native=json.loads((R/'native_reference/COMPLETE.json').read_text());fix=json.loads((R/'FIXTURES.json').read_text())
        for i in range(2):self.assertEqual(native['results']['real'+str(i)]['output_sha256'],fix['cases'][i]['output_sha256']['out'])
        self.assertTrue(json.loads((R/'OFFLINE_SCOPE.json').read_text())['graph_byteexact_prior_P3_layout_candidate'])

if __name__=='__main__':unittest.main(verbosity=2)
