from pathlib import Path
import copy,json,os,subprocess,sys,tempfile,unittest
P=Path(__file__).resolve().parents[1];sys.path.insert(0,str(P/'tools'))
import modelopt_p3_dw_resume as resume
import modelopt_p3_dw_evidence as original
R=P/'outputs/modelopt_p3_dw_20261030_v1'
class ActualMappingRegression(unittest.TestCase):
    def setUp(self):self.p=json.loads((R/'counter_resume_v1/ncu_plan.json').read_text())
    def test_actual425map_and_three_bindings(self):
        resume.validate(self.p);self.assertEqual([self.p['actual_bindings'][n]['id'] for n in resume.NAMES],['287','286','288'])
    def test_original_guard_failure_reproduced_not_hidden(self):
        old=json.loads((R/'ncu_plan.json').read_text())
        with self.assertRaises(ValueError):original.mapped_target(self.p['source_map_records'],old['targets'][0])
        with self.assertRaises(ValueError):original.mapped_target(self.p['source_map_records'],old['targets'][1])
    def test_missing_helper_rejected(self):
        records=[v for v in self.p['source_map_records'] if v['id']!='286']
        with self.assertRaises(ValueError):resume.bindings(records,self.p)
    def test_duplicate_main_rejected(self):
        row=self.p['actual_bindings']['native_depthwise_main']
        with self.assertRaises(ValueError):resume.bindings(self.p['source_map_records']+[row],self.p)
    def test_different_myelin_alias_rejected(self):
        rows=copy.deepcopy(self.p['source_map_records']);rows[288]['nvtx_domains'][-1]['ranges']=['other']
        with self.assertRaises(ValueError):resume.bindings(rows,self.p)
    def test_reuse_map_cannot_be_changed_to_recapture(self):
        self.p['new_mapping']=True
        with self.assertRaises(ValueError):resume.validate(self.p)
    def test_full_scope_and_metric_set(self):
        for key,val in [('original_full_scope_Conv_count',1),('candidate_selected',True),('new_Profile_or_build_or_val_or_capacity',True)]:
            p=copy.deepcopy(self.p);p[key]=val
            with self.assertRaises(ValueError):resume.validate(p)
        self.p['metrics'].pop()
        with self.assertRaises(ValueError):resume.validate(self.p)
    def test_targets_are_each_one_exact_function(self):
        for spec in self.p['targets']:
            cmd=original.command(self.p,Path(self.p['study_on_board']),spec['id'],self.p['metrics'],self.p['actual_bindings'][spec['id']],spec)
            self.assertEqual(cmd[cmd.index('--launch-count')+1],'1');self.assertEqual(cmd[cmd.index('--nvtx-include')+1],spec['nvtx_filter'])
        self.assertEqual(self.p['targets'][-1]['nvtx_filter'],'myelin-exec@__myl_CastMulTanhMulAddMulCast_myl312_0/')
    def test_real_shell_all_resume_launchers(self):
        with tempfile.TemporaryDirectory(prefix='P3 resume ') as tmp:
            root=Path(tmp);stub=root/'caller';stub.write_text('#!/usr/bin/env python3\nimport os,json,sys\njson.dump(dict(argv=sys.argv[1:],preload=os.environ.get("LD_PRELOAD")),sys.stdout)\n');stub.chmod(0o755)
            p=copy.deepcopy(self.p);p.update(study_on_board=str(root),runner=str(stub),LD_PRELOAD='libc.so.6');p['engine']['path']='unchanged engine';p['diagnostic_case']['input_directory']='unchanged input'
            for n in resume.NAMES:
                script=root/(n+'.sh');script.write_text(original.launcher(p,n));subprocess.run(['bash',str(script)],capture_output=True,text=True,check=True)
                f=next((root/'evidence_measurement'/n/'passes').glob('pass.*/stdout.json'));x=json.loads(f.read_text());self.assertEqual(x['preload'],'libc.so.6');self.assertEqual(x['argv'][:2],['unchanged engine','unchanged input']);self.assertEqual(x['argv'][-1],'--diagnostic')
    def test_source_success_raw_audit(self):
        x=resume.audit_source(R/'evidence_failed_qualified');self.assertEqual(x['raw_files'],30);self.assertEqual(x['mapping_actions'],425)
if __name__=='__main__':unittest.main(verbosity=2)
