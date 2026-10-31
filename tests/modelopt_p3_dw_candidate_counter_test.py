from pathlib import Path
import copy,hashlib,json,os,subprocess,sys,tempfile,unittest
P=Path(__file__).resolve().parents[1];sys.path.insert(0,str(P/'tools'));sys.path.insert(0,str(P/'tests'))
import modelopt_p3_dw_candidate_counters as cc
import modelopt_p3_dw_launcher_test as launcher_helpers
R=P/'outputs/modelopt_p3_dw_20261030_v1';D=R/'counter_candidate_v1';sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
class CandidateCounters(unittest.TestCase):
    def setUp(self):self.p=json.loads((D/'ncu_plan.json').read_text())
    def test_actual_prepared_plan(self):cc.validate(self.p)
    def reject(self,change):
        change(self.p)
        with self.assertRaises(ValueError):cc.validate(self.p)
    def test_only_failed_candidate(self):self.reject(lambda p:p.update(candidate_local_screen_failed=False))
    def test_no_reference_recapture(self):self.reject(lambda p:p.update(new_reference_capture=True))
    def test_no_new_variant(self):self.reject(lambda p:p.update(new_optimization_variant=True))
    def test_original_full_scope(self):self.reject(lambda p:p.update(original_semantic_Conv_count=1))
    def test_full_metric_payload(self):self.reject(lambda p:p['metrics'].pop())
    def test_bounded_replay(self):self.reject(lambda p:p['diagnostic_cases']['packed']['meta'].update(formal_batches=100))
    def test_three_output_protocol(self):self.reject(lambda p:p['diagnostic_cases']['packed']['output_sha256'].pop('neck'))
    def test_exact_actual_binding(self):
        a=dict(id='2',nvtx_layer='P3DepthwiseSiLUFusionPlugin',kernel_name='visdrone_p3_dw::depthwiseSilu8x8C32(args)',nvtx_domains=[dict(ranges=['P3Diagnostic'])]);self.assertEqual(cc.actual_binding([a]),a)
        with self.assertRaises(ValueError):cc.actual_binding([a,a])
        with self.assertRaises(ValueError):cc.actual_binding([dict(a,nvtx_layer='P3DepthwiseSiLUFusionPlugin-extra')])
        with self.assertRaises(ValueError):cc.actual_binding([dict(a,nvtx_domains=[])])
    def test_real_commands_import_and_bounds(self):
        for mapping in [True,False]:
            cmd=cc.command(Path(self.p['binary']),Path(self.p['runner']),Path('/owned/launcher'),Path('/owned/output'),self.p['metrics'],mapping,None if mapping else 'actual function')
            self.assertEqual(cmd[cmd.index('--launch-count')+1],'64' if mapping else '1');self.assertEqual(cmd[cmd.index('--import-sass')+1],'off' if mapping else 'on');self.assertEqual(cmd[cmd.index('--nvtx-include')+1],'P3Diagnostic/');self.assertEqual(cmd[cmd.index('--profile-from-start')+1],'on')
    def test_actual_qualified_three_outputs(self):
        q=json.loads((D/'DIAGNOSTIC_COMPLETE.json').read_text());self.assertEqual(q['case'],self.p['diagnostic_cases']['packed']);self.assertEqual(q['case']['meta']['output_bytes'],8140800)
        for n,h in q['case']['output_sha256'].items():self.assertEqual(sha(D/'diagnostic_qualified'/('out.'+n+'.bin')),h)
    def test_real_shell_replay_prefix_with_spaces(self):
        with tempfile.TemporaryDirectory(prefix='counter launch ') as tmp:
            root=Path(tmp);checker=root/'owned caller';checker.write_text('#!/usr/bin/python3\nfrom pathlib import Path\nimport json,sys\np=Path(sys.argv[3])\nfor n in ["cls","reg","neck"]:Path(str(p)+"."+n+".bin").write_bytes(n.encode())\njson.dump(dict(diagnostic=True,formal_batches=1,warm_batches=50,warm_RAW_seconds=2.1),sys.stdout)\n');checker.chmod(0o755)
            p=copy.deepcopy(self.p);p.update(study_on_board=str(root),runner=str(checker),LD_PRELOAD='libc.so.6');p['diagnostic_cases']['packed'].update(engine='engine path',input_directory='input path');script=root/'run.sh';script.write_text(cc.launcher(p,'candidate_hardware'));subprocess.run(['bash',str(script)],check=True,capture_output=True,text=True)
            expected={n:hashlib.sha256(n.encode()).hexdigest() for n in ['cls','reg','neck']};replays=cc.pc.replay_audit(root/'measurement/candidate_hardware',expected);self.assertEqual(len(replays),1)
    def test_actual_host_preflight(self):
        q=subprocess.run(['bash',str(D/'run_counters.sh'),'--preflight-only'],capture_output=True,text=True,timeout=20);(D/'logs/actual_host_preflight.stdout').write_text(q.stdout);(D/'logs/actual_host_preflight.stderr').write_text(q.stderr);self.assertEqual(q.returncode,0,q.stderr);x=json.loads(q.stdout);self.assertEqual(x['identity_source'],'ncu_plan.json');self.assertTrue(x['no_ssh'] and x['no_sudo'] and x['no_collection'])
    def test_complete_TTY_wrapper_with_owned_network_stubs(self):
        with tempfile.TemporaryDirectory(prefix='counter TTY ') as tmp:
            p=Path(tmp)/'project spaces';d=p/'outputs/study/counter_candidate_v1';(d/'callers').mkdir(parents=True);(p/'.venv/bin').mkdir(parents=True);(p/'.venv/bin/python').symlink_to(P/'.venv/bin/python');shutil=__import__('shutil');shutil.copy2(D/'run_counters.sh',d/'run_counters.sh');(d/'ncu_plan.json').write_text(json.dumps(self.p))
            validator=str(P/'tools/modelopt_p3_dw_candidate_counters.py')
            proxy=f'''import importlib.util,sys
from pathlib import Path
spec=importlib.util.spec_from_file_location("owned_real_validator",{validator!r});m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);validate=m.validate
if __name__=="__main__":
    raw=Path(sys.argv[sys.argv.index("--result")+1]);assert(raw/"review/COUNTER_RAW_AUDITED.txt").exists()
    out=Path(sys.argv[sys.argv.index("--output")+1]);out.mkdir();(out/"summary.json").write_text('{{"status":"counter_fixture"}}\\n')
'''
            f=d/'callers/modelopt_p3_dw_candidate_counters.py';f.write_text(proxy)
            files=[d/'run_counters.sh',d/'ncu_plan.json',f];(d/'COUNTERS_READY.json').write_text(json.dumps(dict(host_files={str(f.relative_to(p)):sha(f) for f in files})))
            bindir=p/'stubs';bindir.mkdir();trace=p/'trace.jsonl'
            ssh='#!/usr/bin/python3\nimport os,json,sys\nwith open(os.environ["P3_COUNTER_TEST_TRACE"],"a")as f:f.write(json.dumps(dict(tool="ssh",argv=sys.argv[1:]))+"\\n")\n'
            rsync='''#!/usr/bin/python3
from pathlib import Path
import json,os,sys
with open(os.environ['P3_COUNTER_TEST_TRACE'],'a')as f:f.write(json.dumps(dict(tool='rsync',argv=sys.argv[1:]))+'\\n')
r=Path(sys.argv[-1])/'measurement/review';r.mkdir(parents=True);(r/'COUNTER_RAW_AUDITED.txt').write_text('fixture only\\n');(r/'summary.json').write_text('{"status":"counter_fixture"}\\n')
'''
            for n,source in [('ssh',ssh),('rsync',rsync)]:f=bindir/n;f.write_text(source);f.chmod(0o755)
            env=dict(os.environ,PATH=str(bindir)+':'+os.environ['PATH'],PYTHONPATH=str(P/'tools'),P3_COUNTER_TEST_TRACE=str(trace))
            harness=launcher_helpers.LauncherRegression(methodName='test_unknown_option_stops_before_network');# Reuse qualified PTY execution helper only.
            original=d/'run_local_repaired.sh';original.symlink_to(d/'run_counters.sh');code,text=harness.execute(d,env);self.assertEqual(code,0,text);events=[json.loads(x)for x in trace.read_text().splitlines()];self.assertEqual([x['tool']for x in events],['ssh','rsync']);remote=events[0]['argv'][-1];self.assertIn('modelopt_p3_dw_candidate_counters.py',remote);self.assertEqual(remote.count('sudo -v'),1);self.assertIn('counter_session.log',remote);self.assertTrue((d/'logs/counter_retrieve.log').exists());self.assertTrue((d/'host_counter_review/summary.json').exists())
if __name__=='__main__':unittest.main(verbosity=2)
