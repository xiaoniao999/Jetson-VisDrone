"""Owned TTY/SSH/rsync fixtures exercise the actual full launcher without GPU."""
from pathlib import Path
import errno,hashlib,json,os,pty,select,shutil,subprocess,tempfile,time,unittest
P=Path(__file__).resolve().parents[1]
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()

class Launcher(unittest.TestCase):
    def fixture(self,tmp,mutate=False,quality=True):
        p=Path(tmp)/'project with spaces';d=p/'outputs/study';f=d/'full_model'
        (f/'measurement_callers').mkdir(parents=True);(p/'.venv/bin').mkdir(parents=True)
        (p/'.venv/bin/python').symlink_to(P/'.venv/bin/python')
        shutil.copy2(P/'tools/m2_fusion/full_launcher.sh',d/'run_full.sh')
        old=json.loads((P/'outputs/modelopt_m4_20261030_v1/full_model/quality_gate.json').read_text())
        assets=dict(old['runtime_extension_assets']);assets['/home/zhang/Jetson-VisDrone/outputs/fixture/libm2.so']='cd'*32;preload=':'.join(assets)
        engines={label:dict(sha256=str(i)*64)for i,label in enumerate(['m16_linear_l5','m2_fused_l5'],1)}
        gate=dict(scope='native_m2_fused_full_val_and_context_smoke',image_count=548,
            runtime_extension_assets=assets,LD_PRELOAD=preload,models={label:{'enqueue':dict(
                quality_pass=quality,input_checks_pass=True,engine_sha256=v['sha256'],
                context_checks={str(c):dict(pass_check=True)for c in [1,2]})}for label,v in engines.items()})
        for name,value in [('quality_gate.json',gate),('engine_manifest.json',engines),('runtime_extensions.json',dict(LD_PRELOAD=preload))]:
            (f/name).write_text(json.dumps(value))
        auditor=f/'measurement_callers/modelopt_m2_full_study.py'
        auditor.write_text("from pathlib import Path\nimport os,sys\nif os.environ.get('M16_TEST_AUDIT_FAIL')=='1':sys.exit(19)\nr=Path(sys.argv[sys.argv.index('--result')+1]);assert(r/'review/TACTIC_RAW_DATA_AUDITED.txt').exists()\no=Path(sys.argv[sys.argv.index('--output')+1]);o.mkdir(exist_ok=False);(o/'summary.json').write_text('{\"status\":\"fixture_ok\"}\\n')\n")
        files=[f/n for n in ['quality_gate.json','engine_manifest.json','runtime_extensions.json']]+[auditor]
        (f/'READY_FOR_TERMINAL.json').write_text(json.dumps(dict(host_files={str(x.relative_to(p)):sha(x)for x in files})))
        bindir=p/'owned stubs';bindir.mkdir();trace=p/'trace.jsonl'
        common="#!/usr/bin/python3\nimport os,sys,json\nfrom pathlib import Path\nwith open(os.environ['M16_TEST_TRACE'],'a')as s:s.write(json.dumps(dict(tool=Path(sys.argv[0]).name,argv=sys.argv[1:]))+'\\n')\n"
        ssh=common+"sys.exit(int(os.environ.get('M16_TEST_SSH_STATUS','0')))\n"
        rsync=common+"if os.environ.get('M16_TEST_PULL_FAIL')=='1':sys.exit(23)\nd=Path(sys.argv[-1]);d.mkdir(parents=True,exist_ok=True)\nif os.environ.get('M16_TEST_SSH_STATUS','0')=='0':\n r=d/'review';r.mkdir();(r/'TACTIC_RAW_DATA_AUDITED.txt').write_text('fixture only,no GPU\\n');(r/'summary.json').write_text('{\"status\":\"fixture_ok\"}\\n')\n"
        for n,text in [('ssh',ssh),('rsync',rsync)]:
            script=bindir/n;script.write_text(text);script.chmod(0o755)
        env=dict(os.environ,PATH=str(bindir)+':'+os.environ['PATH'],M16_TEST_TRACE=str(trace))
        if mutate:(f/'quality_gate.json').write_text('{}')
        return d,env,trace,preload

    def execute(self,d,env,extra=None):
        master,slave=pty.openpty();process=subprocess.Popen(['bash',str(d/'run_full.sh')]+(extra or[]),stdin=slave,stdout=slave,stderr=slave,env=env);os.close(slave)
        text=b'';deadline=time.monotonic()+15
        try:
            while time.monotonic()<deadline:
                ready,_,_=select.select([master],[],[],.05)
                if ready:
                    try:part=os.read(master,65536)
                    except OSError as e:
                        if e.errno==errno.EIO:break
                        raise
                    if not part:break
                    text+=part
                elif process.poll()is not None:break
            return process.wait(timeout=3),text.decode(errors='replace')
        finally:
            if process.poll()is None:process.kill();process.wait()
            os.close(master)

    def test_TTY_launch_pull_audit(self):
        with tempfile.TemporaryDirectory()as tmp:
            d,env,trace,preload=self.fixture(tmp);code,text=self.execute(d,env);self.assertEqual(code,0,text)
            rows=[json.loads(x)for x in trace.read_text().splitlines()];self.assertEqual([x['tool']for x in rows],['ssh','rsync'])
            remote=rows[0]['argv'][-1];self.assertIn("export LD_PRELOAD='"+preload+"'",remote)
            self.assertEqual(remote.count('sudo -v'),1);self.assertLess(remote.index('--preflight-only'),remote.index('sudo -v'));self.assertLess(remote.index('sudo -v'),remote.index('python3 -u'))
            self.assertNotIn('candidate_counters',remote);self.assertNotIn('ncu_plan',remote)
            self.assertEqual((d/'formal_pull/review/summary.json').read_bytes(),(d/'full_host_review/summary.json').read_bytes())
    def test_SSH_failure_attempts_pull_preserves_status(self):
        with tempfile.TemporaryDirectory()as tmp:
            d,env,trace,_=self.fixture(tmp);env['M16_TEST_SSH_STATUS']='17';code,text=self.execute(d,env);self.assertEqual(code,17,text)
            self.assertEqual([json.loads(x)['tool']for x in trace.read_text().splitlines()],['ssh','rsync']);self.assertFalse((d/'full_host_review').exists())
    def test_input_tamper_stops_before_network(self):
        with tempfile.TemporaryDirectory()as tmp:
            d,env,trace,_=self.fixture(tmp,mutate=True);code,text=self.execute(d,env);self.assertNotEqual(code,0);self.assertIn('AssertionError',text);self.assertFalse(trace.exists())
    def test_quality_failure_stops_even_with_matching_hash(self):
        with tempfile.TemporaryDirectory()as tmp:
            d,env,trace,_=self.fixture(tmp,quality=False);code,text=self.execute(d,env);self.assertNotEqual(code,0);self.assertFalse(trace.exists())
    def test_pull_failure_not_claimed_as_success(self):
        with tempfile.TemporaryDirectory()as tmp:
            d,env,_,_=self.fixture(tmp);env['M16_TEST_PULL_FAIL']='1';code,text=self.execute(d,env);self.assertEqual(code,1,text);self.assertIn('Retrieval incomplete',text);self.assertFalse((d/'full_host_review').exists())
    def test_failed_audit_preserves_raw(self):
        with tempfile.TemporaryDirectory()as tmp:
            d,env,_,_=self.fixture(tmp);env['M16_TEST_AUDIT_FAIL']='1';code,text=self.execute(d,env);self.assertEqual(code,1,text);self.assertIn('Audit incomplete',text);self.assertTrue((d/'formal_pull/review/summary.json').exists())
    def test_unknown_option_stops_before_network(self):
        with tempfile.TemporaryDirectory()as tmp:
            d,env,trace,_=self.fixture(tmp);code,_=self.execute(d,env,['--unknown']);self.assertEqual(code,2);self.assertFalse(trace.exists())

if __name__=='__main__':unittest.main()
