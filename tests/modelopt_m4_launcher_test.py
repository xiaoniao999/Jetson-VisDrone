"""Actual model4 host checks and full TTY shell with owned network stubs."""
from pathlib import Path
import errno, hashlib, json, os, pty, select, shutil, subprocess, tempfile, time, unittest
P = Path(__file__).resolve().parents[1]
D = P / 'outputs/modelopt_m4_20261030_v1/local_linear_v1'
sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()

class LauncherRegression(unittest.TestCase):

    def fixture(self, tmp, mutate=False):
        p = Path(tmp) / 'project with spaces'
        d = p / 'outputs/study/local_linear_v1'
        (d / 'callers').mkdir(parents=True)
        (p / '.venv/bin').mkdir(parents=True)
        (p / '.venv/bin/python').symlink_to(P / '.venv/bin/python')
        shutil.copy2(D / 'run_local.sh', d / 'run_local.sh')
        identity = json.loads((D / 'measurement_identity.json').read_text())
        plan = json.loads((D / 'local_plan.json').read_text())
        (d / 'measurement_identity.json').write_text(json.dumps(identity))
        (d / 'local_plan.json').write_text(json.dumps(plan))
        audit = 'from pathlib import Path\nimport os,sys\ndef validate_plan(plan):\n    assert plan[\'scope\']==\'native_m4_original19Conv_four_residual_C1_not_full_model_video\'\nif __name__!=\'__main__\':\n    pass\nelse:\n    if os.environ.get(\'P3_LAUNCHER_TEST_AUDIT_FAIL\')==\'1\':sys.exit(19)\n    raw=Path(sys.argv[sys.argv.index(\'--result\')+1]);assert (raw/\'review/LOCAL_RAW_AUDITED.txt\').exists()\n    out=Path(sys.argv[sys.argv.index(\'--output\')+1]);out.mkdir(exist_ok=False);(out/\'summary.json\').write_text(\'{"status":"fixture_ok"}\\n\')\n'
        (d / 'callers/modelopt_m4_local.py').write_text(audit)
        inputs = [d / 'measurement_identity.json', d / 'local_plan.json', d / 'callers/modelopt_m4_local.py']
        (d / 'LOCAL_READY.json').write_text(json.dumps(dict(scope='native_m4_original19Conv_four_residual_C1_not_full_model_video', hardware_reports=0, host_files={str(f.relative_to(p)): sha(f) for f in inputs})))
        bindir = p / 'owned stubs'
        bindir.mkdir()
        trace = p / 'trace.jsonl'
        ssh = "#!/usr/bin/python3\nimport json,os,sys\nwith open(os.environ['P3_LAUNCHER_TEST_TRACE'],'a') as f:f.write(json.dumps(dict(tool='ssh',argv=sys.argv[1:]))+'\\n')\nsys.exit(int(os.environ.get('P3_LAUNCHER_TEST_SSH_STATUS','0')))\n"
        rsync = '#!/usr/bin/python3\nfrom pathlib import Path\nimport json,os,sys\nwith open(os.environ[\'P3_LAUNCHER_TEST_TRACE\'],\'a\') as f:f.write(json.dumps(dict(tool=\'rsync\',argv=sys.argv[1:]))+\'\\n\')\nif os.environ.get(\'P3_LAUNCHER_TEST_PULL_FAIL\')==\'1\':sys.exit(23)\ndest=Path(sys.argv[-1]);dest.mkdir(parents=True,exist_ok=True)\nif os.environ.get(\'P3_LAUNCHER_TEST_SSH_STATUS\',\'0\')==\'0\':\n    review=dest/\'local_measurement/review\';review.mkdir(parents=True);(review/\'LOCAL_RAW_AUDITED.txt\').write_text(\'fixture only,no GPU\\n\');(review/\'summary.json\').write_text(\'{"status":"fixture_ok"}\\n\')\n'
        for name, source in [('ssh', ssh), ('rsync', rsync)]:
            f = bindir / name
            f.write_text(source)
            f.chmod(493)
        env = dict(os.environ, PATH=str(bindir) + ':' + os.environ['PATH'], P3_LAUNCHER_TEST_TRACE=str(trace))
        if mutate:
            (d / 'measurement_identity.json').write_text('{}')
        return (p, d, env, trace)

    def execute(self, d, env, extra=None):
        master, slave = pty.openpty()
        process = subprocess.Popen(['bash', str(d / 'run_local.sh')] + (extra or []), stdin=slave, stdout=slave, stderr=slave, env=env)
        os.close(slave)
        data = []
        deadline = time.monotonic() + 20
        try:
            while time.monotonic() < deadline:
                ready, _, _ = select.select([master], [], [], 0.1)
                if ready:
                    try:
                        b = os.read(master, 65536)
                    except OSError as e:
                        if e.errno == errno.EIO:
                            break
                        raise
                    if not b:
                        break
                    data.append(b)
                elif process.poll() is not None:
                    break
            else:
                process.kill()
                self.fail('Owned stub launcher timeout')
            return (process.wait(timeout=5), b''.join(data).decode(errors='replace'))
        finally:
            os.close(master)

    def test_complete_TTY_launch_pull_audit_success(self):
        with tempfile.TemporaryDirectory(prefix='P3 launcher ') as tmp:
            p, d, env, trace = self.fixture(tmp)
            code, text = self.execute(d, env)
            self.assertEqual(code, 0, text)
            events = [json.loads(x) for x in trace.read_text().splitlines()]
            self.assertEqual([x['tool'] for x in events], ['ssh', 'rsync'])
            remote = events[0]['argv'][-1]
            identity = json.loads((d / 'measurement_identity.json').read_text())
            self.assertIn("export LD_PRELOAD='" + identity['LD_PRELOAD'] + "'", remote)
            self.assertIn("test ! -e '", remote)
            self.assertEqual(remote.count('sudo -v'), 1)
            self.assertLess(remote.index('--preflight-only'), remote.index('sudo -v'))
            self.assertLess(remote.index('sudo -v'), remote.index('python3 -u'))
            self.assertNotIn('ncu_plan', remote)
            self.assertTrue((d / 'logs/local_retrieve.log').exists())
            self.assertEqual((d / 'host_local_review/summary.json').read_bytes(), (d / 'pulled/local_measurement/review/summary.json').read_bytes())

    def test_SSH_failure_preserved_and_retrieval_attempted(self):
        with tempfile.TemporaryDirectory(prefix='P3 launcher ') as tmp:
            _, d, env, trace = self.fixture(tmp)
            env['P3_LAUNCHER_TEST_SSH_STATUS'] = '17'
            code, text = self.execute(d, env)
            self.assertEqual(code, 17, text)
            self.assertEqual([json.loads(x)['tool'] for x in trace.read_text().splitlines()], ['ssh', 'rsync'])
            self.assertFalse((d / 'host_local_review').exists())

    def test_changed_host_input_stops_before_SSH(self):
        with tempfile.TemporaryDirectory(prefix='P3 launcher ') as tmp:
            _, d, env, trace = self.fixture(tmp, True)
            code, text = self.execute(d, env)
            self.assertNotEqual(code, 0)
            self.assertIn('AssertionError', text)
            self.assertFalse(trace.exists())

    def test_failed_pull_does_not_claim_success(self):
        with tempfile.TemporaryDirectory(prefix='P3 launcher ') as tmp:
            _, d, env, _ = self.fixture(tmp)
            env['P3_LAUNCHER_TEST_PULL_FAIL'] = '1'
            code, text = self.execute(d, env)
            self.assertEqual(code, 1, text)
            self.assertIn('Retrieval incomplete', text)
            self.assertFalse((d / 'host_local_review').exists())

    def test_failed_audit_preserves_raw_and_reports_failure(self):
        with tempfile.TemporaryDirectory(prefix='P3 launcher ') as tmp:
            _, d, env, _ = self.fixture(tmp)
            env['P3_LAUNCHER_TEST_AUDIT_FAIL'] = '1'
            code, text = self.execute(d, env)
            self.assertEqual(code, 1, text)
            self.assertIn('Host audit incomplete', text)
            self.assertTrue((d / 'pulled/local_measurement/review/summary.json').exists())

    def test_unknown_option_stops_before_network(self):
        with tempfile.TemporaryDirectory(prefix='P3 launcher ') as tmp:
            _, d, env, trace = self.fixture(tmp)
            code, _ = self.execute(d, env, ['--unknown'])
            self.assertEqual(code, 2)
            self.assertFalse(trace.exists())
if __name__ == '__main__':
    unittest.main(verbosity=2)
