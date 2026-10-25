"""SSH stdin regression and host orchestration simulation. No network/GPU work."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

PROJECT = Path(__file__).resolve().parents[1]


class FullRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / 'tools').mkdir()
        self.script = self.root / 'tools/run_trt_quality_full.sh'
        shutil.copyfile(PROJECT / 'tools/run_trt_quality_full.sh', self.script)
        self.binary_dir = self.root / 'bin'
        self.binary_dir.mkdir()
        ssh = self.binary_dir / 'ssh'
        ssh.write_text('''#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
with Path(os.environ['CALL_LOG']).open('a') as stream:
    stream.write(json.dumps(['ssh', *sys.argv[1:]])+'\\n')
if '-n' not in sys.argv[1:]:
    sys.stdin.read()  # Reproduce SSH consuming the parent's remaining script.
command=sys.argv[-1]
if '-M' in sys.argv and os.environ.get('MASTER_FAIL')=='1':
    print('Connection closed by fixture port 22', file=sys.stderr)
    sys.exit(255)
if 'set -eu' in command and os.environ.get('REMOTE_EXISTS')=='1':
    print('STOP: full output already exists', file=sys.stderr)
    sys.exit(3)
if 'set -eu' in command and os.environ.get('REMOTE_PARTIAL')=='1':
    print('STOP: existing incomplete output requires inspection', file=sys.stderr)
    sys.exit(3)
if '/val_full' in command and '--smoke-gate' in command and os.environ.get('VAL_COMPLETE')=='1':
    assert "if test '1' = 1" in command
    print('SKIP: val full export already complete')
elif '--smoke-gate' in command:
    print('MOCK EXPORT STARTED')
print('MOCK SSH completed; not a real Jetson run')
''')
        ssh.chmod(0o755)
        rsync = self.binary_dir / 'rsync'
        rsync.write_text('''#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
with Path(os.environ['CALL_LOG']).open('a') as stream:
    stream.write(json.dumps(['rsync', *sys.argv[1:]])+'\\n')
print('MOCK rsync completed')
''')
        rsync.chmod(0o755)
        self.calls = self.root / 'calls.jsonl'
        self.env = dict(os.environ, PATH=str(self.binary_dir)+os.pathsep+os.environ['PATH'],
                        PYTHON=sys.executable, CALL_LOG=str(self.calls), JETSON_PROJECT_DIR='/tmp/board-project')
        for split in ('val', 'test-dev'):
            directory = self.root / 'outputs/test-batch/scores' / f'{split}_smoke'
            directory.mkdir(parents=True)
            (directory / 'SMOKE_COMPLETE.txt').write_text('PASS: unit-test smoke fixture\n')
            (directory / 'smoke_gate.json').write_text(json.dumps(dict(
                version=1, scope='smoke_subset', input_comparison_passed=True, image_count=8)))

    def run_script(self, resume=False, **kwargs):
        arguments=['bash', str(self.script)] + (['--resume'] if resume else []) + ['fixture@board', 'test-batch']
        return subprocess.run(arguments,
                              env=self.env, text=True, capture_output=True, **kwargs)

    def test_all_stages_execute_without_consuming_the_parent_heredoc(self):
        command=f'bash "{self.script}" fixture@board test-batch\nprintf "PARENT_AFTER_RUNNER\\n"\n'
        run=subprocess.run(['bash'], input=command, env=self.env, text=True, capture_output=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn('PARENT_AFTER_RUNNER', run.stdout)
        for number in range(1,5):self.assertIn(f'[{number}/4]',run.stdout)
        calls=[json.loads(line) for line in self.calls.read_text().splitlines()]
        ssh=[c for c in calls if c[0]=='ssh']
        copies=[c for c in calls if c[0]=='rsync']
        self.assertEqual(len(ssh),5)
        self.assertEqual(len(copies),2)
        self.assertTrue(all('-n' in c for c in ssh))
        exports=[c for c in ssh if '--smoke-gate' in c[-1]]
        self.assertIn('val_full',exports[0][-1])
        self.assertIn('test-dev_full',exports[1][-1])
        self.assertTrue(all('--limit' not in c[-1] for c in exports))
        self.assertTrue(all(not any('ssh -n' in arg for arg in c) for c in copies))
        self.assertEqual(sum('-M' in c for c in ssh),1)
        master=next(c for c in ssh if '-M' in c)
        socket=master[master.index('-S')+1]
        self.assertTrue(all(socket in c for c in ssh))
        self.assertTrue(all(any(socket in arg for arg in c) for c in copies))

    def test_reuse_images_from_fp32_batch_without_changing_jobs_or_outputs(self):
        self.env['JETSON_QUALITY_IMAGES_BATCH'] = 'old-fp32'
        run = self.run_script()
        self.assertEqual(run.returncode, 0, run.stderr)
        calls = [json.loads(line) for line in self.calls.read_text().splitlines()]
        commands = [c[-1] for c in calls if c[0] == 'ssh' and '--smoke-gate' in c[-1]]
        self.assertEqual(len(commands), 2)
        for split, command in zip(('val', 'test-dev'), commands):
            self.assertIn(f"--images 'outputs/old-fp32/images/{split}'", command)
            self.assertIn(f"--job 'outputs/test-batch/jobs/{split}/job.json'", command)
            self.assertIn(f"--output 'outputs/test-batch/exports/{split}_full'", command)

    def test_missing_smoke_fails_with_a_visible_message_before_ssh(self):
        (self.root/'outputs/test-batch/scores/val_smoke/SMOKE_COMPLETE.txt').unlink()
        run=self.run_script()
        self.assertNotEqual(run.returncode,0)
        self.assertIn('Missing completed smoke score',run.stderr)
        self.assertIn('ERROR: stopped at line',run.stderr)
        self.assertFalse(self.calls.exists())

    def test_existing_remote_outputs_stop_before_copy_or_inference(self):
        self.env['REMOTE_EXISTS']='1'
        run=self.run_script()
        self.assertEqual(run.returncode,3)
        self.assertIn('full output already exists',run.stderr)
        calls=[json.loads(line) for line in self.calls.read_text().splitlines()]
        self.assertEqual(len(calls),3)  # master, preflight, master cleanup

    def test_resume_skips_completed_val_and_starts_test_dev(self):
        self.env['VAL_COMPLETE']='1'
        run=self.run_script(resume=True)
        self.assertEqual(run.returncode,0,run.stderr)
        self.assertIn('SKIP: val full export already complete',run.stdout)
        self.assertEqual(run.stdout.count('MOCK EXPORT STARTED'),1)
        self.assertIn('both full raw exports completed',run.stdout)

    def test_resume_preserves_an_incomplete_directory(self):
        self.env['REMOTE_PARTIAL']='1'
        run=self.run_script(resume=True)
        self.assertEqual(run.returncode,3)
        self.assertIn('incomplete output requires inspection',run.stderr)
        calls=[json.loads(line) for line in self.calls.read_text().splitlines()]
        self.assertFalse(any(c[0]=='rsync' for c in calls))

    def test_connection_failure_stops_before_upload_or_inference(self):
        self.env['MASTER_FAIL']='1'
        run=self.run_script(resume=True)
        self.assertEqual(run.returncode,255)
        self.assertIn('Connection closed',run.stderr)
        calls=[json.loads(line) for line in self.calls.read_text().splitlines()]
        self.assertFalse(any(c[0]=='rsync' or '--smoke-gate' in c[-1] for c in calls))

    def test_invalid_host_and_batch_are_rejected(self):
        for host,batch in (('-bad','test-batch'),('fixture@board','../escape'),('fixture@board','x;true')):
            run=subprocess.run(['bash',str(self.script),host,batch],env=self.env,text=True,capture_output=True)
            self.assertEqual(run.returncode,2)
        self.assertFalse(self.calls.exists())


if __name__=='__main__':
    unittest.main()
