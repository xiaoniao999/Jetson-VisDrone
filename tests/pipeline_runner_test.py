"""Fake SSH orchestration only; no board access, package installation or GPU work."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import unittest

import trt_quality_full_runner_test as shared


class RunnerTests(unittest.TestCase):
    def setUp(self):
        fixture=shared.FullRunnerTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.root,self.env,self.calls=fixture.root,fixture.env,fixture.calls
        self.script=self.root/'tools/run_pipeline_benchmark.sh'
        shutil.copy2(shared.PROJECT/'tools/run_pipeline_benchmark.sh',self.script)
        self.assets=self.root/'assets'
        for name in ('models/yolo26x-visdrone/best.pt','code/VisDrone-dataset-python-toolkit/scripts/inference.py'):
            path=self.assets/name
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text('explicit fake source/weight fixture')
        (self.root/'outputs/pipeline_assets/workload').mkdir(parents=True)
        python=self.root/'bin/host-python'
        python.write_text('#!/bin/sh\necho "MOCK host preparation/audit"\n')
        python.chmod(0o755)
        self.env.update(VISDRONE_ASSETS=str(self.assets),PYTHON=str(python))
        ssh=self.root/'bin/ssh'
        ssh.write_text(ssh.read_text().replace("if '-n' not in sys.argv[1:]:", "if '-n' not in sys.argv[1:] and '-t' not in sys.argv[1:]:"))

    def invoke(self,args,interactive=False):
        command=['bash',str(self.script),*args,'fixture@board','pipeline-test']
        if interactive:
            master,slave=os.openpty()
            try:return subprocess.run(command,stdin=slave,env=self.env,text=True,capture_output=True)
            finally:os.close(master);os.close(slave)
        return subprocess.run(command,env=self.env,text=True,capture_output=True)

    def records(self):return [json.loads(line) for line in self.calls.read_text().splitlines()]

    def test_default_only_checks_and_reuses_one_connection(self):
        result=subprocess.run(['bash'],input=f'bash "{self.script}" fixture@board pipeline-test\necho PARENT_ALIVE\n',env=self.env,text=True,capture_output=True)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn('PARENT_ALIVE',result.stdout)
        self.assertIn('no inference benchmark started',result.stdout)
        records=self.records()
        ssh=[r for r in records if r[0]=='ssh']
        self.assertEqual(sum('-M' in r for r in ssh),1)
        self.assertTrue(all('-n' in r for r in ssh))
        for record in ssh:
            if 'set -eu' in record[-1]:
                self.assertEqual(subprocess.run(['bash','-n'],input=record[-1],text=True,capture_output=True).returncode,0)
        self.assertTrue(any("tools/pipeline_benchmark.py 'check'" in r[-1] for r in ssh))
        self.assertFalse(any("tools/pipeline_benchmark.py 'run'" in r[-1] for r in ssh))
        self.assertTrue(all(not any('ssh -n' in a for a in r) for r in records if r[0]=='rsync'))

    def test_run_forwards_terminal_for_sudo_and_pulls_for_host_audit(self):
        result=self.invoke(['--run'],interactive=True)
        self.assertEqual(result.returncode,0,result.stderr)
        run=next(r for r in self.records() if r[0]=='ssh' and "tools/pipeline_benchmark.py 'run'" in r[-1])
        self.assertIn('-t',run)
        self.assertNotIn('-n',run)  # Remote sudo needs forwarded terminal input.
        self.assertIn('--output outputs/pipeline-test',run[-1])
        self.assertIn('MOCK host preparation/audit',result.stdout)

    def test_noninteractive_run_is_refused_before_network(self):
        result=self.invoke(['--run'])
        self.assertEqual(result.returncode,2)
        self.assertIn('interactive terminal',result.stderr)
        self.assertFalse(self.calls.exists())

    def test_fp16_requires_full_quality_gate_before_network(self):
        result=self.invoke(['--check','--with-fp16'])
        self.assertNotEqual(result.returncode,0)
        self.assertIn('Complete FP16 full-quality',result.stderr)
        self.assertFalse(self.calls.exists())


if __name__=='__main__':unittest.main()
