"""Full TTY launch/retrieve/audit with owned stubs; no real SSH or GPU."""
from pathlib import Path
import errno
import hashlib
import json
import os
import pty
import select
import shutil
import subprocess
import tempfile
import time
import unittest

P=Path(__file__).resolve().parents[1]
S=P/'outputs/modelopt_m4_20261030_v1'
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()


class Launcher(unittest.TestCase):
    def fixture(self,tmp):
        p=Path(tmp)/'project with spaces';r=p/'outputs/study';r.mkdir(parents=True)
        (p/'.venv/bin').mkdir(parents=True);(p/'.venv/bin/python').symlink_to(P/'.venv/bin/python')
        shutil.copy2(S/'run_full_repaired.sh',r/'run_full_repaired.sh')
        names=['formal_recovery_v1/quality_gate.json','formal_recovery_v1/engine_manifest.json','formal_recovery_v1/runtime_extensions.json','candidate_counters_v1/ncu_plan.json']
        for name in names:
            dest=r/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(S/name,dest)
        hashes={str((r/name).relative_to(p)):sha(r/name) for name in names}
        for name in ['formal_recovery_v1/READY_FOR_TERMINAL.json','candidate_counters_v1/COUNTERS_READY.json']:
            (r/name).write_text(json.dumps(dict(host_files=hashes)))
        audit="""from pathlib import Path
import json,os,sys
if os.environ.get('M4_FULL_AUDIT_FAIL')=='1':sys.exit(19)
raw=Path(sys.argv[sys.argv.index('--result')+1]);assert (raw/'review/summary.json').exists()
out=Path(sys.argv[sys.argv.index('--output')+1]);out.mkdir(exist_ok=False)
(out/'summary.json').write_text('{"status":"owned_fixture_only"}\\n')
"""
        for name in ['formal_recovery_v1/measurement_callers/modelopt_m4_full_study.py','candidate_counters_v1/callers/modelopt_m4_candidate_counters.py']:
            f=r/name;f.parent.mkdir(parents=True,exist_ok=True);f.write_text(audit)
        bindir=p/'owned stubs';bindir.mkdir();trace=p/'trace.jsonl'
        ssh="""#!/usr/bin/python3
import json,os,sys
with open(os.environ['M4_FULL_TRACE'],'a') as f:f.write(json.dumps(dict(tool='ssh',argv=sys.argv[1:]))+'\\n')
sys.exit(int(os.environ.get('M4_FULL_SSH_STATUS','0')))
"""
        rsync="""#!/usr/bin/python3
from pathlib import Path
import json,os,sys
with open(os.environ['M4_FULL_TRACE'],'a') as f:f.write(json.dumps(dict(tool='rsync',argv=sys.argv[1:]))+'\\n')
if os.environ.get('M4_FULL_PULL_FAIL')=='1':sys.exit(23)
dest=Path(sys.argv[-1]);dest.mkdir(parents=True,exist_ok=True)
if os.environ.get('M4_FULL_SSH_STATUS','0')=='0':
    counter=dest.parent.name=='candidate_counters_v1'
    if counter and os.environ.get('M4_FULL_COUNTER_PARTIAL')=='1':sys.exit(0)
    review=dest/('evidence_measurement/review' if counter else 'review');review.mkdir(parents=True)
    (review/('COUNTER_RAW_AUDITED.txt' if counter else 'TACTIC_RAW_DATA_AUDITED.txt')).write_text('Owned fixture only;noGPU\\n')
    (review/'summary.json').write_text('{"status":"owned_fixture_only"}\\n')
"""
        for name,source in [('ssh',ssh),('rsync',rsync)]:
            f=bindir/name;f.write_text(source);f.chmod(0o755)
        return r,dict(os.environ,PATH=str(bindir)+':'+os.environ['PATH'],M4_FULL_TRACE=str(trace)),trace

    def execute(self,r,env,args=None):
        master,slave=pty.openpty();p=subprocess.Popen(['bash',str(r/'run_full_repaired.sh'),*(args or [])],stdin=slave,stdout=slave,stderr=slave,env=env);os.close(slave)
        output=[];end=time.monotonic()+20
        try:
            while time.monotonic()<end:
                ready,_,_=select.select([master],[],[],.1)
                if ready:
                    try:b=os.read(master,65536)
                    except OSError as e:
                        if e.errno==errno.EIO:break
                        raise
                    if not b:break
                    output.append(b)
                elif p.poll() is not None:break
            else:p.kill();self.fail('Owned launcher stub timeout')
            return p.wait(timeout=5),b''.join(output).decode(errors='replace')
        finally:os.close(master)

    def case(self,setting=None,args=None,mutate=False):
        tmp=tempfile.TemporaryDirectory(prefix='m4 full launcher ');self.addCleanup(tmp.cleanup)
        r,env,trace=self.fixture(tmp.name)
        if setting:env.update(setting)
        if mutate:(r/'formal_recovery_v1/quality_gate.json').write_text('{}')
        code,text=self.execute(r,env,args);return r,trace,code,text

    def test_success_formal_then_hardware_and_both_audits(self):
        r,trace,code,text=self.case();self.assertEqual(code,0,text)
        events=[json.loads(x) for x in trace.read_text().splitlines()];self.assertEqual([x['tool'] for x in events],['ssh','rsync','rsync'])
        remote=events[0]['argv'][-1];self.assertEqual(remote.count('sudo -v'),1)
        self.assertLess(remote.index('--preflight-only'),remote.index('sudo -v'))
        a=remote.index('python3 -u');self.assertLess(remote.index('modelopt_m4_full_study.py',a),remote.index('modelopt_m4_candidate_counters.py',a))
        self.assertTrue((r/'formal_recovery_v1/host_review/summary.json').exists());self.assertTrue((r/'candidate_counters_v1/host_review/summary.json').exists())

    def test_changed_host_evidence_stops_before_network(self):
        _,trace,code,_=self.case(mutate=True);self.assertNotEqual(code,0);self.assertFalse(trace.exists())

    def test_unknown_option_stops_before_network(self):
        _,trace,code,_=self.case(args=['--unknown']);self.assertEqual(code,2);self.assertFalse(trace.exists())

    def test_SSH_failure_preserved_with_retrieval(self):
        _,trace,code,text=self.case({'M4_FULL_SSH_STATUS':'17'});self.assertEqual(code,17,text)
        self.assertEqual([json.loads(x)['tool'] for x in trace.read_text().splitlines()],['ssh','rsync','rsync'])

    def test_failed_first_pull_stops_second_pull(self):
        _,trace,code,text=self.case({'M4_FULL_PULL_FAIL':'1'});self.assertEqual(code,1,text)
        self.assertIn('Retrieval incomplete',text);self.assertEqual([json.loads(x)['tool'] for x in trace.read_text().splitlines()],['ssh','rsync'])

    def test_failed_audit_never_claims_success(self):
        r,_,code,text=self.case({'M4_FULL_AUDIT_FAIL':'1'});self.assertEqual(code,1,text)
        self.assertIn('Audit incomplete',text);self.assertTrue((r/'formal_recovery_v1/pulled/review/summary.json').exists())

    def test_partial_hardware_retains_successful_formal_audit(self):
        r,_,code,text=self.case({'M4_FULL_COUNTER_PARTIAL':'1'});self.assertEqual(code,1,text)
        self.assertTrue((r/'formal_recovery_v1/host_review/summary.json').exists());self.assertFalse((r/'candidate_counters_v1/host_review').exists())


if __name__=='__main__':unittest.main()
