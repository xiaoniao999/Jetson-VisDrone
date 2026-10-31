"""Owned TTY/SSH stubs verify the two-stage launcher without network or GPU."""
from pathlib import Path
import hashlib,json,os,shutil,sys,tempfile,unittest
P=Path(__file__).resolve().parents[1];sys.path.insert(0,str(P/'tests'))
from modelopt_m2_full_launcher_test import Launcher as Prior
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
class Launcher(unittest.TestCase):
    execute=Prior.execute
    def fixture(self,tmp,quality=True,tamper=False):
        d,env,trace,_=Prior.fixture(self,tmp,quality=quality)
        p=d.parents[1];f=d/'full_model';l=d/'local_v1';(l/'callers').mkdir(parents=True)
        shutil.copy2(P/'tools/m19_fusion/final_launcher.sh',d/'run_full.sh')
        old=json.loads((f/'quality_gate.json').read_text());base=dict(old['runtime_extension_assets'])
        assets=dict(base);assets['/home/zhang/Jetson-VisDrone/outputs/fixture/libm6.so']='ef'*32;assets['/home/zhang/Jetson-VisDrone/outputs/fixture/libm13.so']='ab'*32
        assets['/home/zhang/Jetson-VisDrone/outputs/fixture/libm19.so']='ef'*32
        assert len(assets)==11
        engines={n:dict(sha256=str(i)*64)for i,n in enumerate(['m613_fused_l5','m19_fused_l5'],1)}
        gate=dict(scope='native_m19_fused_full_val_and_context_smoke',image_count=548,runtime_extension_assets=assets,LD_PRELOAD=':'.join(assets),models={n:{'enqueue':dict(quality_pass=quality,input_checks_pass=True,engine_sha256=v['sha256'],context_checks={str(c):dict(pass_check=True)for c in [1,2]})}for n,v in engines.items()})
        for modes in gate['models'].values():modes['graph']=dict(modes['enqueue'],full548_bitexact_to_enqueue=True)
        for name,value in [('quality_gate.json',gate),('engine_manifest.json',engines),('runtime_extensions.json',dict(LD_PRELOAD=gate['LD_PRELOAD']))]:(f/name).write_text(json.dumps(value))
        audit=(f/'measurement_callers/modelopt_m2_full_study.py').read_text()
        full=f/'measurement_callers/modelopt_m19_full_study.py';full.write_text(audit)
        local=l/'callers/modelopt_m19_local.py';local.write_text(audit.replace('TACTIC_RAW_DATA_AUDITED','LOCAL_RAW_AUDITED'))
        local_assets=dict(assets)
        identity=dict(LD_PRELOAD=':'.join(local_assets),libraries={str(i):dict(path=n,sha256=h)for i,(n,h)in enumerate(local_assets.items())})
        (l/'measurement_identity.json').write_text(json.dumps(identity))
        for directory,files,ready in [(f,[f/'quality_gate.json',f/'engine_manifest.json',f/'runtime_extensions.json',full],'READY_FOR_TERMINAL.json'),(l,[l/'measurement_identity.json',local],'LOCAL_READY.json')]:
            (directory/ready).write_text(json.dumps(dict(host_files={str(x.relative_to(p)):sha(x)for x in files})))
        stub=p/'owned stubs/rsync'
        s=stub.read_text().replace("r/'TACTIC_RAW_DATA_AUDITED.txt'","r/('LOCAL_RAW_AUDITED.txt' if 'local_measurement' in str(d) else 'TACTIC_RAW_DATA_AUDITED.txt')")
        stub.write_text(s)
        if tamper:(l/'measurement_identity.json').write_text('{}')
        return d,l,env,trace,gate['LD_PRELOAD'],identity['LD_PRELOAD']
    def test_TTY_orders_two_preflights_one_auth_and_both_collections(self):
        with tempfile.TemporaryDirectory()as tmp:
            d,l,e,t,full,local=self.fixture(tmp);code,text=self.execute(d,e);self.assertEqual(code,0,text)
            rows=[json.loads(x)for x in t.read_text().splitlines()];self.assertEqual([x['tool']for x in rows],['ssh','rsync','rsync'])
            remote=rows[0]['argv'][-1];self.assertEqual(remote.count('sudo -v'),1);self.assertEqual(remote.count('--preflight-only'),2)
            self.assertLess(remote.rindex('--preflight-only'),remote.index('sudo -v'))
            self.assertLess(remote.index('sudo -v'),remote.index('python3 -u'))
            runs=[line for line in remote.splitlines()if line.startswith('python3 -u')]
            self.assertEqual(len(runs),2);self.assertIn('modelopt_m19_local.py',runs[0]);self.assertIn('modelopt_m19_full_study.py',runs[1])
            self.assertIn("export LD_PRELOAD='"+local+"'",remote);self.assertIn("export LD_PRELOAD='"+full+"'",remote)
            self.assertEqual((l/'host_local_review/summary.json').read_bytes(),(l/'pulled/local_measurement/review/summary.json').read_bytes())
            self.assertEqual((d/'full_host_review/summary.json').read_bytes(),(d/'formal_pull/review/summary.json').read_bytes())
    def test_tampered_local_asset_stops_before_network(self):
        with tempfile.TemporaryDirectory()as tmp:
            d,l,e,t,_,_=self.fixture(tmp,tamper=True);code,text=self.execute(d,e);self.assertNotEqual(code,0);self.assertFalse(t.exists())
    def test_failed_full_quality_stops_before_network(self):
        with tempfile.TemporaryDirectory()as tmp:
            d,l,e,t,_,_=self.fixture(tmp,quality=False);code,text=self.execute(d,e);self.assertNotEqual(code,0);self.assertFalse(t.exists())
    def test_SSH_failure_still_attempts_both_pulls(self):
        with tempfile.TemporaryDirectory()as tmp:
            d,l,e,t,_,_=self.fixture(tmp);e['M16_TEST_SSH_STATUS']='17';code,text=self.execute(d,e);self.assertEqual(code,17,text)
            self.assertEqual([json.loads(x)['tool']for x in t.read_text().splitlines()],['ssh','rsync','rsync'])
    def test_pull_failure_not_reported_as_success(self):
        with tempfile.TemporaryDirectory()as tmp:
            d,l,e,t,_,_=self.fixture(tmp);e['M16_TEST_PULL_FAIL']='1';code,text=self.execute(d,e);self.assertEqual(code,1,text);self.assertIn('Retrieval incomplete',text)
    def test_audit_failure_preserves_both_raw_records(self):
        with tempfile.TemporaryDirectory()as tmp:
            d,l,e,t,_,_=self.fixture(tmp);e['M16_TEST_AUDIT_FAIL']='1';code,text=self.execute(d,e);self.assertEqual(code,1,text)
            self.assertTrue((l/'pulled/local_measurement/review/summary.json').exists());self.assertTrue((d/'formal_pull/review/summary.json').exists())
    def test_graph_parity_failure_stops_before_network(self):
        with tempfile.TemporaryDirectory()as tmp:
            d,l,e,t,_,_=self.fixture(tmp);f=d/'full_model';gate=json.loads((f/'quality_gate.json').read_text());gate['models']['m19_fused_l5']['graph']['full548_bitexact_to_enqueue']=False
            (f/'quality_gate.json').write_text(json.dumps(gate));ready=json.loads((f/'READY_FOR_TERMINAL.json').read_text());ready['host_files'][str((f/'quality_gate.json').relative_to(d.parents[1]))]=sha(f/'quality_gate.json');(f/'READY_FOR_TERMINAL.json').write_text(json.dumps(ready))
            code,text=self.execute(d,e);self.assertNotEqual(code,0);self.assertFalse(t.exists())
    def test_host_preflight_makes_no_network_call(self):
        with tempfile.TemporaryDirectory()as tmp:
            d,l,e,t,_,_=self.fixture(tmp);code,text=self.execute(d,e,['--preflight-only']);self.assertEqual(code,0,text);self.assertFalse(t.exists())
    def test_unknown_option_stops_before_network(self):
        with tempfile.TemporaryDirectory()as tmp:
            d,l,e,t,_,_=self.fixture(tmp);code,text=self.execute(d,e,['--unknown']);self.assertEqual(code,2);self.assertFalse(t.exists())
if __name__=='__main__':unittest.main()
