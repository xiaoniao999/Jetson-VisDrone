from pathlib import Path
import copy,hashlib,json,os,subprocess,sys,tempfile,unittest
P=Path(__file__).resolve().parents[1];sys.path.insert(0,str(P/'tools'));sys.path.insert(0,str(P/'tests'))
import modelopt_m4_evidence as me
import modelopt_p3_dw_launcher_test as launcher_helpers
D=P/'outputs/modelopt_m4_20261030_v1';sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
class Model4Evidence(unittest.TestCase):
 def setUp(self):self.p=json.loads((D/'ncu_plan.json').read_text());self.source=json.loads((D/'SOURCE_MAP_AUDIT.json').read_text())
 def reject(self,change):
  change(self.p)
  with self.assertRaises(ValueError):me.validate(self.p)
 def test_prepared_plan_and_exact_actual425_bindings(self):me.validate(self.p);self.assertEqual(me.bindings(self.p,self.source),self.p['actual_bindings'])
 def test_no_new_mapping(self):self.reject(lambda p:p.update(new_mapping=True))
 def test_no_candidate(self):self.reject(lambda p:p.update(candidate_selected=True))
 def test_full19_scope_not16_only(self):self.reject(lambda p:p.update(fixed_neighborhood_Conv_count=16))
 def test_original_model4_Conv16_not15_group(self):self.reject(lambda p:p.update(model4_original_Conv_count=15))
 def test_current_full_Engine(self):self.reject(lambda p:p['engine'].update(sha256='wrong'))
 def test_complete38_payload(self):self.reject(lambda p:p['metrics'].pop())
 def test_one_batch_replay_bound(self):self.reject(lambda p:p['diagnostic_case']['meta'].update(formal_batches=100))
 def test_first_payload_guard(self):self.reject(lambda p:p['protocol'].update(first_payload_gate_before_next=False))
 def test_copy_filter_rejects_other_same_function_layers(self):
  spec=self.p['targets'][0];same=[v for v in self.source['records']if v['kernel_name']==spec['expected_kernel']];self.assertGreater(len(same),1);self.assertEqual(sum(me.matches_filter(v,spec['nvtx_filter'])for v in same),1);self.assertNotIn('/',spec['nvtx_filter'][:-1])
 def test_Myelin_wrong_domain_and_wrong_function_rejected(self):
  row=self.p['actual_bindings']['native_silu_add96'];idx=next(i for i,v in enumerate(self.source['records'])if v['id']==row['id']);self.source['records'][idx]['nvtx_domains']=[v for v in row['nvtx_domains']if v['name']!='myelin-exec']
  with self.assertRaises(ValueError):me.bindings(self.p,self.source)
  self.source=json.loads((D/'SOURCE_MAP_AUDIT.json').read_text());self.source['records'][idx]['kernel_name']='wrong'
  with self.assertRaises(ValueError):me.bindings(self.p,self.source)
 def test_actual_commands_are_bounded_and_profiler_gated(self):
  for spec in self.p['targets']:
   cmd=me.common.command(self.p,Path(self.p['study_on_board']),spec['id'],self.p['metrics'],self.p['actual_bindings'][spec['id']],spec)
   for flag,value in [('--launch-count','1'),('--profile-from-start','off'),('--import-sass','on'),('--clock-control','none'),('--cache-control','none'),('--nvtx-include',spec['nvtx_filter'])]:self.assertEqual(cmd[cmd.index(flag)+1],value)
 def test_existing_qualified_caller_and_source_serialization(self):
  q=json.loads((D/'NATIVE_COMPLETE.json').read_text());self.assertEqual(q['results']['diagnostic']['meta'],self.p['diagnostic_case']['meta']);self.assertEqual(q['engine_sha256'],me.ENGINE)
  with tempfile.TemporaryDirectory()as tmp:
   f=Path(tmp)/'source.json';me.fp.write_json(f,self.source);self.assertEqual(sha(f),self.p['source_map_audit_sha256'])
 def test_original_graph_nodes_and_weights_restored_exactly(self):
  import onnx
  from modelopt_concat import rename_ports
  scope=json.loads((D/'OFFLINE_SCOPE.json').read_text());parent=onnx.load(json.loads((D/'selected_parent.json').read_text())['graph_path_on_host']);sub=onnx.load(D/'graph/neighborhood.onnx');rename_ports(sub,{v:k for k,v in scope['renamed_ports'].items()});nodes={v.name:v.SerializeToString()for v in parent.graph.node};weights={v.name:v.SerializeToString()for v in parent.graph.initializer}
  self.assertEqual(sum(v.op_type=='Conv'for v in sub.graph.node),19);self.assertTrue(all(v.SerializeToString()==nodes[v.name]for v in sub.graph.node));self.assertTrue(all(v.SerializeToString()==weights[v.name]for v in sub.graph.initializer));self.assertEqual(len(sub.graph.input),2);self.assertEqual(len(sub.graph.output),2)
 def test_actual_host_preflight(self):
  q=subprocess.run(['bash',str(D/'run_evidence.sh'),'--preflight-only'],capture_output=True,text=True,timeout=30);(D/'logs/actual_host_preflight.stdout').write_text(q.stdout);(D/'logs/actual_host_preflight.stderr').write_text(q.stderr);self.assertEqual(q.returncode,0,q.stderr);x=json.loads(q.stdout);self.assertEqual(x['identity_source'],'ncu_plan.json');self.assertTrue(x['no_ssh']and x['no_sudo']and x['no_collection'])
 def test_complete_TTY_wrapper_owned_network_stubs(self):
  import shutil
  with tempfile.TemporaryDirectory(prefix='model4 TTY ')as tmp:
   p=Path(tmp)/'project spaces';d=p/'outputs/study';(d/'callers').mkdir(parents=True);(p/'.venv/bin').mkdir(parents=True);(p/'.venv/bin/python').symlink_to(P/'.venv/bin/python');shutil.copy2(D/'run_evidence.sh',d/'run_evidence.sh');(d/'ncu_plan.json').write_text(json.dumps(self.p));validator=str(P/'tools/modelopt_m4_evidence.py')
   proxy=f'''import importlib.util,sys
from pathlib import Path
spec=importlib.util.spec_from_file_location("actual_validator",{validator!r});m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);validate=m.validate
if __name__=="__main__":
 raw=Path(sys.argv[sys.argv.index("--result")+1]);assert(raw/"review/EVIDENCE_RAW_AUDITED.txt").exists()
 out=Path(sys.argv[sys.argv.index("--output")+1]);out.mkdir();(out/"summary.json").write_text('{{"status":"model4_fixture"}}\\n')
'''
   f=d/'callers/modelopt_m4_evidence.py';f.write_text(proxy);files=[d/'run_evidence.sh',d/'ncu_plan.json',f];(d/'EVIDENCE_READY.json').write_text(json.dumps(dict(host_files={str(f.relative_to(p)):sha(f)for f in files})))
   bindir=p/'stubs';bindir.mkdir();trace=p/'trace.jsonl'
   ssh='#!/usr/bin/python3\nimport os,json,sys\nwith open(os.environ["M4_TEST_TRACE"],"a")as f:f.write(json.dumps(dict(tool="ssh",argv=sys.argv[1:]))+"\\n")\n'
   rsync='''#!/usr/bin/python3
from pathlib import Path
import json,os,sys
with open(os.environ['M4_TEST_TRACE'],'a')as f:f.write(json.dumps(dict(tool='rsync',argv=sys.argv[1:]))+'\\n')
r=Path(sys.argv[-1])/'evidence_measurement/review';r.mkdir(parents=True);(r/'EVIDENCE_RAW_AUDITED.txt').write_text('fixture only\\n');(r/'summary.json').write_text('{"status":"model4_fixture"}\\n')
'''
   for name,text in [('ssh',ssh),('rsync',rsync)]:f=bindir/name;f.write_text(text);f.chmod(0o755)
   env=dict(os.environ,PATH=str(bindir)+':'+os.environ['PATH'],PYTHONPATH=str(P/'tools'),M4_TEST_TRACE=str(trace));(d/'run_local_repaired.sh').symlink_to(d/'run_evidence.sh');h=launcher_helpers.LauncherRegression(methodName='test_unknown_option_stops_before_network');code,text=h.execute(d,env);self.assertEqual(code,0,text)
   events=[json.loads(v)for v in trace.read_text().splitlines()];self.assertEqual([v['tool']for v in events],['ssh','rsync']);remote=events[0]['argv'][-1];self.assertIn('modelopt_m4_evidence.py',remote);self.assertEqual(remote.count('sudo -v'),1);self.assertLess(remote.index('--preflight-only'),remote.index('sudo -v'));self.assertIn('evidence_session.log',remote);self.assertTrue((d/'host_evidence_review/summary.json').exists())
if __name__=='__main__':unittest.main(verbosity=2)
