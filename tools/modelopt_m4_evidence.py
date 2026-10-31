#!/usr/bin/env python3
"""Three missing current model4 targets;reuse the qualified full425 map/caller."""
from pathlib import Path
import argparse,json,math,os,re,subprocess,threading
import fp16_engine_profile as fp
import modelopt_p3_dw_evidence as common
from modelopt_p3_dw_resume import audit_source
from modelopt_capacity_collect import policy
SCOPE='current_model4_graph_layout_native_three_targets_not_capacity'
NAMES=['native_copy96','native_silu_add96','native_cv2']
ENGINE='28c61090fec243982b9f056ad8b6ed00a5da473b9695d83d9472fd6fed5ec787'

def nvtx_filter(spec):
 if spec['id']==NAMES[1]:return 'myelin-exec@'+spec['Myelin_alias']+'/'
 if spec['id']==NAMES[2]:return r'regex:TensorRT@model\.4\.cv2\.conv\.weight.*/'
 # Range syntax uses slash separators. Match the complete unique first-input
 # prefix with one-character wildcards for its slashes,then audit exact payload.
 prefix=spec['layer_name'].split(',',1)[0]
 return 'regex:TensorRT@'+re.escape(prefix).replace('/','.').replace(r'\ ',' ')+'.*/'

def matches_filter(row,value):
 regex=value.startswith('regex:');body=value.removeprefix('regex:').removesuffix('/');domain,pat=body.split('@',1)
 return any((re.fullmatch(domain,x['name'])if regex else x['name']==domain)and any((re.fullmatch(pat,v)if regex else v==pat)for v in x['ranges'])for x in row['nvtx_domains'])

def bindings(p,source):
 fp.require(source['mapping_actions']==425 and len(source['records'])==425,'Wrong reused mapping')
 result={}
 for spec in p['targets']:
  rows=[v for v in source['records']if matches_filter(v,spec['nvtx_filter'])]
  fp.require(len(rows)==1,'Layer filter not unique in actual425 map');row=rows[0]
  fp.require(row['nvtx_layer']==spec['layer_name'] and row['kernel_name']==spec['expected_kernel'] and row['id']==spec['source_mapping_action_id'],'Exact current target differs')
  fp.require(any('ConcatDiagnostic'in z['ranges']for z in row['nvtx_domains']),'Wrong batch')
  result[spec['id']]=row
 return result

def validate(p):
 fp.require(p['scope']==SCOPE and p['engine']['sha256']==ENGINE and p['C1_primary'] and not p['candidate_selected'],'Changed current Engine/scope')
 fp.require(not p['new_mapping'] and p['source_mapping_actions']==425 and not p['new_Profile_or_build_or_val_or_capacity'],'Unrequested work')
 fp.require(p['model4_original_Conv_count']==16 and p['fixed_neighborhood_Conv_count']==19,'Shrunk producer/consumer scope')
 fp.require(p['metrics']==p['original_thirty_metrics']+common.old.EXTRA_METRICS and len(set(p['metrics']))==38,'Changed payload')
 fp.require([v['id']for v in p['targets']]==NAMES and all(v['nvtx_filter']==nvtx_filter(v)for v in p['targets']),'Changed targets/filters')
 fp.require(p['targets'][0]['layer_name'].startswith('Reformatting CopyNode for Input Tensor 0 to PWN(PWN(/model.4/m.0/m/m.0/cv2/') and p['targets'][1]['Myelin_alias']=='__myl_CastCastMulTanhMulAddMulAddCast_myl56_0' and p['targets'][2]['layer_name'].startswith('model.4.cv2.conv.weight + '),'Wrong model4 sites')
 fp.require(len(p['libraries'])==6 and p['LD_PRELOAD']==':'.join(v['path']for v in p['libraries'].values()),'Changed preload')
 q=p['diagnostic_case'];v=q['meta'];fp.require(v['diagnostic']and v['formal_batches']==1 and v['warm_batches']>=50 and v['warm_RAW_seconds']>=2 and v['output_bytes']==2016000,'Unbounded caller')
 fp.require(set(q['output_sha256'])=={'out'}and set(q['inputs_sha256'])=={'images'}and p['protocol']['first_payload_gate_before_next']and p['protocol']['target_launches']==1,'Wrong replay/gate')

def preflight(study):
 ready=fp.read(study/'EVIDENCE_READY.json');p=fp.read(study/'ncu_plan.json');validate(p);assets={}
 needed={'ncu_plan.json','SOURCE_MAP_AUDIT.json','SOURCE_BINDING.json','OFFLINE_SCOPE.json','ANALYSIS.json','TARGETS.json','NATIVE_COMPLETE.json','TOOL_TESTS.json','CALLER_CLOSURE.json','graph/neighborhood.onnx','board_property_probe.json','original_runner_identity.json'}|{'callers/'+v for v in ready['callers']}|{'ncu_launchers/'+n+'.sh'for n in NAMES}
 fp.require(needed<=set(ready['board_files']),'Missing required runtime asset')
 for n,h in ready['board_files'].items():
  f=fp.local_path(study,n);fp.require(fp.sha256(f)==h,'Changed study asset:'+n);assets[str(f)]=h
 for n,h in p['external_assets'].items():fp.require(fp.sha256(Path(n))==h,'Changed reused asset:'+n);assets[n]=h
 source=Path(p['source_study_on_board']);actual=audit_source(source/'evidence_measurement');fp.require(actual==fp.read(study/'SOURCE_MAP_AUDIT.json')and fp.sha256(study/'SOURCE_MAP_AUDIT.json')==p['source_map_audit_sha256'],'Reused source audit differs')
 fp.require(fp.read(source/'evidence_measurement/plan.json')['engine']==p['engine'],'Source Engine differs');fp.require(bindings(p,actual)==p['actual_bindings'],'Source bindings differ')
 q=fp.read(study/'NATIVE_COMPLETE.json');fp.require(q['engine_sha256']==ENGINE and q['checker']==dict(path=p['runner'],sha256=p['external_assets'][p['runner']]),'Caller not qualified')
 fp.require(q['results']['diagnostic']['meta']==p['diagnostic_case']['meta']and q['results']['diagnostic']['output_sha256']==p['diagnostic_case']['output_sha256']['out'],'Changed native qualification')
 fp.require(p['diagnostic_case']['inputs_sha256']=={'images':fp.sha256(Path(p['diagnostic_case']['input_directory'])/'images.bin')},'Changed fixed real input')
 scope=fp.read(study/'OFFLINE_SCOPE.json');fp.require(len(scope['neighborhood_Conv_nodes'])==19 and len(scope['model4_original_Conv_nodes'])==16 and scope['graph_sha256']==fp.sha256(study/'graph/neighborhood.onnx'),'Scope differs')
 for n,h in fp.read(study/'original_runner_identity.json')['source_sha256'].items():
  f=study.parents[1]/n;fp.require(fp.sha256(f)==h,'Core changed:'+n);assets[str(f)]=h
 for spec in p['targets']:fp.require((study/'ncu_launchers'/(spec['id']+'.sh')).read_text()==common.launcher(p,spec['id']),'Launcher differs')
 inventory=fp.read(Path(p['reused_inventory']));fp.require(inventory==fp.read(study/'reused_metric_inventory.json')and inventory['requested']==p['metrics'],'Inventory differs')
 for path in [p['runner'],p['binary']]:fp.require(os.access(path,os.X_OK),'Execute mode missing')
 startup=subprocess.run([p['runner']],capture_output=True,text=True,timeout=10);fp.require(startup.returncode==1 and'Usage: check_p3_dw'in startup.stderr,'Actual caller startup failed')
 prop=fp.read(study/'board_property_probe.json');fp.require(json.loads(subprocess.check_output([prop['path']],text=True))==prop['accepted_properties'],'Board changed')
 fp.require(os.environ.get('LD_PRELOAD')==p['LD_PRELOAD']and all(os.environ.get(k)=='4'for k in common.THREADS),'Wrong environment')
 for f in Path('/proc').glob('[0-9]*/cmdline'):
  try:a=[v.decode()for v in f.read_bytes().split(b'\0')if v]
  except(OSError,UnicodeDecodeError):continue
  fp.require(not a or Path(a[0]).name not in ['ncu','trtexec','check_p3_dw','check_p3','optimization_runner','nsys','p3_cache_builder'],'Other GPU work active')
 fp.require(not(study/'evidence_measurement').exists(),'Already started;inspect instead of repeat')
 return p,assets

def collect(study):
 p,assets=preflight(study);subprocess.run(['sudo','-n','true'],check=True);root=study/'evidence_measurement';root.mkdir(exist_ok=False)
 fp.write_json(root/'plan.json',p);fp.write_json(root/'source_map_audit.json',fp.read(study/'SOURCE_MAP_AUDIT.json'));fp.write_json(root/'assets_before.json',assets);fp.write_json(root/'policy_before.json',policy());stop=threading.Event();auth=[];done={}
 def keep():
  while not stop.wait(45):
   q=subprocess.run(['sudo','-n','-v'],capture_output=True,text=True)
   if q.returncode:auth.append(q.stderr)
 keeper=threading.Thread(target=keep,daemon=True);keeper.start()
 try:
  for spec in p['targets']:
   fp.require(not auth,'Authentication expired');name=spec['id'];print('Current model4 native target only: '+name,flush=True)
   case=common.capture(root,study,p,name,p['actual_bindings'][name],spec)
   if spec['Myelin_alias']:fp.require(any(v['name']=='myelin-exec'and spec['Myelin_alias']in v['ranges']for v in case['records'][0]['nvtx_domains']),'Wrong Myelin alias')
   done[name]=case;fp.write_json(root/'progress.json',done)
  fp.write_json(root/'summary.json',dict(status='three_current_model4_targets_collected',scope=SCOPE,cases=done,new_mapping=False,candidate_selected=False))
 finally:
  stop.set();keeper.join(5);fp.write_json(root/'monitor_auth_errors.json',auth);fp.write_json(root/'assets_after.json',{n:fp.sha256(Path(n))for n in assets});fp.write_json(root/'policy_after.json',policy());fp.freeze_artifacts(root)
 audit(root,root/'review')

def audit(raw,out):
 manifest=fp.read(raw/'artifact_sha256.json')
 for n,h in manifest.items():fp.require(fp.sha256(fp.local_path(raw,n))==h,'Raw changed:'+n)
 p=fp.read(raw/'plan.json');validate(p);source=fp.read(raw/'source_map_audit.json');fp.require(fp.sha256(raw/'source_map_audit.json')==p['source_map_audit_sha256']and bindings(p,source)==p['actual_bindings'],'Source mapping differs')
 s=fp.read(raw/'summary.json');fp.require(s['status']=='three_current_model4_targets_collected'and list(s['cases'])==NAMES,'Missing reports')
 fp.require(fp.read(raw/'assets_before.json')==fp.read(raw/'assets_after.json')and fp.read(raw/'policy_before.json')==fp.read(raw/'policy_after.json')and not fp.read(raw/'monitor_auth_errors.json'),'Assets/policy/auth differs')
 totals=dict(reports=0,target_actions=0,target_metrics=0,replay_processes=0,reused_mapping_actions=425);last=0
 for spec in p['targets']:
  name=spec['id'];d=raw/name;c=s['cases'][name];mapped=p['actual_bindings'][name];e=fp.read(d/'execution.json');fp.require(e['returncode']==0 and e['launch_unix_ns']>=last,'Failed/overlapping target');last=e['exit_unix_ns']
  fp.require(fp.read(d/'command.json')==common.command(p,Path(p['study_on_board']),name,p['metrics'],mapped,spec),'Actual command differs');api=fp.read(d/'canonical/report_api.json')
  fp.require(api['records']==c['records']and api['action_count']==c['action_count']==1 and not api['missing_requested_metrics']and api['report_sha256']==c['report_sha256']==fp.sha256(d/'report.ncu-rep'),'Payload differs')
  row=api['records'][0];common.target_identity(row,mapped,spec);fp.require(matches_filter(row,spec['nvtx_filter']),'Wrong actual filtered domain')
  for k in p['metrics']:
   value=row['metrics'][k]['value'];fp.require(isinstance(value,(int,float))and not isinstance(value,bool)and math.isfinite(value)and value>=0,'Invalid metric')
  fp.require(row['metrics']['launch__sm_count']['value']==8 and c['source_mapping_action_id']==mapped['id']and c['sass']==common.review_sass(d,mapped['kernel_name']),'SASS/source mismatch')
  fp.require(c['replays']==common.old.replay_audit(d,p['diagnostic_case']['output_sha256']),'Replay work/output differs')
  resources=fp.diagnostic_resources(d,e);fp.require(resources['telemetry']==c['telemetry']and {k:resources[k]for k in ['rss_mib','observed_lifetime_hwm_mib']}==c['wrapper_process'],'Resources differ')
  for k in ['cpu_temperature_c','gpu_temperature_c','board_power_w','cpu_mhz_min','cpu_mhz_max','gpu_mhz_min','gpu_mhz_max','emc_mhz']:fp.require(resources['telemetry']['metrics'][k]['count']>0,'Missing resource')
  power=fp.read_power_mode(d/'power_before.txt');fp.require(power==fp.read_power_mode(d/'power_after.txt')==c['power_mode']==dict(id=1,name='25W'),'Power differs')
  fp.require(not fp.read(d/'leftover_cleanup.json')and not(d/'monitor_errors.txt').read_text().strip(),'Cleanup/monitor failed')
  totals['reports']+=1;totals['target_actions']+=1;totals['target_metrics']+=len(p['metrics']);totals['replay_processes']+=len(c['replays'])
 fp.require(totals['reports']==3 and totals['target_metrics']==114,'Wrong totals')
 out.mkdir(exist_ok=False);fp.write_json(out/'summary.json',dict(status='three_current_model4_targets_reused425map_audited',scope=SCOPE,raw_files_verified=len(manifest),totals=totals,source_summary_sha256=fp.sha256(raw/'summary.json'),candidate_selected=False,formal_capacity_claim_allowed=False,high_hardware_efficiency_proven=False));(out/'EVIDENCE_RAW_AUDITED.txt').write_text('Three current model4 native targets audited;425map reused,no candidate/capacity claim.\n');print('Current model4 native evidence audited.',flush=True)

if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--study',type=Path);a.add_argument('--preflight-only',action='store_true');a.add_argument('--result',type=Path);a.add_argument('--output',type=Path);x=a.parse_args()
 if x.result:audit(x.result.resolve(),x.output.resolve())
 elif x.preflight_only:
  _,assets=preflight(x.study.resolve());print(json.dumps(dict(status='pass',assets_verified=len(assets),no_inference=True,no_sudo=True,reports=3,new_mapping=False)))
 else:collect(x.study.resolve())
