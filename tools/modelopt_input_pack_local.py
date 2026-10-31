#!/usr/bin/env python3
"""Task-specific native stem protocol using the existing monitor/resource/timing helpers."""
from pathlib import Path
import argparse,json,math,os,subprocess,threading
import fp16_engine_profile as fp
from modelopt_capacity_collect import monitored,policy
LABELS=['reference','packed'];ORDER=(LABELS+list(reversed(LABELS)))*2
SCOPE='native_input_quantize_pack_and_stem_not_full_model_or_video'
MIN_REDUCTION_PERCENT=5.0
THREAD_KEYS=['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OPENCV_FOR_THREADS_NUM']
def command(study,identity,label,d):
 return ['/usr/bin/timeout','--signal=TERM','--kill-after=10s','120s','/usr/bin/trtexec','--loadEngine='+identity['engines'][label]['path'],'--loadInputs=images:'+str(study/'input4.bin'),'--noDataTransfers','--infStreams=1','--warmUp=2000','--duration=10','--iterations=400','--avgRuns=100','--percentile=50,95,99','--exportTimes='+str(d/'times.json')]
def validate_plan(plan):
 fp.require(plan['scope']==SCOPE and plan['order']==ORDER and plan['minimum_local_reduction_percent']==MIN_REDUCTION_PERCENT,'Protocol/screen differs')
 study=Path(plan['study_on_board']);identity=plan['identity']
 fp.require(plan['environment']['LD_PRELOAD']==identity['LD_PRELOAD'],'Preload differs')
 fp.require(len(plan['rounds'])==8,'Expected8 rounds')
 for i,(label,row) in enumerate(zip(ORDER,plan['rounds']),1):
  fp.require(row['id']==f'{i:02d}_{label}' and row['label']==label and row['command']==command(study,identity,label,study/'local_measurement'/row['id']),'Changed round/command')
def parent_pid(proc):
 return int((proc/'stat').read_text().rsplit(')',1)[1].split()[1])
def find_child(pid,expected,procfs=Path('/proc')):
 """Missing task children is a supported kernel configuration, verified via PPid."""
 try:candidates=(procfs/str(pid)/'task'/str(pid)/'children').read_text().split()
 except (FileNotFoundError,ProcessLookupError):candidates=[x.name for x in procfs.iterdir() if x.name.isdigit()]
 matches=[]
 for n in candidates:
  proc=procfs/n
  try:
   if parent_pid(proc)!=pid:continue
   args=[x.decode() for x in (proc/'cmdline').read_bytes().split(b'\0') if x]
   if args==expected:matches.append(int(n))
  except (FileNotFoundError,ProcessLookupError,ValueError,UnicodeDecodeError):continue
 fp.require(len(matches)<=1,'Multiple exact inference children')
 return matches[0] if matches else None

def monitored_local(c,d):
 original=fp.proc_sample;cache={}
 def sample(pid):
  child=cache.get(pid)
  if child is None:
   child=find_child(pid,c[4:])
   if child is None:return None
   cache[pid]=child
  try:
   if parent_pid(Path('/proc')/str(child))!=pid:return None
   args=[x.decode() for x in (Path('/proc')/str(child)/'cmdline').read_bytes().split(b'\0') if x]
   if args!=c[4:]:return None
  except (FileNotFoundError,ProcessLookupError,UnicodeDecodeError):return None
  s=original(child)
  if s:s.update(sampled_pid=child,sampled_parent_pid=pid,sampled_executable=args[0])
  return s
 fp.proc_sample=sample
 try:monitored(c,d)
 finally:fp.proc_sample=original

def preflight(study):
 ready=fp.read(study/'LOCAL_READY.json');fp.require(ready['scope']==SCOPE,'Wrong qualification')
 required={'local_identity.json','original_runner_identity.json','board_property_probe.json','input4.bin','NATIVE_LOCAL_CORRECTNESS_PASS.txt','plugin_src/input_quantize_pack.cu','candidate_graph/model.onnx','candidate_graph/stem_reference.onnx','candidate_graph/stem_packed.onnx','build/stem_reference.engine','build/stem_packed.engine','build/libinput_pack.so','sampler_probe.json','logs/quant_reference_generated.log','logs/quant_reference_real.log','logs/quant_packed_generated.log','logs/quant_packed_real.log','logs/stem_real_correctness.log','logs/stem_generated_correctness.log'}|{'callers/'+n for n in ready['callers']}
 fp.require(required<=set(ready['board_files']),'Incomplete required dependency manifest');assets={}
 for n,h in ready['board_files'].items():
  path=Path(n);fp.require(not path.is_absolute() and '..' not in path.parts,'Unsafe input');f=study/path;fp.require(f.is_file() and fp.sha256(f)==h,'Input changed:'+n);assets[str(f)]=h
 identity=fp.read(study/'local_identity.json')
 for x in [identity['library'],*identity['engines'].values()]:
  f=Path(x['path']);fp.require(fp.sha256(f)==x['sha256'],'Engine/library changed');assets[str(f)]=x['sha256']
 fp.require(fp.sha256(Path('/usr/bin/trtexec').resolve())==identity['trtexec_sha256'],'trtexec changed');assets['/usr/bin/trtexec']=identity['trtexec_sha256'];assets['/usr/bin/timeout']=fp.sha256(Path('/usr/bin/timeout'))
 for name in ['generated','real']:
  for label in ['reference','packed']:
   q=fp.read(study/'logs'/('quant_'+label+'_'+name+'.log'));fp.require(q['logical_elements']==4915200 and q['no_half_cast_mismatches']==q['padding_nonzero']==0,'Native quantization differs')
  q=fp.read(study/'logs'/('stem_'+name+'_correctness.log'));fp.require(q['mismatches']==0 and q['elements']==39321600,'Stem correctness differs')
 probe=fp.read(study/'board_property_probe.json');fp.require(fp.sha256(Path(probe['path']))==probe['sha256'],'Probe changed');fp.require(json.loads(subprocess.check_output([probe['path']],text=True))==probe['accepted_properties']==identity['properties'],'Device changed');assets[probe['path']]=probe['sha256']
 source=fp.read(study/'original_runner_identity.json')
 for n,h in source['source_sha256'].items():fp.require(fp.sha256(study.parents[1]/n)==h,'Core changed');assets[str(study.parents[1]/n)]=h
 sampler=fp.read(study/'sampler_probe.json');fp.require(sampler['status']=='pass' and sampler['rss_positive'] and sampler['hwm_positive'] and sampler['module_sha256']==fp.sha256(Path(__file__)),'Sampler not qualified')
 fp.require(all(os.environ.get(k)=='4' for k in THREAD_KEYS),'Four threads required');fp.require(os.environ.get('LD_PRELOAD')==identity['LD_PRELOAD'],'Wrong preload')
 for f in Path('/proc').glob('[0-9]*/cmdline'):
  try:name=Path(f.read_bytes().split(b'\0')[0].decode()).name
  except (OSError,UnicodeDecodeError):continue
  fp.require(name not in ['trtexec','optimization_runner','ncu','nsys','check_quantize','check_stem'],'Other GPU job active')
 return identity,assets

def collect(study):
 identity,before=preflight(study);subprocess.run(['sudo','-n','true'],check=True);root=study/'local_measurement';root.mkdir(exist_ok=False)
 plan=dict(scope=SCOPE,study_on_board=str(study),identity=identity,order=ORDER,environment={k:os.environ[k] for k in ['LD_PRELOAD',*THREAD_KEYS]},minimum_local_reduction_percent=MIN_REDUCTION_PERCENT,rounds=[dict(id=f'{i:02d}_{label}',label=label,command=command(study,identity,label,root/f'{i:02d}_{label}')) for i,label in enumerate(ORDER,1)])
 validate_plan(plan);fp.write_json(root/'plan.json',plan);fp.write_json(root/'assets_before.json',before);fp.write_json(root/'policy_before.json',policy());stop=threading.Event();auth=[]
 def keep():
  while not stop.wait(45):
   q=subprocess.run(['sudo','-n','-v'],capture_output=True,text=True)
   if q.returncode:auth.append(q.stderr)
 keeper=threading.Thread(target=keep,daemon=True);keeper.start()
 try:
  for row in plan['rounds']:
   fp.require(not auth,'Sudo authentication expired');print('Native stem round '+row['id']+'/8; logs retained.',flush=True);monitored_local(row['command'],root/row['id'])
 finally:
  stop.set();keeper.join(5);fp.write_json(root/'monitor_auth_errors.json',auth);fp.write_json(root/'assets_after.json',{n:fp.sha256(Path(n)) for n in before});fp.write_json(root/'policy_after.json',policy());probe=fp.read(study/'board_property_probe.json');fp.write_json(root/'device_after.json',json.loads(subprocess.check_output([probe['path']],text=True)))
 fp.require(before==fp.read(root/'assets_after.json'),'Assets changed');fp.freeze_artifacts(root);audit(root,root/'review')

def ms(v):return dict(fp.stats(v),p99_ms=sorted(v)[math.ceil(.99*len(v))-1])
def audit(root,output):
 output.mkdir(exist_ok=False);plan=fp.read(root/'plan.json');validate_plan(plan);manifest=fp.read(root/'artifact_sha256.json');required={'plan.json','assets_before.json','assets_after.json','policy_before.json','policy_after.json','device_after.json','monitor_auth_errors.json'}
 for row in plan['rounds']:required|={row['id']+'/'+n for n in ['command.json','execution.json','times.json','run.log','process_samples.json','tegrastats.txt','timezone.txt','power_before.txt','power_after.txt','monitor_errors.txt']}
 fp.require(required<=set(manifest),'Missing raw artifact')
 for n,h in manifest.items():fp.require(fp.sha256(fp.local_path(root,n))==h,'Raw changed:'+n)
 before=fp.read(root/'assets_before.json');fp.require(before==fp.read(root/'assets_after.json'),'Assets differ');fp.require(fp.read(root/'policy_before.json')==fp.read(root/'policy_after.json'),'Policy changed');fp.require(fp.read(root/'device_after.json')==plan['identity']['properties'],'Device changed');fp.require(not fp.read(root/'monitor_auth_errors.json'),'Auth failed')
 for x in [plan['identity']['library'],*plan['identity']['engines'].values()]:fp.require(before[x['path']]==x['sha256'],'Identity differs')
 groups={n:dict(values=[],samples=[],rss=[],hwm=[],rounds=[]) for n in LABELS};rounds=[];last=0;power=None
 for row in plan['rounds']:
  d=root/row['id'];fp.require(fp.read(d/'command.json')==row['command'],'Command differs');e=fp.read(d/'execution.json');fp.require(e['returncode']==0 and e['launch_unix_ns']>=last,'Failed/overlap');last=e['exit_unix_ns'];m=fp.read_power_mode(d/'power_before.txt');fp.require(m==fp.read_power_mode(d/'power_after.txt') and m['id']==1 and '25W' in m['name'],'Power differs')
  if power is None:power=m
  fp.require(m==power,'Power mode differs between rounds');log=(d/'run.log').read_text();fp.require('&&&& PASSED TensorRT.trtexec' in log,'No success');fp.require('Using values loaded from '+str(Path(plan['study_on_board'])/'input4.bin')+' for input images' in log and 'Using random values for input images' not in log,'Wrong/random input');fp.require(not (d/'monitor_errors.txt').read_text().strip(),'Monitor error')
  values=fp.read(d/'times.json');trace=fp.trace_metrics(values);ps=fp.read(d/'process_samples.json');fp.require(ps and all(x['sampled_executable']=='/usr/bin/trtexec' and x['sampled_pid']!=x['sampled_parent_pid'] and x['rss_mib']>0 for x in ps),'Missing or wrong process samples');window=fp.formal_core(e,trace);telemetry,proc,samples,_=fp.resource_stats(d,window)
  for key in ['cpu_temperature_c','gpu_temperature_c','board_power_w','cpu_mhz_min','cpu_mhz_max','gpu_mhz_min','gpu_mhz_max','emc_mhz']:fp.require(telemetry['metrics'][key]['count']>0,'Missing resource:'+key)
  for key,maximum in [('cpu_temperature_c',150),('gpu_temperature_c',150),('board_power_w',100)]:fp.require(0<telemetry['metrics'][key]['minimum']<=telemetry['metrics'][key]['maximum']<maximum,'Invalid resource')
  current=ms([v['computeMs'] for v in values]);rounds.append(dict(id=row['id'],label=row['label'],compute=current,trace=trace,window=window,telemetry=telemetry,process=proc,power_mode=m));g=groups[row['label']];g['values'] += [v['computeMs'] for v in values];g['samples']+=samples;g['rounds'].append(row['id']);g['rss'] += [v['rss_mib'] for v in ps if window['start_unix_ns']<=v['unix_ns']<window['end_unix_ns']];g['hwm'] += [v['observed_lifetime_hwm_mib'] for v in ps]
 result={label:dict(compute=ms(g['values']),round_ids=g['rounds'],resource_metrics={k:fp.numeric_stats([v[k] for v in g['samples']]) for k in g['samples'][0] if k!='epoch_second'},rss_mib=fp.numeric_stats(g['rss']),observed_lifetime_hwm_mib=fp.numeric_stats(g['hwm']),resource_samples=len(g['samples'])) for label,g in groups.items()}
 baseline=[x['compute']['mean_ms'] for x in rounds if x['label']=='reference'];packed=[x['compute']['mean_ms'] for x in rounds if x['label']=='packed'];ratios=[b/a for a,b in zip(baseline,packed)];reduction=(1-result['packed']['compute']['mean_ms']/result['reference']['compute']['mean_ms'])*100;eligible=reduction>=MIN_REDUCTION_PERCENT and all(v<1 for v in ratios)
 summary=dict(status='native_stem_raw_audited',scope=SCOPE,plan=plan,raw_artifacts_verified=len(manifest),power_mode=power,groups=result,rounds=rounds,comparison=dict(packed_mean_reduction_percent=reduction,paired_packed_over_reference=ratios,passes_screen=eligible),eligible_for_full_engine_build=eligible,full_engine_built=False,full_model_quality_pass=False,limitations=['Complete native FP32 input quantization/CHW32 packing plus original Conv/SiLU/Q included; no free prequantized input.','trtexec managed I/O/noDataTransfers/enqueue-ahead is local GPU batch cost, not application/video FPS.','Conservative interior resource subsets,100ms nominal; CPU/GPU/RAM/power system-wide, actual trtexec RSS separate; HWM includes startup/warmup.','Four short rounds do not prove significance, long stability or no throttling.','Local exactness/benefit does not qualify the full Engine; original fullval and paired C1/C2 remain mandatory.'])
 fp.write_json(output/'summary.json',summary);(output/'LOCAL_RAW_AUDITED.txt').write_text('PASS: native complete input preparation plus stem; exported timings/resources/actual process memory verified. Not full-model qualification.\n');print('PASS: native stem raw data audited.',flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--study',type=Path);a.add_argument('--preflight-only',action='store_true');a.add_argument('--result',type=Path);a.add_argument('--output',type=Path);a=a.parse_args()
 if a.result:audit(a.result.resolve(),a.output.resolve())
 elif a.preflight_only:
  _,v=preflight(a.study.resolve());print(json.dumps(dict(status='pass',assets_verified=len(v),no_inference=True,no_sudo=True)))
 else:collect(a.study.resolve())
