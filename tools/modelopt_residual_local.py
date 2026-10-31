#!/usr/bin/env python3
"""Small native residual comparison using existing trtexec monitoring/audit helpers."""
from pathlib import Path
import argparse
import json
import math
import os
import subprocess
import sys
import fp16_engine_profile as fp
from modelopt_capacity_collect import monitored,policy

LABELS=['reference','control','fixed']
ORDER=(LABELS+list(reversed(LABELS)))*2
SCOPE='native_fixed_address_local_subgraph_not_full_engine_or_video'
MIN_REDUCTION_PERCENT=5.0


def command(study,identity,label,directory):
    return ['/usr/bin/timeout','--signal=TERM','--kill-after=10s','120s',
        '/usr/bin/trtexec','--loadEngine='+identity['engines'][label]['path'],
        '--loadInputs=x:'+str(study/'local_inputs/x.bin')+',r:'+str(study/'local_inputs/r.bin'),
        '--noDataTransfers','--infStreams=1','--warmUp=2000','--duration=10','--iterations=400',
        '--avgRuns=100','--percentile=50,95,99','--exportTimes='+str(directory/'times.json')]


def validate_plan(plan):
    fp.require(plan['scope']==SCOPE and plan['order']==ORDER,'Wrong local protocol/order')
    fp.require(plan['minimum_local_reduction_percent']==MIN_REDUCTION_PERCENT,'Changed screening gate')
    study=Path(plan['study_on_board']);identity=plan['identity']
    fp.require(plan['environment']['LD_PRELOAD']==identity['LD_PRELOAD'],'Plugin environment differs')
    for i,(label,row) in enumerate(zip(ORDER,plan['rounds']),1):
        fp.require(row['id']==f'{i:02d}_{label}' and row['label']==label,'Wrong round')
        fp.require(row['command']==command(study,identity,label,study/'local_measurement'/row['id']),'Extra timing factor')
    fp.require(len(plan['rounds'])==12,'Missing local round')


def preflight(study):
    ready=fp.read(study/'LOCAL_READY.json')
    fp.require(ready['scope']==SCOPE,'Wrong qualification')
    required={'local_identity.json','board_property_probe.json','local_inputs/manifest.json',
        'local_inputs/x.bin','local_inputs/r.bin','NATIVE_LOCAL_CORRECTNESS_PASS.txt','REAL_LOCAL_CORRECTNESS_PASS.txt',
        'logs/control_correctness.log','logs/fixed_correctness.log',
        'logs/real_control_correctness.log','logs/real_fixed_correctness.log',
        'build/libresidual_control.so','build/libresidual_fixed.so','build/fixed.engine',
        'plugin_src/control.cu','plugin_src/fixed.cu','graph/fixture.onnx','original_runner_identity.json'}
    required|={'callers/'+n for n in ready['callers']}
    fp.require(required<=set(ready['board_files']),'Incomplete native dependency manifest')
    assets={}
    for n,h in ready['board_files'].items():
        path=Path(n);fp.require(not path.is_absolute() and '..' not in path.parts,'Unsafe input path')
        f=study/path;fp.require(f.is_file() and fp.sha256(f)==h,'Changed local asset: '+n);assets[str(f)]=h
    identity=fp.read(study/'local_identity.json')
    for x in list(identity['libraries'].values())+list(identity['engines'].values()):
        f=Path(x['path']);fp.require(fp.sha256(f)==x['sha256'],'Engine/library changed');assets[str(f)]=x['sha256']
    fp.require(fp.sha256(Path('/usr/bin/trtexec').resolve())==identity['trtexec_sha256'],'trtexec changed')
    assets['/usr/bin/trtexec']=identity['trtexec_sha256']
    assets['/usr/bin/timeout']=fp.sha256(Path('/usr/bin/timeout'))
    for label in ['control','fixed']:
        q=fp.read(study/'logs'/(label+'_correctness.log'))
        fp.require(q['mismatches']==q['plugin_nonzero_padding']==0 and q['logical_elements']==4915200,'Generated input check failed')
        q=fp.read(study/'logs'/('real_'+label+'_correctness.log'))
        fp.require(q['mismatches']==q['nonzero_padding']==0 and q['logical_elements']==4915200,'Real input check failed')
    probe=fp.read(study/'board_property_probe.json')
    fp.require(fp.sha256(Path(probe['path']))==probe['sha256'],'Probe changed')
    fp.require(json.loads(subprocess.check_output([probe['path']],text=True))==probe['accepted_properties']==identity['properties'],'Device changed')
    assets[probe['path']]=probe['sha256']
    core=fp.read(study/'original_runner_identity.json')
    for n,h in core['source_sha256'].items():
        f=study.parents[1]/n;fp.require(fp.sha256(f)==h,'Original core changed: '+n);assets[str(f)]=h
    for n in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OPENCV_FOR_THREADS_NUM']:
        fp.require(os.environ.get(n)=='4','Expected four thread environment')
    fp.require(os.environ.get('LD_PRELOAD')==identity['LD_PRELOAD'],'Required preload differs')
    for f in Path('/proc').glob('[0-9]*/cmdline'):
        try:name=Path(f.read_bytes().split(b'\0')[0].decode()).name
        except (OSError,UnicodeDecodeError):continue
        fp.require(name not in ['trtexec','optimization_runner','ncu','nsys','check_local_inputs'],'GPU job already active')
    return identity,assets


def child_sample(pid,command,sampler,procfs=Path('/proc')):
    """Timeout bounds the run; sample its verified trtexec child, not the wrapper."""
    try:children=(procfs/str(pid)/'task'/str(pid)/'children').read_text().split()
    except (FileNotFoundError,ProcessLookupError):return None
    for child in children:
        try:args=[x.decode() for x in (procfs/child/'cmdline').read_bytes().split(b'\0') if x]
        except (FileNotFoundError,ProcessLookupError,UnicodeDecodeError):continue
        if args==command[4:]:
            sample=sampler(int(child))
            if sample:sample.update(sampled_pid=int(child),sampled_executable=args[0])
            return sample
    return None


def monitored_local(command,directory):
    original=fp.proc_sample
    fp.proc_sample=lambda pid:child_sample(pid,command,original)
    try:monitored(command,directory)
    finally:fp.proc_sample=original


def collect(study):
    identity,before=preflight(study)
    subprocess.run(['sudo','-n','true'],check=True)
    root=study/'local_measurement';root.mkdir(exist_ok=False)
    plan=dict(scope=SCOPE,study_on_board=str(study),identity=identity,order=ORDER,
        environment={k:os.environ[k] for k in ['LD_PRELOAD','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OPENCV_FOR_THREADS_NUM']},
        minimum_local_reduction_percent=MIN_REDUCTION_PERCENT,
        reason_for_gate='A conservative engineering screen: at least5% lower local mean than both old Plugin and native path, with all four paired rounds lower. Not statistical significance or a full Engine speedup promise.',
        rounds=[dict(id=f'{i:02d}_{label}',label=label,command=command(study,identity,label,root/f'{i:02d}_{label}')) for i,label in enumerate(ORDER,1)])
    validate_plan(plan);fp.write_json(root/'plan.json',plan);fp.write_json(root/'assets_before.json',before)
    fp.write_json(root/'policy_before.json',policy())
    probe=fp.read(study/'board_property_probe.json')
    try:
        for row in plan['rounds']:
            print('Local subgraph round '+row['id']+'/12; detailed output retained.',flush=True)
            monitored_local(row['command'],root/row['id'])
    finally:
        after={n:fp.sha256(Path(n)) for n in before};fp.write_json(root/'assets_after.json',after)
        fp.write_json(root/'policy_after.json',policy())
        fp.write_json(root/'device_after.json',json.loads(subprocess.check_output([probe['path']],text=True)))
    fp.require(before==after,'Assets changed during local comparison')
    fp.freeze_artifacts(root)
    audit(root,root/'review')


def ms(values):
    return dict(fp.stats(values),p99_ms=sorted(values)[math.ceil(.99*len(values))-1])


def audit(root,output):
    output.mkdir(exist_ok=False)
    plan=fp.read(root/'plan.json');validate_plan(plan)
    manifest=fp.read(root/'artifact_sha256.json')
    required={'plan.json','assets_before.json','assets_after.json','policy_before.json','policy_after.json','device_after.json'}
    for row in plan['rounds']:
        required|={row['id']+'/'+n for n in ['command.json','execution.json','times.json','run.log','process_samples.json','tegrastats.txt','timezone.txt','power_before.txt','power_after.txt','monitor_errors.txt']}
    fp.require(required<=set(manifest),'Missing raw artifact')
    for n,h in manifest.items():fp.require(fp.sha256(fp.local_path(root,n))==h,'Raw artifact changed: '+n)
    before=fp.read(root/'assets_before.json');fp.require(before==fp.read(root/'assets_after.json'),'Assets differ')
    fp.require(fp.read(root/'policy_before.json')==fp.read(root/'policy_after.json'),'Clock/power policy changed')
    fp.require(fp.read(root/'device_after.json')==plan['identity']['properties'],'Device changed during comparison')
    for x in list(plan['identity']['engines'].values())+list(plan['identity']['libraries'].values()):
        fp.require(before[x['path']]==x['sha256'],'Plan/asset identity differs')
    rounds=[];groups={n:dict(values=[],samples=[],rss=[],hwm=[],rounds=[]) for n in LABELS}
    last_exit=0;power_mode=None
    for row in plan['rounds']:
        d=root/row['id'];fp.require(fp.read(d/'command.json')==row['command'],'Collected command differs')
        e=fp.read(d/'execution.json');fp.require(e['returncode']==0 and e['launch_unix_ns']>=last_exit,'Failed/overlapping round');last_exit=e['exit_unix_ns']
        power=fp.read_power_mode(d/'power_before.txt');fp.require(power==fp.read_power_mode(d/'power_after.txt'),'Power changed')
        fp.require(power['id']==1 and '25W' in power['name'],'Expected25W mode id1')
        if power_mode is None:power_mode=power
        fp.require(power==power_mode,'Power changed between rounds')
        log=(d/'run.log').read_text();fp.require('&&&& PASSED TensorRT.trtexec' in log,'No trtexec success')
        for name in ['x','r']:
            path=str(Path(plan['study_on_board'])/'local_inputs'/(name+'.bin'))
            fp.require('Using values loaded from '+path+' for input '+name in log,'Wrong local input')
            fp.require('Using random values for input '+name not in log,'Random input used')
        fp.require(not (d/'monitor_errors.txt').read_text().strip(),'Monitor reported errors')
        values=fp.read(d/'times.json');trace=fp.trace_metrics(values)
        process_samples=fp.read(d/'process_samples.json')
        fp.require(process_samples and all(x['sampled_executable']=='/usr/bin/trtexec' for x in process_samples),'RSS samples are not the actual inference process')
        window=fp.formal_core(e,trace);telemetry,proc,samples,_=fp.resource_stats(d,window)
        metrics=telemetry['metrics']
        for key in ['cpu_temperature_c','gpu_temperature_c','board_power_w','cpu_mhz_min','cpu_mhz_max','gpu_mhz_min','gpu_mhz_max','emc_mhz']:
            fp.require(metrics[key]['count']>0,'Missing required resource: '+key)
        for key,expected in [('cpu_temperature_c',150),('gpu_temperature_c',150),('board_power_w',100)]:
            fp.require(0<metrics[key]['minimum']<=metrics[key]['maximum']<expected,'Invalid resource range')
        current=ms([x['computeMs'] for x in values])
        rounds.append(dict(id=row['id'],label=row['label'],compute=current,trace=trace,window=window,telemetry=telemetry,process=proc,power_mode=power))
        group=groups[row['label']];group['values'] += [x['computeMs'] for x in values];group['samples']+=samples;group['rounds'].append(row['id'])
        group['rss'] += [x['rss_mib'] for x in fp.read(d/'process_samples.json') if window['start_unix_ns']<=x['unix_ns']<window['end_unix_ns']]
        group['hwm'] += [x['observed_lifetime_hwm_mib'] for x in fp.read(d/'process_samples.json')]
    result={}
    for label,g in groups.items():
        result[label]=dict(compute=ms(g['values']),round_ids=g['rounds'],
            resource_metrics={k:fp.numeric_stats([v[k] for v in g['samples']]) for k in g['samples'][0] if k!='epoch_second'},
            rss_mib=fp.numeric_stats(g['rss']),observed_lifetime_hwm_mib=fp.numeric_stats(g['hwm']),resource_samples=len(g['samples']))
    fixed=[x['compute']['mean_ms'] for x in rounds if x['label']=='fixed']
    comparisons=[]
    for label in ['control','reference']:
        baseline=[x['compute']['mean_ms'] for x in rounds if x['label']==label]
        ratios=[b/a for a,b in zip(baseline,fixed)]
        reduction=(1-result['fixed']['compute']['mean_ms']/result[label]['compute']['mean_ms'])*100
        comparisons.append(dict(control=label,fixed_mean_reduction_percent=reduction,paired_fixed_over_control=ratios,
            passes_screen=reduction>=MIN_REDUCTION_PERCENT and all(v<1 for v in ratios)))
    summary=dict(status='local_subgraph_raw_audited',scope=SCOPE,plan=plan,raw_artifacts_verified=len(manifest),
        power_mode=power_mode,groups=result,rounds=rounds,comparisons=comparisons,
        eligible_for_full_engine_build=all(x['passes_screen'] for x in comparisons),full_engine_built=False,full_model_quality_pass=False,
        limitations=['Captured real-input intermediates were produced by host CUDA and shared byte-for-byte; they are not proven identical to Jetson whole Engine intermediates.',
            'Independent native subgraph has CHW32 external ports and includes native Reformat costs, but can choose different fusion/tactics from the whole Engine.',
            'trtexec managed I/O, noDataTransfers and enqueue-ahead: GPU local batch times, not blocking application or video FPS.',
            'Conservative formal interior monitoring only,100ms nominal; CPU/GPU/RAM/power are system-wide, process RSS separate and HWM includes startup/warmup.',
            'RSS samples target the verified trtexec child of the timeout wrapper; timeout parent memory is excluded.',
            'Four short rounds per implementation do not prove statistical significance, stability or no throttling.',
            'Original full-model AP gates remain unchanged and must be rerun for any newly built full Engine.'])
    fp.write_json(output/'summary.json',summary)
    (output/'LOCAL_RAW_AUDITED.txt').write_text('PASS: native local comparison, exported timing and formal-interior resources audited; not full-model qualification.\n')
    print('PASS: local subgraph raw evidence audited.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study',type=Path);p.add_argument('--preflight-only',action='store_true')
    p.add_argument('--result',type=Path);p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.result:
        fp.require(a.output is not None,'Audit output needed');audit(a.result.resolve(),a.output.resolve())
    elif a.preflight_only:
        _,assets=preflight(a.study.resolve());print(json.dumps(dict(status='pass',assets_verified=len(assets),no_inference=True,no_sudo=True)))
    else:collect(a.study.resolve())
