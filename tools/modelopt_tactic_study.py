#!/usr/bin/env python3
"""Audit native builder-depth controls and separate bounded kernel counters."""
import argparse,csv,io,json,math
from pathlib import Path
from collections import defaultdict
import fp16_engine_profile as fp
from modelopt_capacity import require,stats
from modelopt_optimization import reconcile

TIMING={'version':2,'primary':'CLOCK_MONOTONIC_RAW','physical_interval_tolerance_ms':.01,'MONOTONIC':'retained_secondary_observations'}

def validate_plan(plan):
    require(plan['scope']=='native_builder_level3_level5_not_video','Wrong builder-depth scope')
    require(plan['timing_policy']==TIMING,'Wrong primary clock policy')
    keys=[(x['label'],x['contexts']) for x in plan['configurations']]
    require(keys==[(n,c) for c in [1,2] for n in ['control_l3','builder_l5']],'Wrong one-factor matrix')
    require([(x['label'],x['contexts']) for x in plan['rounds']]==keys+list(reversed(keys)),'Unbalanced matrix')
    require(len({x['id'] for x in plan['rounds']})==8,'Missing/duplicate round')
    require(plan['minimum_batches']==400 and plan['minimum_duration_ms']==10000 and plan['warmup_ms']==2000,'Settings changed')
    for x in plan['rounds']:
        require(x['batch']==4 and x['launch']=='enqueue','Unexpected batch/launch')
        q=plan['quality_gate']['models'][x['label']]['enqueue']
        require(q['input_checks_pass'] and q['context_checks'][str(x['contexts'])]['pass_check'],'Unqualified input/context')
        require(x['quality_pass']==q['quality_pass'],'Wrong accuracy status')
        require(q['quality_pass'] or (x['label']=='builder_l5' and plan['diagnostic_quality_failed_allowed']),'Failed quality not explicitly diagnostic')
    require(plan['quality_gate']['models']['control_l3']['enqueue']['quality_pass'],'Control accuracy failed')
    require(plan['engines']['control_l3']['builder_level']==3 and plan['engines']['builder_l5']['builder_level']==5,'Wrong levels')
    require(all(x['tiling_level']==0 and x['batch']==4 for x in plan['engines'].values()),'Extra build factors changed')
    require(len({x['onnx_sha256'] for x in plan['engines'].values()})==1,'Underlying quantized graph changed')
    for label,item in plan['engines'].items():require(item['sha256']==plan['quality_gate']['models'][label]['enqueue']['engine_sha256'],'Wrong Engine/quality binding')

def parse_counter_csv(path,required_metrics):
    lines=path.read_text().splitlines();header=None
    for i,line in enumerate(lines):
        if '"Metric Name"' in line and '"Metric Value"' in line:header=i;break
    require(header is not None,'No actual NCU metric table')
    rows=list(csv.DictReader(io.StringIO('\n'.join(lines[header:]))))
    require(all(None not in x for x in rows),'Malformed NCU CSV; use binary report API extraction')
    selected=[x for x in rows if x.get('Metric Name') in required_metrics]
    require({x['Metric Name'] for x in selected}==set(required_metrics),'Missing requested metric')
    require(len(selected)==len(required_metrics),'Repeated requested metrics or multiple kernel results')
    require(len({x['ID'] for x in selected})==1,'More than one profiled kernel')
    require(len({x['Kernel Name'] for x in selected})==1,'Kernel names differ within result')
    metrics={}
    for x in selected:
        raw=x['Metric Value'];value=float(raw.replace(',',''));require(math.isfinite(value) and value>=0,'Invalid counter value')
        metrics[x['Metric Name']]=dict(value=value,unit=x['Metric Unit'],raw_value=raw)
    require(metrics['gpu__time_duration.sum']['value']>0,'No counter kernel duration')
    warnings=[n for n,x in metrics.items() if x['unit']=='%' and x['value']>100]
    return dict(kernel_name=selected[0]['Kernel Name'],result_id=selected[0]['ID'],metrics=metrics,percentage_over_100_observations=warnings)

def counter_audit(root,plan):
    records=fp.read(root/'ncu_review.json');result={}
    planned={x['id']:x for x in plan['counter_cases']}
    require(set(records)<=set(planned),'Unexpected counter case')
    for name,spec in planned.items():
        x=records.get(name,dict(status='not_attempted',reason='No completed case record; counter availability not accepted'))
        if x['status']!='exported':result[name]=x;continue
        d=root/'ncu'/name;command=fp.read(d/'command.json')
        for flag,value in [('--clock-control','none'),('--cache-control','none'),('--replay-mode','application'),('--app-replay-mode','strict'),('--profile-from-start','off'),('--launch-count','1')]:
            require(command[command.index(flag)+1]==value,'Counter collection policy differs')
        try:
            data=parse_counter_csv(d/'metrics.csv',plan['counter_metrics'])
            renamed=parse_counter_csv(d/'nvtx_names.csv',plan['counter_metrics'])
            require(x['expected_nvtx_substring'] in renamed['kernel_name'],'Counter result mapped to wrong NVTX layer')
            require(data['result_id']==renamed['result_id'],'NVTX and raw exports identify different kernel')
            require(data['kernel_name']==x['expected_kernel_from_mapping'],'Counter kernel differs from verified mapping')
            if x.get('required_kernel_substring'):require(x['required_kernel_substring'] in data['kernel_name'],'Wrong copy kernel')
            powers=[fp.read_power_mode(d/f'power_{v}.txt') for v in ['before','after']]
            require(powers[0]==powers[1] and powers[0]['id']==1,'Counter power mode changed')
            data.update(status='counter_payload_audited',label=x['label'],target=x['target'],resources=fp.diagnostic_resources(d,fp.read(d/'execution.json')),power_mode=powers[0],
                expected_nvtx_substring=x['expected_nvtx_substring'],scope='One selected kernel under application replay/C1; excludes warmup. Not whole module or formal latency. No direct DRAM counters. RSS is sudo/timeout/profiler wrapper, not target Runtime.')
            result[name]=data
        except Exception as error:result[name]=dict(status='counter_review_required',error=str(error),original=x)
    return result

def audit(root,output,*,plan_validator=None,scope=None):
    manifest=fp.read(root/'artifact_sha256.json')
    for n,h in manifest.items():require(fp.sha256(root/n)==h,'Raw artifact changed: '+n)
    plan=fp.read(root/'plan.json');(plan_validator or validate_plan)(plan);gate=fp.read(root/'quality_gate.json');identity=fp.read(root/'runner_identity.json')
    require(gate==plan['quality_gate'] and fp.sha256(root/'quality_gate.json')==plan['quality_gate_sha256'],'Quality gate changed')
    require(identity['sha256']==gate['runner_sha256']==plan['runner_sha256'],'Runner identity differs')
    require(identity['source_sha256']==gate['source_sha256'] and identity['new_source_sha256']==gate['new_source_sha256'],'Source identity differs')
    require(fp.read(root/'assets_before.json')==fp.read(root/'assets_after.json'),'Assets changed')
    require(fp.read(root/'policy_before.json')==fp.read(root/'policy_after.json'),'Policy changed')
    require(fp.read(root/'properties_before.json')==fp.read(root/'properties_after.json'),'Device/runtime changed')
    require(fp.read(root/'root_properties_before.json')==fp.read(root/'root_properties_after.json')==fp.read(root/'properties_before.json'),'Root diagnostic uses different device/runtime')
    require(fp.read(root/'monitor_auth_errors.json')==[],'Monitoring authentication expired')
    for n,h in plan['source_sha256'].items():require(fp.sha256(root/'source_snapshot'/n)==h,'Caller snapshot changed')
    require(fp.read(root/'clock_observer_exit.json')['returncode']==0 and (root/'clock_observation/FINISHED.txt').is_file(),'Clock observer incomplete')
    observations=[json.loads(x) for x in (root/'clock_observation/samples.jsonl').read_text().splitlines()]
    require(len(observations)>=2 and any('ntp_properties' in x for x in observations),'No scoped clock evidence')
    rounds=[];grouped=defaultdict(list)
    for spec in plan['rounds']:
        d=root/spec['id'];q=fp.read(d/'session/summary.json')
        require(spec['command'][0]==identity['path'] and spec['command'][1]==plan['engines'][spec['label']]['path'],'Wrong runner/Engine command binding')
        with (d/'session/batches.csv').open() as f:rows=list(csv.DictReader(f))
        with (d/'session/clocks.csv').open() as f:clocks=list(csv.DictReader(f))
        x=reconcile(q,rows,clocks);require(x['launch']=='enqueue' and x['contexts']==spec['contexts'],'Wrong formal configuration')
        require(fp.read(d/'command.json')==spec['command'] and fp.read(d/'execution.json')['returncode']==0,'Formal command/exit differs')
        require(abs((q['formal_end_unix_ns']-q['formal_start_unix_ns'])/1e6-q['monotonic_duration_ms'])<=100,'Wall-clock discontinuity')
        low=math.ceil(q['formal_start_unix_ns']/1e9+.35)*10**9;high=math.floor(q['formal_end_unix_ns']/1e9-.35)*10**9
        telemetry,process,samples,proc=fp.resource_stats(d,dict(start_unix_ns=low,end_unix_ns=high))
        powers=[fp.read_power_mode(d/f'power_{v}.txt') for v in ['before','after']]
        require(powers[0]==powers[1] and powers[0]['id']==1 and '25W' in powers[0]['name'],'Formal power mode differs')
        x.update(id=spec['id'],label=spec['label'],quality_pass=spec['quality_pass'],power_mode=powers[0],telemetry=telemetry,process=process,formal_resource_window_unix_ns=[low,high]);rounds.append(x)
        grouped[(spec['label'],spec['contexts'])].append(dict(summary=x,rows=rows,clocks=clocks,samples=samples,proc=proc))
    groups={}
    for (label,contexts),values in grouped.items():
        duration=sum(v['summary']['duration_ms'] for v in values);images=sum(v['summary']['images'] for v in values);telemetry=[y for v in values for y in v['samples']];proc=[y for v in values for y in v['proc']]
        groups[f'{label}_c{contexts}']=dict(label=label,contexts=contexts,batch=4,launch='enqueue',quality_pass=values[0]['summary']['quality_pass'],images=images,duration_ms=duration,completed_images_per_second=images*1000/duration,round_ids=[v['summary']['id'] for v in values],
            gpu_batch_span_ms=stats([float(y['gpu_batch_ms']) for v in values for y in v['rows']]),host_submit_to_completion_ms=stats([float(y['host_batch_ms']) for v in values for y in v['rows']]),launch_api_ms=stats([float(y['launch_api_ms']) for v in values for y in v['clocks']]),
            telemetry={k:fp.numeric_stats([y[k] for y in telemetry]) for k in telemetry[0] if k!='epoch_second'},telemetry_samples=len(telemetry),rss_mib=fp.numeric_stats([y['rss_mib'] for y in proc]),strict_interval_failure_count=sum(len(v['summary']['strict_interval_failures']) for v in values))
    profiles={}
    for spec in plan['profiles']:
        d=root/spec['id'];require(fp.read(d/'command.json')==spec['command'] and fp.read(d/'execution.json')['returncode']==0,'Profile failed or differs')
        powers=[fp.read_power_mode(d/f'power_{v}.txt') for v in ['before','after']];require(powers[0]==powers[1] and powers[0]['id']==1,'Profile power mode differs')
        profiles[spec['id']]=dict(label=spec['label'],quality_pass=spec['quality_pass'],profile=fp.profile_layers(fp.read(d/'profile.json'),fp.read(d/'layers.json')),resources=fp.diagnostic_resources(d,fp.read(d/'execution.json')),power_mode=powers[0])
    failures=[dict(round=x['id'],**v) for x in rounds for v in x['strict_interval_failures']];errors=[x['id'] for x in rounds if x['completion_query_errors'] or x['event_repeat_mismatches']]
    result=dict(status='tactic_RAW_data_audited' if not failures and not errors else 'review_required',rounds=rounds,grouped=groups,profiles=profiles,ncu=counter_audit(root,plan),ncu_mapping=fp.read(root/'ncu_mapping_review.json'),strict_interval_failures=failures,event_state_errors=errors,
        secondary_MONOTONIC_observations=[dict(round=x['id'],**v) for x in rounds for v in x['host_clock_observations']],timing_policy=TIMING,raw_artifacts_verified=len(manifest),historical_85_cause_resolved=False,prior_921_cause_resolved=False,video_accepted=False,
        scope=scope or 'Native level3/5 one-factor device-resident comparison. Counter capture is separate and optional; missing/invalid counters remain explicit. Failed-quality candidate timings are diagnostic only.')
    output.mkdir(parents=True,exist_ok=False);fp.write_json(output/'summary.json',result);(output/('TACTIC_RAW_DATA_AUDITED.txt' if not failures and not errors else 'REVIEW_REQUIRED.txt')).write_text('Formal RAW data audit; separate accuracy qualification/counter capability/video requirements still apply.\n')
    require(not failures and not errors,'RAW physical or Event state failure retained');print('Tactic RAW data audited; counters/accuracy/video interpreted separately.')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--result',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();audit(args.result.resolve(),args.output.resolve())
