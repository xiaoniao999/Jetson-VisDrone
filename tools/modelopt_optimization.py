#!/usr/bin/env python3
"""Portable audit for one-factor graph/tiling experiments; old failures stay immutable."""
import argparse,csv,math
from pathlib import Path
from collections import defaultdict
import fp16_engine_profile as fp
from modelopt_capacity import stats,require

def eligible(gate,label,launch,contexts):
    q=gate['models'].get(label,{}).get(launch,{})
    return q.get('quality_pass') is True and q.get('input_checks_pass') is True and q.get('context_checks',{}).get(str(contexts),{}).get('pass_check') is True

def validate_plan(plan):
    require(plan['scope']=='native_one_factor_graph_tiling_not_video','Wrong optimization scope')
    require(plan['timing_policy']=={'version':2,'primary':'CLOCK_MONOTONIC_RAW','physical_interval_tolerance_ms':.01,'MONOTONIC':'retained_secondary_observations'},'Undeclared clock policy')
    configs=plan['configurations'];keys=[(v['label'],v['launch'],v['contexts']) for v in configs]
    require(keys and len(keys)==len(set(keys)),'Empty/duplicate configuration')
    rounds=plan['rounds'];actual=[(v['label'],v['launch'],v['contexts']) for v in rounds]
    require(actual==keys+list(reversed(keys)) and len({v['id'] for v in rounds})==len(rounds),'Incomplete/unbalanced matrix')
    for x in rounds:
        require(x['batch']==4 and x['contexts'] in [1,2] and x['launch'] in ['enqueue','graph'],'Unsupported matrix member')
        require(eligible(plan['quality_gate'],x['label'],x['launch'],x['contexts']),'Failed or missing quality qualification')
    require(plan['minimum_batches']==400 and plan['minimum_duration_ms']==10000 and plan['warmup_ms']==2000,'Formal settings changed')

def reconcile(q,rows,clocks):
    require(q['scope']=='device_resident_optimization_not_video','Wrong measurement scope')
    require(q['timing_version']==2 and q['timing_primary'].startswith('CLOCK_MONOTONIC_RAW;'),'RAW-primary clock version missing')
    n=q['measured_batches'];batch=q['batch'];contexts=q['contexts'];launch=q['launch_mode']
    require(n>=400 and batch==4 and contexts in [1,2] and launch in ['enqueue','graph'],'Wrong count/batch/context/mode')
    require(q['cuda_graph']==(launch=='graph') and q['paired_clocks'] is True,'Launch/clock evidence differs')
    require(q['trace_range']=='off' and q['nvtx_verbosity']=='none' and q['profiler_enabled'] is False,'Diagnostic trace entered formal capacity')
    require(q['engine_load_count']==1 and q['poll_sleep_us']==50 and q['engine_aux_streams_per_context']==0,'Runtime settings differ')
    require(q['engine_context_device_memory_requirement_bytes']>0,'Missing context allocation requirement')
    require(q['measured_images']==n*batch and len(rows)==len(clocks)==n,'Incomplete image/batch/clock data')
    require({int(x['job']) for x in rows}==set(range(n)),'Missing/duplicate job')
    require({int(x['job']) for x in clocks}==set(range(n)),'Missing/duplicate clock record')
    require(q['warmup_batches']>=50 and q['warmup_ms']>=2000,'Insufficient warmup')
    a=q['formal_start_monotonic_ns'];b=q['formal_end_monotonic_ns'];ar=q['formal_start_raw_ns'];br=q['formal_end_raw_ns']
    require(b>a and br>ar and q['duration_ms']>=10000,'Insufficient formal duration')
    require(abs((b-a)/1e6-q['monotonic_duration_ms'])<.001 and abs((br-ar)/1e6-q['duration_ms'])<.001 and abs((br-ar)/1e6-q['raw_duration_ms'])<.001,'Formal duration differs')
    require(math.isclose(n*batch*1e9/(b-a),q['monotonic_completed_images_per_second'],rel_tol=1e-10),'MONOTONIC throughput differs')
    require(math.isclose(n*batch*1e9/(br-ar),q['raw_completed_images_per_second'],rel_tol=1e-10) and q['raw_completed_images_per_second']==q['completed_images_per_second'],'RAW throughput differs')
    lookup={int(x['job']):x for x in clocks};gpu=[];host=[];mono=[];raw=[];rawlower=[];api=[];deltas=[];brackets=[];rates=[];frequencies=[]
    intervals={c:[] for c in range(contexts)};failures=[];clock_observations=[];queries=[];repeats=[]
    for row in rows:
        job=int(row['job']);c=int(row['context']);x=lookup[job];require(c in intervals and int(x['context'])==c,'Context differs')
        m0=int(row['submit_monotonic_ns']);m1=int(row['complete_monotonic_ns'])
        require(a<=m0<m1<=b and int(x['mono_start_ns'])==m0 and int(x['mono_end_ns'])==m1,'MONOTONIC job boundaries differ')
        r0=int(x['raw_start_ns']);r1=int(x['raw_end_ns']);ri0=int(x['raw_start_inner_ns']);ri1=int(x['raw_end_inner_ns'])
        require(ar<=r0<=ri0<ri1<=r1<=br,'RAW inner/outer boundaries invalid')
        counter=(int(x['cnt_end'])-int(x['cnt_start']))*1000/int(x['cnt_hz']);require(counter>0,'ARM counter reversed')
        g=float(row['gpu_batch_ms']);h=float(row['host_batch_ms']);hm=float(row['host_monotonic_batch_ms']);r=(r1-r0)/1e6;lower=(ri1-ri0)/1e6;uncertainty=r-lower
        require(math.isfinite(g) and g>0 and abs(hm-(m1-m0)/1e6)<1e-6 and abs(h-lower)<1e-6 and g==float(x['event_ms']),'Invalid GPU/clock sample')
        require(int(x['adjtimex_return'])>=0,'Read-only adjtimex unavailable')
        launchMs=float(x['launch_api_ms']);require(math.isfinite(launchMs) and 0<=launchMs<=r,'Invalid launch API interval')
        if int(x['after_completion_query'])!=0:queries.append(job)
        if g!=float(x['event_repeat_ms']):repeats.append(job)
        violation=dict(job=job,context=c,event_minus_MONOTONIC_ms=g-hm,event_minus_RAW_inner_ms=g-lower,event_minus_RAW_outer_ms=g-r,event_minus_ARM_counter_ms=g-counter,
            RAW_edge_uncertainty_ms=uncertainty,RAW_inner_minus_MONOTONIC_ms=lower-hm)
        if g-lower>.01 or g-r>.01 or g-counter>.01:failures.append(violation)
        if g-hm>.01:
            # A tight lower RAW bracket prevents host preemption at a clock read from hiding Event error.
            fits=uncertainty<=.01 and g<=lower+.01 and g<=counter+.01 and abs(r-counter)<=.01
            clock_observations.append(dict(violation,classification='Event fits tight RAW/ARM bounds while MONOTONIC is shorter' if fits else 'Not explained by measured host clock rate alone',
                NTP_cause_proven=False,frequency_scaled_ppm=int(x['frequency_scaled_ppm']),offset=int(x['offset']),status=int(x['status'])))
        intervals[c].append((m0,m1,r0,r1));gpu.append(g);host.append(h);mono.append(hm);raw.append(r);rawlower.append(lower);api.append(launchMs)
        deltas.append(r-hm);brackets.append(uncertainty);rates.append((hm/r-1)*1e6);frequencies.append(int(x['frequency_scaled_ppm'])/65536)
    for v in intervals.values():
        v.sort();require(v and all(x[1]<=y[0] and x[3]<=y[2] for x,y in zip(v,v[1:])),'Context reused before completion')
    return dict(batch=batch,contexts=contexts,launch=launch,batches=n,images=n*batch,duration_ms=q['duration_ms'],raw_duration_ms=q['raw_duration_ms'],
        completed_images_per_second=q['completed_images_per_second'],raw_completed_images_per_second=q['raw_completed_images_per_second'],
        gpu_batch_span_ms=stats(gpu),host_submit_to_completion_ms=stats(host),MONOTONIC_submit_to_completion_ms=stats(mono),RAW_outer_submit_to_completion_ms=stats(raw),RAW_inner_span_ms=stats(rawlower),launch_api_ms=stats(api),
        RAW_minus_MONOTONIC_ms=fp.numeric_stats(deltas),RAW_edge_uncertainty_ms=stats(brackets),MONOTONIC_to_RAW_relative_rate_ppm=fp.numeric_stats(rates),adjtimex_frequency_ppm=fp.numeric_stats(frequencies),
        strict_interval_failures=failures,host_clock_observations=clock_observations,secondary_MONOTONIC_violation_count=len(clock_observations),completion_query_errors=queries,event_repeat_mismatches=repeats,
        engine_context_device_memory_requirement_bytes=q['engine_context_device_memory_requirement_bytes'],engine_aux_streams_per_context=0,
        per_context_batches={str(c):len(v) for c,v in intervals.items()},video_accepted=False)

def audit(root,output):
    manifest=fp.read(root/'artifact_sha256.json')
    for n,h in manifest.items():require(fp.sha256(root/n)==h,'Raw artifact changed: '+n)
    plan=fp.read(root/'plan.json');validate_plan(plan);gate=fp.read(root/'quality_gate.json');identity=fp.read(root/'runner_identity.json')
    require(gate==plan['quality_gate'] and fp.sha256(root/'quality_gate.json')==plan['quality_gate_sha256'],'Quality gate differs')
    require(identity['sha256']==gate['runner_sha256']==plan['runner_sha256'],'Runner/gate identity differs')
    require(identity['source_sha256']==gate['source_sha256'] and identity['new_source_sha256']==gate['new_source_sha256'],'Qualified source identity differs')
    require(fp.read(root/'assets_before.json')==fp.read(root/'assets_after.json'),'Measurement assets changed')
    require(fp.read(root/'policy_before.json')==fp.read(root/'policy_after.json'),'Frequency policy changed')
    require(fp.read(root/'properties_before.json')==fp.read(root/'properties_after.json'),'Device/runtime changed')
    require(fp.read(root/'monitor_auth_errors.json')==[],'Telemetry authentication failed')
    for n,h in plan['source_sha256'].items():require(fp.sha256(root/'source_snapshot'/n)==h,'Caller source changed: '+n)
    require(fp.read(root/'clock_observer_exit.json')['returncode']==0 and (root/'clock_observation/FINISHED.txt').is_file(),'Clock observer incomplete')
    observations=[__import__('json').loads(line) for line in (root/'clock_observation/samples.jsonl').read_text().splitlines()]
    require(len(observations)>=2 and any('ntp_properties' in x for x in observations),'Missing scoped clock/NTP observations')
    rounds=[];grouped=defaultdict(list)
    for spec in plan['rounds']:
        d=root/spec['id'];q=fp.read(d/'session/summary.json')
        with (d/'session/batches.csv').open() as f:rows=list(csv.DictReader(f))
        with (d/'session/clocks.csv').open() as f:clocks=list(csv.DictReader(f))
        x=reconcile(q,rows,clocks)
        require(x['launch']==spec['launch'] and x['contexts']==spec['contexts'],'Wrong experiment member')
        require(fp.read(d/'command.json')==spec['command'] and fp.read(d/'execution.json')['returncode']==0,'Runtime command/exit differs')
        require(abs((q['formal_end_unix_ns']-q['formal_start_unix_ns'])/1e6-q['monotonic_duration_ms'])<=100,'Wall/MONOTONIC discrepancy')
        low=math.ceil(q['formal_start_unix_ns']/1e9+.35)*10**9;high=math.floor(q['formal_end_unix_ns']/1e9-.35)*10**9
        telemetry,process,samples,proc=fp.resource_stats(d,dict(start_unix_ns=low,end_unix_ns=high))
        power=[fp.read_power_mode(d/f'power_{v}.txt') for v in ['before','after']]
        require(power[0]==power[1] and power[0]['id']==1 and '25W' in power[0]['name'],'Power mode differs')
        x.update(id=spec['id'],label=spec['label'],power_mode=power[0],telemetry=telemetry,process=process,formal_resource_window_unix_ns=[low,high]);rounds.append(x)
        grouped[(spec['label'],spec['launch'],spec['contexts'])].append(dict(summary=x,rows=rows,clocks=clocks,samples=samples,proc=proc))
    groups={}
    for (label,launch,contexts),v in grouped.items():
        duration=sum(x['summary']['duration_ms'] for x in v);rduration=sum(x['summary']['raw_duration_ms'] for x in v);images=sum(x['summary']['images'] for x in v)
        telemetry=[y for x in v for y in x['samples']];process=[y for x in v for y in x['proc']]
        groups[f'{label}_{launch}_c{contexts}']=dict(label=label,launch=launch,contexts=contexts,batch=4,images=images,duration_ms=duration,raw_duration_ms=rduration,
            completed_images_per_second=images*1000/duration,raw_completed_images_per_second=images*1000/rduration,round_ids=[x['summary']['id'] for x in v],
            gpu_batch_span_ms=stats([float(y['gpu_batch_ms']) for x in v for y in x['rows']]),host_submit_to_completion_ms=stats([float(y['host_batch_ms']) for x in v for y in x['rows']]),
            launch_api_ms=stats([float(y['launch_api_ms']) for x in v for y in x['clocks']]),
            telemetry={k:fp.numeric_stats([y[k] for y in telemetry]) for k in telemetry[0] if k!='epoch_second'},telemetry_samples=len(telemetry),rss_mib=fp.numeric_stats([y['rss_mib'] for y in process]),
            strict_interval_failure_count=sum(len(x['summary']['strict_interval_failures']) for x in v))
    profiles={}
    for spec in plan['profiles']:
        d=root/spec['id'];require(fp.read(d/'command.json')==spec['command'],'Profile command differs');ex=fp.read(d/'execution.json');require(ex['returncode']==0,'Profile failed')
        powers=[fp.read_power_mode(d/f'power_{s}.txt') for s in ['before','after']];require(powers[0]==powers[1] and powers[0]['id']==1,'Profile mode differs')
        profiles[spec['id']]=dict(label=spec['label'],profile=fp.profile_layers(fp.read(d/'profile.json'),fp.read(d/'layers.json')),resources=fp.diagnostic_resources(d,ex),power_mode=powers[0])
    failures=[dict(round=x['id'],**f) for x in rounds for f in x['strict_interval_failures']]
    errors=[dict(round=x['id'],queries=x['completion_query_errors'],repeats=x['event_repeat_mismatches']) for x in rounds if x['completion_query_errors'] or x['event_repeat_mismatches']]
    output.mkdir(parents=True,exist_ok=False);s=dict(status='optimization_RAW_data_audited' if not failures and not errors else 'review_required',rounds=rounds,grouped=groups,profiles=profiles,
        strict_interval_failures=failures,secondary_MONOTONIC_observations=[dict(round=x['id'],**v) for x in rounds for v in x['host_clock_observations']],timing_policy=plan['timing_policy'],event_state_errors=errors,raw_artifacts_verified=len(manifest),historical_85_cause_resolved=False,prior_921_cause_resolved=False,
        nsight=fp.read(root/'nsight_review.json'),video_accepted=False,scope='Device-resident fixed-batch one-factor controls; excludes decode/preprocess/transfers/NMS. No video or long-term acceptance.')
    fp.write_json(output/'summary.json',s);(output/('OPTIMIZATION_RAW_DATA_AUDITED.txt' if not failures and not errors else 'REVIEW_REQUIRED.txt')).write_text('RAW-primary physical interval audit only; secondary MONOTONIC observations retained; historical causes and video acceptance stay separate.\n')
    require(not failures and not errors,'Strict clock/event observations retained; review required')
    print('Optimization data audited:',len(rounds),'rounds; no video acceptance.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--result',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();audit(a.result.resolve(),a.output.resolve())
