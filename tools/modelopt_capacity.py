#!/usr/bin/env python3
"""Audit native fixed-batch/context capacity separately from real-time video."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import fp16_engine_profile as fp

def require(ok,text):
    if not ok: raise ValueError(text)

def quality_eligible(gate, label, batch, contexts):
    q=gate['models'][label][str(batch)]
    require(q['input_checks_pass'] and q['context_smoke_checked'],'Missing input/context checks')
    return q['quality_pass'] and q['context_checks'][str(contexts)]['pass_check']

def validate_plan(plan):
    expected=[(label,batch,contexts) for batch in [1,2,4] for contexts in [1,2]
              for label in ['fresh_fp16','A','B']]
    actual=[(s['label'],s['batch'],s['contexts']) for s in plan['rounds']]
    require(actual==expected+list(reversed(expected)),'Incomplete/unbalanced capacity matrix')
    require(len({s['id'] for s in plan['rounds']})==36,'Duplicate capacity round IDs')
    require([(s['label'],s['batch']) for s in plan['profiles']]==
            [(label,batch) for label in ['fresh_fp16','A','B'] for batch in [1,2,4]],'Wrong separate Profile matrix')
    for s in plan['rounds']:
        eligible=quality_eligible(plan['quality_gate'],s['label'],s['batch'],s['contexts'])
        require(s['quality_pass']==eligible,'Performance plan promoted failed quality')
        require(eligible or plan['diagnostic_quality_failed_allowed'],'Unlabelled quality-failed diagnostic')

def stats(values):
    x=sorted(values);require(bool(x) and all(math.isfinite(v) and v>=0 for v in x),'Invalid latency samples')
    return dict(count=len(x),minimum_ms=x[0],mean_ms=statistics.mean(x),
                p50_ms=x[math.ceil(len(x)*.5)-1],p95_ms=x[math.ceil(len(x)*.95)-1],
                p99_ms=x[math.ceil(len(x)*.99)-1],maximum_ms=x[-1])

def reconcile(summary,rows):
    require(summary['scope']=='device_resident_capacity_not_video','Wrong measurement scope')
    batch=summary['batch'];contexts=summary['contexts'];n=summary['measured_batches']
    require(batch in [1,2,4] and contexts in [1,2] and n>=400,'Batch/context/count changed')
    require(summary['measured_images']==n*batch and len(rows)==n,'Wrong image or batch count')
    require({int(x['job']) for x in rows}==set(range(n)),'Missing/duplicate batch jobs')
    require(summary['engine_load_count']==1 and summary['poll_sleep_us']==50,'Runtime settings differ')
    require(summary['nvtx_verbosity']=='none' and summary['profiler_enabled'] is False and summary['cuda_graph'] is False,
            'Instrumented or changed runtime cannot enter formal capacity')
    aux=summary['engine_aux_streams_per_context'];memory=summary['engine_context_device_memory_requirement_bytes']
    require(type(aux) is int and aux>=0 and type(memory) is int and memory>0,'Missing engine runtime observations')
    require(summary['warmup_batches']>=50 and summary['warmup_ms']>=2000,'Insufficient warmup')
    start=summary['formal_start_monotonic_ns'];end=summary['formal_end_monotonic_ns']
    require(end>start and summary['duration_ms']>=10000,'Insufficient formal duration')
    require(abs((end-start)/1e6-summary['duration_ms'])<.001,'Formal duration differs')
    gpu=[];host=[];intervals={i:[] for i in range(contexts)};failures=[]
    for row in rows:
        c=int(row['context']);require(c in intervals,'Unexpected execution context')
        a=int(row['submit_monotonic_ns']);b=int(row['complete_monotonic_ns'])
        require(start<=a<b<=end,'Job outside formal loop')
        g=float(row['gpu_batch_ms']);h=float(row['host_batch_ms'])
        require(math.isfinite(g) and g>0 and abs(h-(b-a)/1e6)<.000001,'Invalid GPU/CPU interval')
        if g-h>.01:failures.append(dict(job=int(row['job']),event_minus_wall_ms=g-h))
        intervals[c].append((a,b));gpu.append(g);host.append(h)
    for entries in intervals.values():
        entries.sort();require(entries and all(a[1]<=b[0] for a,b in zip(entries,entries[1:])), 'Context reused before completion')
    fps=n*batch*1000/summary['duration_ms']
    require(math.isclose(fps,summary['completed_images_per_second'],rel_tol=1e-10),'Throughput differs')
    return dict(batch=batch,contexts=contexts,batches=n,images=n*batch,duration_ms=summary['duration_ms'],
        engine_aux_streams_per_context=aux,engine_context_device_memory_requirement_bytes=memory,
        completed_images_per_second=fps,gpu_batch_span_ms=stats(gpu),host_submit_to_completion_ms=stats(host),
        per_context_batches={str(k):len(v) for k,v in intervals.items()},strict_interval_failures=failures,
        video_accepted=False,
        interpretation='Completed image count divided by whole formal wall interval including drain. Concurrent GPU spans overlap and are not summed or inverted to infer aggregate throughput. Latencies are batch service observations, not video end-to-end.')

def audit(root,output):
    manifest=fp.read(root/'artifact_sha256.json')
    for name,h in manifest.items():require(fp.sha256(root/name)==h,'Raw artifact changed: '+name)
    plan=fp.read(root/'plan.json');validate_plan(plan);rounds=[];groups={}
    require(fp.sha256(root/'quality_gate.json')==plan['quality_gate_sha256'] and
            fp.read(root/'quality_gate.json')==plan['quality_gate'],'Copied quality gate differs')
    identity=fp.read(root/'runner_identity.json')
    require(identity['sha256']==plan['runner_sha256']==plan['quality_gate']['runner_sha256'],
            'Runner is not qualified by the copied gate')
    require(identity['source_sha256']==plan['quality_gate']['source_sha256'],'Qualified sources differ')
    require({f.name for f in (root/'source_snapshot').iterdir() if f.is_file()}==set(plan['source_sha256']),
            'Caller snapshot coverage differs')
    for name,h in plan['source_sha256'].items():
        require(fp.sha256(root/'source_snapshot'/name)==h,'Copied caller source differs: '+name)
    require(fp.read(root/'assets_before.json')==fp.read(root/'assets_after.json'),'Assets changed')
    require(fp.read(root/'policy_before.json')==fp.read(root/'policy_after.json'),'Clock policy changed')
    require(fp.read(root/'full_device_properties_before.json')==fp.read(root/'full_device_properties_after.json'),'Device properties changed')
    require(fp.read(root/'monitor_auth_errors.json')==[],'Monitoring authentication failed')
    for spec in plan['rounds']:
        d=root/spec['id'];q=fp.read(d/'session/summary.json')
        with (d/'session/batches.csv').open() as f:rows=list(csv.DictReader(f))
        result=reconcile(q,rows);require(result['batch']==spec['batch'] and result['contexts']==spec['contexts'],'Wrong matrix member')
        command=fp.read(d/'command.json');require(command==spec['command'],'Command differs')
        require(fp.read(d/'execution.json')['returncode']==0,'Runtime failed')
        epoch_start=q['formal_start_unix_ns'];epoch_end=q['formal_end_unix_ns']
        require(abs((epoch_end-epoch_start)/1e6-q['duration_ms'])<=100,'Wall/monotonic discrepancy')
        lower=math.ceil(epoch_start/1e9+.35)*10**9
        upper=math.floor(min(epoch_end/1e9,epoch_start/1e9+q['duration_ms']/1000)-.35)*10**9
        telemetry,process,samples,proc=fp.resource_stats(d,dict(start_unix_ns=lower,end_unix_ns=upper))
        power=[fp.read_power_mode(d/f'power_{s}.txt') for s in ['before','after']]
        require(power[0]==power[1] and power[0]['id']==1 and '25W' in power[0]['name'],'Power mode differs')
        result.update(id=spec['id'],label=spec['label'],quality_pass=spec['quality_pass'],
            formal_resource_window_unix_ns=[lower,upper],
            telemetry=telemetry,process=process,power_mode=power[0])
        rounds.append(result);key=f"{spec['label']}_batch{spec['batch']}_context{spec['contexts']}"
        group=groups.setdefault(key,dict(label=spec['label'],batch=spec['batch'],contexts=spec['contexts'],quality_pass=spec['quality_pass'],
            engine_aux_streams_per_context=result['engine_aux_streams_per_context'],
            engine_context_device_memory_requirement_bytes=result['engine_context_device_memory_requirement_bytes'],
            images=0,duration_ms=0,round_ids=[],gpu=[],host=[],samples=[],process=[]))
        group['images']+=result['images'];group['duration_ms']+=result['duration_ms'];group['round_ids'].append(spec['id'])
        require(group['engine_aux_streams_per_context']==result['engine_aux_streams_per_context'] and
                group['engine_context_device_memory_requirement_bytes']==result['engine_context_device_memory_requirement_bytes'],
                'Engine runtime observations changed across passes')
        group['gpu'].extend(float(x['gpu_batch_ms']) for x in rows);group['host'].extend(float(x['host_batch_ms']) for x in rows)
        group['samples'].extend(samples);group['process'].extend(proc)
    for group in groups.values():
        group['completed_images_per_second']=group['images']*1000/group['duration_ms']
        group['gpu_batch_span_ms']=stats(group.pop('gpu'));group['host_submit_to_completion_ms']=stats(group.pop('host'))
        samples=group.pop('samples');proc=group.pop('process')
        group['telemetry']={k:fp.numeric_stats([x[k] for x in samples]) for k in samples[0] if k!='epoch_second'}
        group['rss_mib']=fp.numeric_stats([x['rss_mib'] for x in proc]);group['resource_sample_count']=len(samples)
    profiles={}
    for spec in plan['profiles']:
        d=root/spec['id'];require(fp.read(d/'command.json')==spec['command'],'Profile command differs')
        execution=fp.read(d/'execution.json');require(execution['returncode']==0,'Profile failed')
        layer=fp.profile_layers(fp.read(d/'profile.json'),fp.read(d/'layers.json'))
        resources=fp.diagnostic_resources(d,execution)
        profiles[spec['id']]=dict(label=spec['label'],batch=spec['batch'],
            quality_pass=quality_eligible(plan['quality_gate'],spec['label'],spec['batch'],1),profile=layer,resources=resources)
    output.mkdir(parents=True,exist_ok=False)
    failures=[dict(round=x['id'],**v) for x in rounds for v in x['strict_interval_failures']]
    traces=fp.read(root/'nsight_review.json')
    summary=dict(status='capacity_data_audited' if not failures else 'review_required',rounds=rounds,grouped=groups,profiles=profiles,
        nsight_diagnostics=traces,
        raw_artifacts_verified=len(manifest),strict_interval_failures=failures,video_accepted=False,
        historical_85_cause_resolved=False,quality_gate_sha256=plan['quality_gate_sha256'],
        caveats=['Fixed distinct real inputs preloaded in device buffers; excludes decode/preprocessing/NMS and per-request transfers.',
          'Batch/context capacity is not four-stream real-time video FPS or video end-to-end P95/P99.',
          'Per-context GPU intervals can overlap; aggregate throughput uses whole formal wall duration.',
          'RSS is process memory; system RAM/load/power are shared. HWM includes startup/warmup.',
          'Two short balanced passes do not establish statistical significance, long-term stability or no throttling.'])
    fp.write_json(output/'summary.json',summary)
    (output/('CAPACITY_DATA_AUDITED.txt' if not failures else 'REVIEW_REQUIRED.txt')).write_text('Capacity scope only; video acceptance and historical timing cause remain separate.\n')
    require(not failures,'New interval anomalies retained; review required')
    print('Capacity data audited:',len(rounds),'rounds;',len(groups),'configurations; no video acceptance.')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--result',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    a=parser.parse_args();audit(a.result.resolve(),a.output.resolve())
