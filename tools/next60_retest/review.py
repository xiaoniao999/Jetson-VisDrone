"""Compare the requested repeat with every original round; never select best runs."""
from pathlib import Path
import csv,hashlib,json,sys
P=Path(__file__).resolve().parents[2]
OLD=P/'outputs/modelopt_next60_20261031_v1';R=P/'outputs/modelopt_next60_retest_20261031_v1'
sys.path.insert(0,str(R/'full_model/measurement_callers'))
from modelopt_capacity import stats
LABELS=['m19_fused_l5','m8_m2unary_l5']
read=lambda p:json.loads(p.read_text())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,v):
    with p.open('x')as f:json.dump(v,f,ensure_ascii=False,indent=2)

def comparison(groups,ratios):
    a,b=[groups[k]for k in LABELS]
    delta={f'{metric}_{tail}':b[metric][tail+'_ms']-a[metric][tail+'_ms']
        for metric in ['gpu_batch_span_ms','host_submit_to_completion_ms']for tail in ['mean','p95','p99']}
    tail=all(v<=0 for k,v in delta.items()if k.endswith(('p95','p99')))
    gain=(b['completed_images_per_second']/a['completed_images_per_second']-1)*100
    return dict(reference_FPS=a['completed_images_per_second'],candidate_FPS=b['completed_images_per_second'],
        gain_percent=gain,paired_ratios=ratios,all_pairs_faster=all(x>1 for x in ratios),
        latency_delta_ms=delta,tail_nonregression=tail,candidate_60FPS_reached=b['completed_images_per_second']>=60,
        improvement_gate_pass=gain>0 and all(x>1 for x in ratios)and tail,
        all_60FPS_retest_criteria_pass=b['completed_images_per_second']>=60 and gain>0 and all(x>1 for x in ratios)and tail)

def main():
    entry=read(R/'ENTRY_FROZEN.json')
    for n,h in entry['files_sha256'].items():assert sha(R/n)==h,n
    for n,h in entry['host_entry_files_sha256'].items():assert sha(P/n)==h,n
    seal=read(OLD/'RESULT_FROZEN.json')
    assert sha(OLD/'RESULT_FROZEN.json')==read(R/'RETEST_PLAN.json')['parent_result_seal_sha256']
    for n,h in seal['files_sha256'].items():assert sha(OLD/n)==h,n
    for group in ['public_sources_sha256','public_results_sha256','original_core_sha256']:
        for n,h in seal[group].items():assert sha(P/n)==h,n
    sessions={};pooled={k:dict(images=0,duration_ms=0,gpu=[],host=[],rounds=[])for k in LABELS};ratios=[]
    oldplan=read(OLD/'formal_pull/plan.json')
    for name,base in [('original',OLD),('repeat',R)]:
        paths=[base/'formal_pull/review/summary.json',base/'full_host_review/summary.json',base/'full_review_independent/summary.json']
        hashes=[sha(p)for p in paths];assert len(set(hashes))==1
        s=read(paths[-1]);assert s['status']=='tactic_RAW_data_audited'and not s['strict_interval_failures']and not s['event_state_errors']
        plan=read(base/'formal_pull/plan.json')
        for key in ['engines','configurations','quality_gate','runner_sha256','source_sha256','runtime_extension_assets','timing_policy','minimum_batches','minimum_duration_ms','warmup_ms']:
            assert plan[key]==oldplan[key],key
        for n in ['properties_before.json','policy_before.json']:
            assert read(base/'formal_pull'/n)==read(OLD/'formal_pull'/n),n
        assert len(s['rounds'])==8 and len(s['profiles'])==2
        groups={k:s['grouped'][k+'_graph_c1']for k in LABELS};pairs=[]
        for i in range(0,8,2):
            rows={v['label']:v for v in s['rounds'][i:i+2]};pairs.append(rows[LABELS[1]]['completed_images_per_second']/rows[LABELS[0]]['completed_images_per_second'])
        for row in s['rounds']:
            k=row['label'];q=pooled[k]
            with(base/'formal_pull'/row['id']/'session/batches.csv').open()as f:batch=list(csv.DictReader(f))
            assert len(batch)==row['batches']
            q['images']+=row['images'];q['duration_ms']+=row['duration_ms'];q['gpu'] += [float(v['gpu_batch_ms'])for v in batch];q['host'] += [float(v['host_batch_ms'])for v in batch]
            q['rounds'].append(dict(session=name,id=row['id'],FPS=row['completed_images_per_second']))
        sessions[name]=dict(comparison=comparison(groups,pairs),groups=groups,round_FPS=[dict(id=v['id'],label=v['label'],FPS=v['completed_images_per_second'])for v in s['rounds']],audit_sha256=hashes[0],raw_artifacts_verified=s['raw_artifacts_verified'])
        ratios+=pairs
    groups={k:dict(images=v['images'],duration_ms=v['duration_ms'],completed_images_per_second=v['images']*1000/v['duration_ms'],gpu_batch_span_ms=stats(v['gpu']),host_submit_to_completion_ms=stats(v['host']),rounds=v['rounds'])for k,v in pooled.items()}
    combined=comparison(groups,ratios);gate=read(R/'full_model/quality_gate.json');assert all(v['graph']['quality_pass']for v in gate['models'].values())
    report=dict(status='same_engine_user_requested_retest_complete',sessions=sessions,pooled_both_sessions=dict(comparison=combined,groups=groups),
        all_16_rounds_included=True,measured_images=sum(v['images']for v in groups.values()),measured_batches=sum(v['gpu_batch_span_ms']['count']for v in groups.values()),
        unchanged_engine_sha256={k:v['sha256']for k,v in oldplan['engines'].items()},same_thirteen_libraries=True,same_device_and_power_policy=True,
        quality_reused=True,quality_reuse_reason='Exact engines, runner and runtime libraries unchanged; original fresh548 enqueue and Graph quality evidence hash-verified.',
        candidate_quality=gate['models'][LABELS[1]]['graph']['metrics'],original_precision_gates_pass=True,
        raw_or_event_errors=0,best_run_selection=False,deployment_replaced=False,video_accepted=False,
        limitations=['B4 C1 resident model capacity, not end-to-end video FPS.','Two finite sessions do not establish long-duration thermal stability.','Pooled percentiles are recomputed from all raw batch rows, not averaged session percentiles.'])
    write(R/'RETEST_RESULT.json',report);write(P/'docs/results/modelopt-next60-retest-2026-10-31.json',report)
    print(json.dumps(dict(sessions={k:v['comparison']for k,v in sessions.items()},pooled=combined),indent=2))

if __name__=='__main__':main()
