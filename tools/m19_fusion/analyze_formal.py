"""Evaluate measured single-factor effects and the combined change in the 2x2 study."""
from pathlib import Path
import json,hashlib,collections,re,sys
P=Path(__file__).resolve().parents[2];R=P/'outputs/modelopt_m19_20261031_v1';D=R/'full_model';RAW=R/'formal_pull'
read=lambda f:json.loads(f.read_text())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
def write(f,v):
    with f.open('x')as out:json.dump(v,out,indent=2)
def main():
    assert sha(RAW/'review/summary.json')==sha(R/'full_host_review/summary.json')==sha(R/'full_review_independent/summary.json')
    s=read(R/'full_review_independent/summary.json');assert s['status']=='tactic_RAW_data_audited'and not s['strict_interval_failures']and not s['event_state_errors']
    assert len(s['rounds'])==16 and len(s['grouped'])==4 and len(s['profiles'])==2
    configs={}
    for key,g in s['grouped'].items():
        assert g['contexts']==1 and g['quality_pass'] and len(g['round_ids'])==4
        rounds=[next(x for x in s['rounds']if x['id']==n)for n in g['round_ids']]
        configs[key]=dict(g,individual_round_fps=[x['completed_images_per_second']for x in rounds],formal_resource_windows_unix_ns=[x['formal_resource_window_unix_ns']for x in rounds])
    pairs=[('model_only','m613_fused_l5_enqueue_c1','m19_fused_l5_enqueue_c1'),('graph_only_control','m613_fused_l5_enqueue_c1','m613_fused_l5_graph_c1'),('graph_only_candidate','m19_fused_l5_enqueue_c1','m19_fused_l5_graph_c1'),('combined_two_factors','m613_fused_l5_enqueue_c1','m19_fused_l5_graph_c1')]
    comparisons=[]
    for name,ak,bk in pairs:
        a,b=configs[ak],configs[bk];ratios=[y/x for x,y in zip(a['individual_round_fps'],b['individual_round_fps'])]
        deltas={f'{key}_{tail}':b[key][tail+'_ms']-a[key][tail+'_ms']for key in ['gpu_batch_span_ms','host_submit_to_completion_ms']for tail in ['mean','p95','p99']}
        ratio=b['completed_images_per_second']/a['completed_images_per_second'];tail=all(v<=0 for k,v in deltas.items()if k.endswith(('p95','p99')))
        comparisons.append(dict(name=name,control=ak,candidate=bk,capacity_ratio=ratio,capacity_change_percent=(ratio-1)*100,paired_ratios=ratios,all_four_pairs_faster=all(x>1 for x in ratios),tail_nonregression=tail,latency_delta_ms=deltas,adoption_criteria_pass=b['quality_pass']and ratio>1 and all(x>1 for x in ratios)and tail))
    base='m613_fused_l5_enqueue_c1';eligible=[base]+[x['candidate']for x in comparisons if x['control']==base and x['adoption_criteria_pass']]
    selected=max(eligible,key=lambda k:configs[k]['completed_images_per_second']);chosen=configs[selected]
    profiles={}
    for name,x in s['profiles'].items():
        native=read(RAW/name/'layers.json')['Layers'];times={v['name']:v['average_ms']for v in x['profile']['layers']};assert set(times)=={v['Name']for v in native}
        rows=[];modules=collections.defaultdict(float)
        for layer in native:
            metadata=re.findall(r'\[ONNX Layer: ([^\]]+)\]',layer.get('Metadata',''));hint=' '.join(metadata) or ' '.join([layer['Name']]+[v['Name']for v in layer.get('Inputs',[])+layer.get('Outputs',[])])
            found=sorted(set(re.findall(r'model\.(\d+)(?:/|\.|\b)',hint)),key=int);module='+'.join('model.'+v for v in found)or'unattributed'
            row=dict(name=layer['Name'],type=layer['LayerType'],average_ms=times[layer['Name']],module=module,metadata=metadata,inputs=layer.get('Inputs',[]),outputs=layer.get('Outputs',[]),tactic=layer.get('TacticName'),tactic_value=layer.get('TacticValue'));rows.append(row);modules[module]+=row['average_ms']
        profiles[name]=dict(label=x['label'],sum_layer_ms=sum(times.values()),native_entry_counts=dict(collections.Counter(v['LayerType']for v in native)),module_ms=dict(modules),all_native_layers=rows,scope='Separate instrumented enqueue Profile, not Graph formal capacity')
    quality=read(D/'quality_summary.json');engine=read(D/'engine_manifest.json')[chosen['label']]
    result=dict(status='native_model19_graph_2x2_formal_RAW_reviewed',scope=s['scope'],configurations=configs,comparisons=comparisons,selected_configuration=selected,selected=chosen,selected_engine=engine,quality=quality,profiles=profiles,formal_60FPS_reached=chosen['completed_images_per_second']>=60,remaining_capacity_ms_per_B4=max(0,4000/chosen['completed_images_per_second']-4000/60),actual_measured_batches=sum(x['batches']for x in s['rounds']),actual_measured_images=sum(x['images']for x in s['rounds']),strict_RAW_failures=0,event_state_errors=0,raw_artifacts_verified=s['raw_artifacts_verified'],secondary_MONOTONIC_observations=len(s['secondary_MONOTONIC_observations']),device_properties=read(RAW/'properties_before.json'),runtime_extensions=read(D/'runtime_extensions.json'),runner_identity=read(D/'runner_identity.json'),source_summary_sha256=sha(R/'full_review_independent/summary.json'),no_precision_gates_lowered=True,C2_capacity_accepted=False,video_accepted=False,deployment_replaced=False,full_implementation_review_sha256=sha(R/'FULL_PREPARATION_ANALYSIS.json'))
    write(R/'FULL_RESULT.json',result)
    print(json.dumps(dict(selected=selected,FPS=chosen['completed_images_per_second'],formal_60FPS_reached=result['formal_60FPS_reached'],comparisons=comparisons),indent=2))
if __name__=='__main__':main()
