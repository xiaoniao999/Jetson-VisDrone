"""Offline same-round full-model accounting; no build, inference or counter work."""
from pathlib import Path
from collections import Counter,defaultdict
import json,re,sys
p=Path(__file__).resolve().parents[2];r=p/'outputs/modelopt_m613_20261031_v1'
sys.path.insert(0,str(p/'tools'))
import fp16_engine_profile as fp
from modelopt_precision_budget import native_budget
from modelopt_deep_analysis import category

def read(f):return json.loads(f.read_text())
def write(f,v):
 assert not f.exists(),f
 fp.write_json(f,v)
def summarize(rows):
 by=defaultdict(lambda:dict(entries=0,average_ms=0.))
 for x in rows:by[x['type']]['entries']+=1;by[x['type']]['average_ms']+=x['average_ms']
 return dict(entries=len(rows),average_ms=sum(x['average_ms'] for x in rows),by_type=dict(by))
def triple(x):return '/'.join(f'{x[k]:.3f}' for k in ['minimum','mean','maximum'])
root=r/'full_raw_qualified';phase=r/'full_model';s=read(r/'full_review_independent/summary.json')
assert (r/'full_review_independent/TACTIC_RAW_DATA_AUDITED.txt').is_file()
assert fp.sha256(r/'full_review_independent/summary.json')==fp.sha256(r/'full_host_review/summary.json')==fp.sha256(root/'review/summary.json')
assert len(s['rounds'])==16 and len(s['grouped'])==4 and len(s['profiles'])==2
assert s['status']=='tactic_RAW_data_audited' and not s['strict_interval_failures'] and not s['event_state_errors']
out=r/'full_analysis_review';out.mkdir(exist_ok=False)
quality=read(phase/'quality_summary.json');qr={x['label']:x for x in quality['rows']}
configs=[]
for key,g in s['grouped'].items():
 rounds=[next(x for x in s['rounds'] if x['id']==n) for n in g['round_ids']];t=g['telemetry'];q=qr[g['label']]
 configs.append(dict(id=key,label=g['label'],contexts=g['contexts'],batch=4,launch='enqueue',images=g['images'],batches=sum(x['batches'] for x in rounds),formal_RAW_duration_ms=g['duration_ms'],completed_images_per_second=g['completed_images_per_second'],individual_round_fps=[x['completed_images_per_second'] for x in rounds],round_ids=g['round_ids'],quality_pass=q['quality_pass'],AP_percent=q['AP_percent'],AP50_percent=q['AP50_percent'],gpu_batch_span_ms=g['gpu_batch_span_ms'],host_RAW_batch_submit_to_completion_ms=g['host_submit_to_completion_ms'],launch_api_ms=g['launch_api_ms'],rss_mib=g['rss_mib'],observed_process_lifetime_hwm_max_mib=max(x['process']['observed_lifetime_hwm_mib']['maximum'] for x in rounds),context_device_memory_requirement_bytes=rounds[0]['engine_context_device_memory_requirement_bytes'],system_cpu_temperature_c=t['cpu_temperature_c'],system_gpu_temperature_c=t['gpu_temperature_c'],board_input_power_w=t['board_power_w'],active_cpu_mhz_range=[t['cpu_mhz_min']['minimum'],t['cpu_mhz_max']['maximum']],gpu_mhz_range=[t['gpu_mhz_min']['minimum'],t['gpu_mhz_max']['maximum']],emc_mhz_range=[t['emc_mhz']['minimum'],t['emc_mhz']['maximum']],system_cpu_util_percent=t['cpu_util_percent'],system_gpu_util_percent=t['gpu_util_percent'],system_emc_util_percent=t['emc_util_percent'],system_ram_used_mb=t['ram_used_mb'],system_ram_total_mb=t['ram_total_mb'],telemetry_samples=g['telemetry_samples'],formal_resource_windows_unix_ns=[x['formal_resource_window_unix_ns'] for x in rounds],strict_RAW_physical_failures=g['strict_interval_failure_count'],secondary_MONOTONIC_observations=sum(x['secondary_MONOTONIC_violation_count'] for x in rounds)))
lookup={x['id']:x for x in configs};comparisons=[]
for c in [1,2]:
 a,b=lookup[f'm2_fused_l5_c{c}'],lookup[f'm613_fused_l5_c{c}'];pairs=[]
 for an,bn in zip(a['round_ids'],b['round_ids']):
  x,y=[next(z for z in s['rounds'] if z['id']==n) for n in [an,bn]]
  pairs.append(dict(control_round=an,candidate_round=bn,capacity_ratio=y['completed_images_per_second']/x['completed_images_per_second']))
 deltas={f'{clock}_{tail}_change_ms':b[key][tail+'_ms']-a[key][tail+'_ms'] for clock,key in [('host_RAW','host_RAW_batch_submit_to_completion_ms'),('GPU_span','gpu_batch_span_ms')] for tail in ['mean','p95','p99']}
 capacity_ratio=b['completed_images_per_second']/a['completed_images_per_second']
 passed=b['quality_pass'] and capacity_ratio>1 and all(x['capacity_ratio']>1 for x in pairs) and all(deltas[f'{clock}_{tail}_change_ms']<=0 for clock in ['host_RAW','GPU_span'] for tail in ['p95','p99'])
 comparisons.append(dict(contexts=c,control=a['id'],candidate=b['id'],capacity_ratio=capacity_ratio,capacity_change_percent=(capacity_ratio-1)*100,paired_rounds=pairs,paired_pass_ratios=[x['capacity_ratio'] for x in pairs],all_four_capacity_pairs_improve=all(x['capacity_ratio']>1 for x in pairs),tail_latency_nonregression=all(deltas[f'{clock}_{tail}_change_ms']<=0 for clock in ['host_RAW','GPU_span'] for tail in ['p95','p99']),precision_pass=b['quality_pass'],adoption_criteria_pass=passed,AP_change_pp=b['AP_percent']-a['AP_percent'],mean_RSS_change_mib=b['rss_mib']['mean']-a['rss_mib']['mean'],**deltas))
compute=read(p/'outputs/modelopt_conditional_20261023_v1/variants/noncompute_neck_19/static_budget.json')['compute']
profiles={};engine_accounts={};scope=read(r/'PLAN.json');selected_compute=set(scope['Conv_nodes']);assert len(selected_compute)==32
for label in ['m2_fused_l5','m613_fused_l5']:
 name='profile_'+label;x=s['profiles'][name];prof=x['profile'];native=read(root/name/'layers.json')['Layers'];times={v['name']:v for v in prof['layers']}
 assert set(times)=={v['Name'] for v in native}
 budget=native_budget(native,compute);assert budget['summary']==quality['budgets'][label]
 budget['equivalent_graph_accounting']=dict(original_semantic_MACs=True,inserted_zero_MACs_per_image=206438400,zero_MACs_excluded_from_useful_share=True);write(out/(name+'_native_budget.json'),budget)
 rows=[];groups=defaultdict(list);rf=[];selected_conv=[]
 for i,layer in enumerate(native):
  metadata=re.findall(r'\[ONNX Layer: ([^\]]+)\]',layer.get('Metadata',''));modules=sorted(set(re.findall(r'model\.(\d+)(?:/|\.|\b)',' '.join(metadata))),key=int);basis='exact ONNX metadata'
  if not modules:
   hint=' '.join([layer['Name']]+[v['Name'] for v in layer.get('Inputs',[])]+[v['Name'] for v in layer.get('Outputs',[])]);modules=sorted(set(re.findall(r'model\.(\d+)(?:/|\.|\b)',hint)),key=int);basis='native name/port hint'
  group='+'.join('model.'+v for v in modules) or 'unattributed'
  row=dict(index=i,name=layer['Name'],type=layer['LayerType'],average_ms=times[layer['Name']]['average_ms'],inputs=layer.get('Inputs',[]),outputs=layer.get('Outputs',[]),tactic=layer.get('TacticName'),tactic_value=layer.get('TacticValue'),onnx_metadata=metadata,module_group=group,module_attribution=basis)
  rows.append(row);groups[group].append(row)
  if layer['LayerType']=='Reformat':rf.append(dict(row,category=category(layer)))
  if layer['LayerType'] in ['CaskConvolution','CaskJitConv','CaskGemmConvolution'] and any(n in selected_compute for n in metadata):selected_conv.append(row)
 assert len(selected_conv)==32 and abs(sum(v['average_ms'] for v in rows)-prof['sum_layer_average_ms'])<1e-8
 def hinted(row):return ' '.join([row['name']]+[v['Name']for v in row['inputs']+row['outputs']]+row['onnx_metadata'])
 if label=='m2_fused_l5':
  selected=[]
  for v in rows:
   hint=hinted(v);target=bool(re.search(r'/model\.(6|13)/',hint))
   take=v['type']=='kgen' and target and 'CastCastMulTanhMulAddMulAddCast' in str(v['tactic'])
   take=take or (v['type']=='Reformat' and target and any(z in v['name'] for z in ['DequantizeLinear_clone_1','/Add_output_0_QuantizeLinear','/Concat_output_0_QuantizeLinear_clone_0','CopyNode for Input Tensor 0 to PWN(PWN(']))
   if take:selected.append(v)
  assert len(selected)==32 and sum(v['type']=='Reformat'for v in selected)==24
 else:
  selected=[v for v in rows if v['type']=='PluginV3' and re.search(r'/model\.(6|13)/',v['name']) and 'ResidualPackPlugin'in v['name']]
  assert len(selected)==8
 rf.sort(key=lambda v:v['average_ms'],reverse=True)
 engine_accounts[label]=dict(invocations=prof['invocations'],profile_sum_ms=prof['sum_layer_average_ms'],native_entry_counts=dict(Counter(v['LayerType'] for v in native)),original32Conv_layers=selected_conv,original32Conv_only_sum=summarize(selected_conv),C192_residual_postops=summarize(selected),residual_postop_layers=selected,reformat=summarize(rf),reformat_categories={k:summarize([v for v in rf if v['category']==k])for k in sorted({v['category']for v in rf})},all_reformats=rf,module_groups={k:summarize(v)for k,v in groups.items()},all_native_layers=rows,resources=x['resources'],power_mode=x['power_mode'])
 profiles[name]=dict(label=label,invocations=prof['invocations'],profile_sum_ms=prof['sum_layer_average_ms'],by_type=prof['by_type'],by_module=prof['by_module'],native_mac_budget=budget['summary'],top_layers=prof['layers'][:16],resources=x['resources'],power_mode=x['power_mode'])
a,b=engine_accounts['m2_fused_l5'],engine_accounts['m613_fused_l5'];account=dict(total_profile_delta_ms=b['profile_sum_ms']-a['profile_sum_ms'],eight_C192_postops_delta_ms=b['C192_residual_postops']['average_ms']-a['C192_residual_postops']['average_ms'],original32Conv_only_delta_ms=b['original32Conv_only_sum']['average_ms']-a['original32Conv_only_sum']['average_ms'])
account['all_other_layers_delta_ms']=account['total_profile_delta_ms']-account['eight_C192_postops_delta_ms']-account['original32Conv_only_delta_ms']
module_changes=[dict(group=k,before=a['module_groups'].get(k,dict(entries=0,average_ms=0)),after=b['module_groups'].get(k,dict(entries=0,average_ms=0)),delta_ms=b['module_groups'].get(k,dict(average_ms=0))['average_ms']-a['module_groups'].get(k,dict(average_ms=0))['average_ms'])for k in sorted(set(a['module_groups'])|set(b['module_groups']))];module_changes.sort(key=lambda v:abs(v['delta_ms']),reverse=True)
write(out/'runtime_accounts.json',dict(scope='Independent instrumented full C1 Engine. Partition:32 Conv alone,eight C192 residual postop paths,and all other layers.32 Conv sum is not the complete isolated neighborhood. Native layer fusion cannot isolate primitive cost or C2 critical path.',engines=engine_accounts,module_changes=module_changes,account_ms=account))

warnings={}
for name in [*[x['id'] for x in s['rounds']],*s['profiles']]:
 text=(root/name/'run.log').read_text(errors='replace');warnings[name]=dict(compatibility_warning='different models of devices' in text,error_lines=[line for line in text.splitlines() if 'TensorRT [1]' in line or 'ERROR' in line][:20])
c1=next(x for x in comparisons if x['contexts']==1);c2=next(x for x in comparisons if x['contexts']==2);best_c1=max((x for x in configs if x['contexts']==1 and x['quality_pass']),key=lambda x:x['completed_images_per_second']);best_c2=max((x for x in configs if x['contexts']==2 and x['quality_pass']),key=lambda x:x['completed_images_per_second'])
selected_label='m613_fused_l5' if c1['adoption_criteria_pass'] else 'm2_fused_l5'
selected_c1=lookup[selected_label+'_c1']
result=dict(date='2026-10-31',status='native_m613_C192_full_model_RAW_audited',scope=s['scope'],
 configurations=configs,single_factor_comparisons=comparisons,primary_contexts=1,secondary_contexts=2,
 quality=quality,profiles=profiles,profile_account=account,compatibility_log_review=warnings,
 best_context1_quality_qualified=best_c1,selected_context1_reference=selected_c1,
 context2_capacity_only_best=best_c2,engine_identity=read(phase/'engine_manifest.json'),
 runtime_extensions=read(phase/'runtime_extensions.json'),runner_sha256=read(phase/'runner_identity.json')['sha256'],
 device_properties=read(root/'properties_before.json'),
 actual_measured_batches=sum(x['batches']for x in s['rounds']),actual_measured_images=sum(x['images']for x in s['rounds']),
 raw_artifacts_verified=s['raw_artifacts_verified'],formal_RAW_physical_interval_failures=0,event_state_errors=0,
 secondary_MONOTONIC_observations=len(s['secondary_MONOTONIC_observations']),
 secondary_observation_classification=dict(Counter(x['classification']for x in s['secondary_MONOTONIC_observations'])),
 C1_required_throughput_multiplier_to_60=60/selected_c1['completed_images_per_second'],
 C1_required_throughput_multiplier_to_72=72/selected_c1['completed_images_per_second'],
 power_mode=dict(name='25W',id=1),telemetry_interval_ms=100,
 telemetry_window='Conservative formal interiors ceil(start+0.35s) to floor(end-0.35s),not all iterations.',
 timing_primary='CLOCK_MONOTONIC_RAW',physical_tolerance_ms=.01,
 compatibility_warning_resolved=False,historical_85_cause_resolved=False,prior_921_cause_resolved=False,
 video_accepted=False,long_term_accepted=False,adopt_candidate=c1['adoption_criteria_pass'],
 adopted_contexts=[1]if c1['adoption_criteria_pass']else[],C2_capacity_comparison_pass=c2['adoption_criteria_pass'],
 deployment_replaced=False,extra_zero_MACs_per_image=206438400,useful_INT8_compute_share_unchanged=quality['budgets']['m2_fused_l5']==quality['budgets']['m613_fused_l5'],
 new_hardware_counter_collection=False,parameter_choice=read(phase/'build_plan.json'),
 full_implementation_change_review=dict(Cask_changes=len(read(r/'FULL_PREPARATION_ANALYSIS.json')['full_Cask_implementation_changes']),
    inside_original32Conv=read(r/'FULL_PREPARATION_ANALYSIS.json')['original32Conv_changed_count'],
    outside_original32Conv=read(r/'FULL_PREPARATION_ANALYSIS.json')['outside_original32Conv_changed_count'],
    source_sha256=fp.sha256(r/'FULL_PREPARATION_ANALYSIS.json')),
 sources=dict(independent_summary_sha256=fp.sha256(r/'full_review_independent/summary.json'),
    wrapper_summary_sha256=fp.sha256(r/'full_host_review/summary.json'),raw_manifest_sha256=fp.sha256(root/'artifact_sha256.json'),
    quality_gate_sha256=fp.sha256(phase/'quality_gate.json'),analysis_caller_sha256=fp.sha256(Path(__file__))),
 limitations=['Fixed real residentBatch4,excludes decode/preprocessing/transfers/NMS/batch wait;not video FPS/E2E.',
 'Four short paired rounds/config do not prove significance,long stability or no throttling.',
 'One graph-edit factor;full Builder5 may change Cask implementations and other layouts;actual changes recorded separately;no unique whole-engine/AP attribution to eight Plugins.',
 'Independent C1 fused-layer Profile is instrumented,not primitive/kernel timing or C2 critical-path isolation.',
 'No new NCU/fullCUDA mapping;old static and dynamic evidence retain their original scope.No high-efficiency/DRAM-saturation/maximum-performance claim.',
 'System RAM/load/boardpower and target RSS/HWM are separate;HWM includes startup/warmup;context memory requirement is not isolated GPU allocation peak.',
 'Original precision/RAW/resource guards retained;historical85/921/compatibility/Sanitizer limitations remain open.'])
write(out/'result.json',result)
print(json.dumps(dict(adopt_candidate=result['adopt_candidate'],primary_contexts=1,comparisons=comparisons,
 raw_artifacts=result['raw_artifacts_verified'],profile_account=account),ensure_ascii=False,indent=2))
