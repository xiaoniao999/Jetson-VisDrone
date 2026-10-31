#!/usr/bin/env python3
"""Offline ONNX/QDQ/native-layer adjacency audit; uses existing profile accounting.

Native tensor names can denote aliases/slices. Connections below retain all named
matches and mark shape differences, rather than inventing a contiguous allocation.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

import numpy as np
import onnx
from onnx import numpy_helper as nh
import fp16_engine_profile as fp
from modelopt_quantization_analysis import pair_index


def dtype(fmt):
    s=fmt.lower()
    for key,kind in [('int8','INT8'),('fp16','FP16'),('half','FP16'),('fp32','FP32'),('float','FP32')]:
        if key in s:return kind
    return 'unknown'


def category(layer):
    a,b=layer['Inputs'][0],layer['Outputs'][0]
    x,y=dtype(a['Format/Datatype']),dtype(b['Format/Datatype'])
    if x!=y:return x+'_to_'+y
    return 'same_'+x+('_description_copy' if a['Format/Datatype']==b['Format/Datatype'] else '_layout')


def audit(project, study):
    graph=project/'outputs/modelopt_capacity_20261025_v1/graphs/B/batch4/model.onnx'
    assert fp.sha256(graph)=='b38fb5ddd9e8c3cb7e2824f71b969949a686ca63e113a2962fba5f0e1735e224'
    m=onnx.load(str(graph));onnx.checker.check_model(m)
    arrays={i.name:nh.to_array(i) for i in m.graph.initializer}
    producers={o:n for n in m.graph.node for o in n.output};consumers=defaultdict(list)
    for n in m.graph.node:
        for i in n.input:consumers[i].append(n.name)
    shapes={v.name:[d.dim_value if d.HasField('dim_value') else d.dim_param for d in v.type.tensor_type.shape.dim]
            for v in list(m.graph.input)+list(m.graph.output)+list(m.graph.value_info)}
    pairs=pair_index(m);by_output={v['output']:v for v in pairs}
    for v in pairs:
        q=next(n for n in m.graph.node if n.name==v['q']);scale=arrays[q.input[1]]
        v.update(shape=shapes.get(v['source']),scale_dtype=str(scale.dtype),scale_shape=list(scale.shape),
                 scale_values=scale.reshape(-1).tolist(),zero_point_dtype=str(arrays[q.input[2]].dtype))
    profdir=project/'outputs/modelopt_shmem_20261026_v1/pulled/measurement/profile_default_l5'
    inspection=fp.read(profdir/'layers.json');layers=inspection['Layers']
    profile=fp.profile_layers(fp.read(profdir/'profile.json'),inspection)
    times={r['name']:r for r in profile['layers']};named=defaultdict(list);metadata=defaultdict(list)
    for idx,l in enumerate(layers):
        for o in l.get('Outputs',[]):named[o['Name']].append((idx,l,o))
        for n in re.findall(r'\[ONNX Layer: ([^\]]+)\]',l.get('Metadata','')):metadata[n].append(idx)
    def linked(t,idx,upstream):
        matches=[]
        for j,l in enumerate(layers):
            if (upstream and j>=idx) or (not upstream and j<=idx):continue
            ports=l.get('Outputs' if upstream else 'Inputs',[])
            for port in ports:
                if port['Name']==t['Name']:
                    matches.append(dict(index=j,name=l['Name'],type=l['LayerType'],shape=port.get('Dimensions'),
                        format=port.get('Format/Datatype'),same_shape=port.get('Dimensions')==t.get('Dimensions'),
                        match='native_name; shape mismatch may be alias/slice',onnx_nodes=re.findall(r'\[ONNX Layer: ([^\]]+)\]',l.get('Metadata',''))))
        if not matches and upstream and t['Name'] in producers:
            n=producers[t['Name']]
            for j in metadata.get(n.name,[]):
                if j<idx:matches.append(dict(index=j,name=layers[j]['Name'],type=layers[j]['LayerType'],match='exact ONNX producer metadata',onnx_nodes=[n.name]))
        return matches
    reformats=[];module_rows=defaultdict(list)
    for idx,l in enumerate(layers):
        t=times[l['Name']];names=re.findall(r'\[ONNX Layer: ([^\]]+)\]',l.get('Metadata',''))
        mods=sorted(set(re.findall(r'model\.(\d+)(?:/|\.|\b)',' '.join(names))),key=int);attribution='metadata'
        if not mods:
            hint=' '.join([l['Name']]+[x['Name'] for x in l.get('Inputs',[])]+[x['Name'] for x in l.get('Outputs',[])])
            mods=sorted(set(re.findall(r'model\.(\d+)(?:/|\.|\b)',hint)),key=int);attribution='native names/aliases hint'
        group='+'.join('model.'+x for x in mods) or 'unattributed'
        module_rows[group].append(dict(name=l['Name'],type=l['LayerType'],average_ms=t['average_ms'],attribution=attribution))
        if l['LayerType']!='Reformat':continue
        row=dict(rank=0,index=idx,name=l['Name'],average_ms=t['average_ms'],reported_average_ms=t['reported_average_ms'],
            percentage=t['average_ms']/profile['sum_layer_average_ms']*100,category=category(l),inputs=l['Inputs'],outputs=l['Outputs'],
            upstream=[x for a in l['Inputs'] for x in linked(a,idx,True)],downstream=[x for a in l['Outputs'] for x in linked(a,idx,False)],
            onnx_metadata=names,module_group_hint=group,
            constraint='Format description alone does not expose allocation offsets/strides. Same precision/shape/format is not proof of redundancy.')
        if row['category'].startswith('same_'):
            row['opportunity']='Investigate alias/concat placement and adjacent layouts; test total neighborhood cost, never remove by type equality alone.'
        else:row['opportunity']='Respect calibrated scales and sensitivity boundary; commute/fuse only when semantic conditions hold, otherwise a quantization change needs new quality acceptance.'
        reformats.append(row)
    reformats.sort(key=lambda x:x['average_ms'],reverse=True)
    for i,v in enumerate(reformats,1):v['rank']=i
    assert len(reformats)==130 and all(x['name'] in times for x in reformats)
    grouped=[]
    for k in sorted(set(x['category'] for x in reformats)):
        rows=[x for x in reformats if x['category']==k]
        grouped.append(dict(category=k,count=len(rows),average_ms=sum(x['average_ms'] for x in rows)))
    grouped.sort(key=lambda x:x['average_ms'],reverse=True)
    def boundary(t,chain=()):
        if t in by_output:
            v=by_output[t]
            return dict(q=v['q'],scale_dtype=v['scale_dtype'],scale_values=v['scale_values'],through_ops=list(chain),weight=v['weight'])
        n=producers.get(t)
        if n and n.op_type in ['Reshape','Transpose','Split','Slice','Identity'] and len(chain)<8:return boundary(n.input[0],chain+(n.op_type,))
        return dict(unquantized_or_noncommuting_source=n.name if n else t,through_ops=list(chain))
    joins=[]
    for n in m.graph.node:
        if n.op_type not in ['Add','Concat','MatMul']:continue
        ins=[boundary(i) for i in n.input if i not in arrays and (i not in producers or producers[i].op_type!='Constant')]
        scales=[(x['scale_dtype'],x['scale_values']) for x in ins if 'q' in x and not x['weight']]
        all_quantized=bool(ins) and len(scales)==len(ins)
        joins.append(dict(name=n.name,op=n.op_type,inputs=ins,all_inputs_quantized=all_quantized,
                          equal_quantization_scales=all_quantized and len(scales)>1 and all(x==scales[0] for x in scales)))
    direct=[p['q'] for p in pairs if p['source'] in producers and producers[p['source']].op_type=='DequantizeLinear']
    intervention=fp.read(project/'outputs/modelopt_conditional_20261023_v1/variants/noncompute_neck_19_outer_weight_closure/intervention.json')
    sensitive=intervention['removed_pairs'];assert len(sensitive)==83 and sum(v['weight'] for v in sensitive)==24
    budgets=fp.read(project/'outputs/modelopt_shmem_20261026_v1/analysis_review/profile_default_l5_native_budget.json')
    native_summary=fp.read(project/'docs/results/modelopt-shmem-performance-2026-10-26.json')
    modules=sorted([dict(group=k,average_ms=sum(v['average_ms'] for v in rows),
                         percentage=sum(v['average_ms'] for v in rows)/profile['sum_layer_average_ms']*100,
                         reformat_ms=sum(v['average_ms'] for v in rows if v['type']=='Reformat'),layers=rows)
                    for k,rows in module_rows.items()],key=lambda x:x['average_ms'],reverse=True)
    records=dict(status='offline_graph_engine_analysis_complete',date='2026-10-27',graph_sha256=fp.sha256(graph),
        engine=native_summary['engine_identity']['default_l5'],profile_invocations=profile['invocations'],
        profile_layer_sum_ms=profile['sum_layer_average_ms'],profile_source=str(profdir.relative_to(project)),
        profile_input_sha256={n:fp.sha256(profdir/n) for n in ['layers.json','profile.json']},
        profile_scope=native_summary['profiles']['profile_default_l5']['scope'],profile_resources=native_summary['profiles']['profile_default_l5']['resources'],
        power_mode=native_summary['power_mode'],operator_counts=dict(Counter(n.op_type for n in m.graph.node)),
        native_layer_counts=dict(Counter(n['LayerType'] for n in layers)),reformat_categories=grouped,reformats=reformats,
        module_costs=modules,quantization_pairs=pairs,quantization_pair_counts=dict(weights=sum(p['weight'] for p in pairs),activations=sum(not p['weight'] for p in pairs)),
        direct_DQ_Q_chains=direct,join_boundary_scales=joins,sensitivity_preserved_removed_pairs=sensitive,
        native_original_MAC_budget=budgets['summary'],FP16_compute_nodes=[x for x in budgets['compute'] if x['native_status']=='fp16_input_weight_formats'],
        full_native_layers=layers,full_onnx_nodes=[dict(name=n.name,op=n.op_type,inputs=list(n.input),outputs=list(n.output)) for n in m.graph.node],
        ncu_selected_results=native_summary['selected_counter_results'],ncu_mechanism=native_summary['mechanism_review'],
        interpretation=['ONNX nodes, fused native layers and actual selected CUDA functions are separate objects.',
            'No direct DQ-Q chain found; equal-scale attention reshape patterns were already native NoOp in prior audit.',
            'model.2 residual48-channel branches have real packing/alias/FP16 pointwise boundaries. Padding64 is a testable hypothesis, not a proven cause or speedup.',
            'model.3/model.5 dense INT8 Conv are real compute costs; model.5 selected NCU Tensor activity is high despite low warp occupancy.',
            'The model.0 input pack32 path is a concrete secondary fusion opportunity but small in whole-Engine terms.',
            'Sensitive FP16 neck/head positions are empirical quality fallbacks; removing those Q/DQ boundaries is not a semantics-preserving reformat cleanup.',
            'Inspector type/shape descriptions omit allocation alias/stride details; unresolved edges stay explicit.'],
        limitations=['Separate trtexec C1 profile, not application C2 service or video FPS.','Only selected kernels have NCU data; no whole-model DRAM/ISA claim.','Native name hints are heuristic; cross-module attribution is not unique primitive isolation.'])
    out=study/'analysis';out.mkdir(exist_ok=False)
    fp.write_json(out/'complete_graph_engine.json',records)
    summary={k:v for k,v in records.items() if k not in ['full_native_layers','full_onnx_nodes','quantization_pairs','sensitivity_preserved_removed_pairs','module_costs','join_boundary_scales']}
    summary['module_costs']=[{k:v for k,v in x.items() if k!='layers'} for x in modules]
    summary['top_reformats']=summary.pop('reformats')[:20]
    summary['full_inventory_path']=str((out/'complete_graph_engine.json').relative_to(project))
    summary['scale_join_summary']=dict(total=len(joins),all_inputs_quantized=sum(x['all_inputs_quantized'] for x in joins),equal_scales=sum(x['equal_quantization_scales'] for x in joins),different_scales=sum(x['all_inputs_quantized'] and len(x['inputs'])>1 and not x['equal_quantization_scales'] for x in joins))
    fp.write_json(out/'summary.json',summary)
    print(json.dumps(dict(status=records['status'],ONNX_nodes=len(m.graph.node),native_layers=len(layers),Reformat=len(reformats),QDQ_pairs=len(pairs),sensitive_removed_pairs=len(sensitive),full_inventory=str(out/'complete_graph_engine.json'))))


def compare_native(project,study,candidate):
    # Match build-time Inspector detail to build-time detail. Runtime Profiles
    # expose concrete formats while build exports can show datatype only.
    control=project/'outputs/modelopt_tactics_20261025_v1/pulled/engines/builder_l5/layers.json'
    sibling=candidate.parent.parent/'profile_default_l5/layers.json'
    if candidate.parent.name.startswith('profile_') and sibling.is_file():control=sibling
    a,b=fp.read(control)['Layers'],fp.read(candidate)['Layers']
    budget=fp.read(project/'outputs/modelopt_shmem_20261026_v1/analysis_review/profile_default_l5_native_budget.json')['compute']
    def index(layers):
        result=defaultdict(list)
        for layer in layers:
            for name in set(re.findall(r'\[ONNX Layer: ([^\]]+)\]',layer.get('Metadata',''))):result[name].append(layer)
        return result
    x,y=index(a),index(b);rows=[]
    for n in budget:
        left,right=x.get(n['name'],[]),y.get(n['name'],[])
        def detail(items):
            return [dict(name=l['Name'],type=l['LayerType'],tactic=l.get('TacticName',''),tactic_value=l.get('TacticValue'),
                inputs=l.get('Inputs',[]),outputs=l.get('Outputs',[]),weights_type=l.get('Weights',{}).get('Type')) for l in items]
        old,new=detail(left),detail(right)
        rows.append(dict(name=n['name'],operator=n['operator'],original_macs=n['macs'],
            in_selected_block=n['name'].startswith('/model.2/m.0/'),
            native_before=old,native_after=new,
            unique_mapping=len(left)==len(right)==1,
            tactic_changed=[v['tactic'] for v in old]!=[v['tactic'] for v in new],
            native_signature_changed=old!=new))
    outside=[x for x in rows if not x['in_selected_block']]
    result=dict(scope='Exact original Conv/MatMul metadata mapping and native signature comparison; not primitive/kernel time or a uniquely isolated graph-change causal effect.',
        control_inspector_sha256=fp.sha256(control),candidate_inspector_sha256=fp.sha256(candidate),
        control_layer_types=dict(Counter(l['LayerType'] for l in a)),candidate_layer_types=dict(Counter(l['LayerType'] for l in b)),
        original_compute_nodes=len(rows),selected_block_compute_nodes=sum(x['in_selected_block'] for x in rows),
        outside_selected_block_tactic_changes=sum(x['tactic_changed'] for x in outside),
        outside_selected_block_native_signature_changes=sum(x['native_signature_changed'] for x in outside),
        unresolved_or_multi_layer_mappings=[x['name'] for x in rows if not x['unique_mapping']],rows=rows,
        attribution_limit='One source-graph factor can alter compiler decisions beyond the selected block. Report all spillover; do not attribute all whole-Engine changes solely to eliminated local copies.')
    target=study/'analysis/native_inspector_comparison.json';assert not target.exists();fp.write_json(target,result)
    print(json.dumps({k:v for k,v in result.items() if k not in ['rows','scope','attribution_limit']}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',type=Path,required=True);p.add_argument('--study',type=Path,required=True)
    p.add_argument('--candidate-inspector',type=Path)
    a=p.parse_args()
    if a.candidate_inspector:compare_native(a.project.resolve(),a.study.resolve(),a.candidate_inspector.resolve())
    else:audit(a.project.resolve(),a.study.resolve())
