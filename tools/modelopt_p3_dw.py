#!/usr/bin/env python3
"""Current Detect P3 DW/FP16 SiLU evidence and full original ten-Conv scope.

This module extracts unchanged graphs and records hypotheses, not a candidate.
It retains the old producer/other-consumer boundary and FP16 semantics.
"""
from pathlib import Path
import hashlib,json
import numpy as np
import onnx
from onnx import helper,numpy_helper
from modelopt_concat import rename_ports
from modelopt_p3 import INPUTS,OUTPUTS,SHAPES,TYPES

PARENT_SHA='c350331855cece986323f29a9f5e0edac851f9c88a04f5ba644d5fb157c5abd7'
TARGET='/model.23/cv3.0/cv3.0.0/cv3.0.0.0/conv/Conv'
ACT=TARGET.removesuffix('/conv/Conv')+'/act/'
PW='/model.23/cv3.0/cv3.0.0/cv3.0.0.1/conv/Conv'

def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def write(f,x):
    f=Path(f);assert not f.exists(),f
    f.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')

def derive(parent,folder,profile_native,profile_resources):
    assert sha(parent)==PARENT_SHA,'Current accepted s2d graph required'
    m=onnx.load(str(parent));onnx.checker.check_model(m)
    nodes={n.name:n for n in m.graph.node};initial={t.name:t for t in m.graph.initializer}
    infos={v.name:v for v in [*m.graph.input,*m.graph.output,*m.graph.value_info]}
    attrs={a.name:helper.get_attribute_value(a) for a in nodes[TARGET].attribute}
    assert attrs==dict(dilations=[1,1],group=384,kernel_shape=[3,3],pads=[1,1,1,1],strides=[1,1])
    for name,shape,dtype in zip(INPUTS+OUTPUTS,SHAPES,TYPES):
        t=infos[name].type.tensor_type
        assert t.elem_type==dtype and [d.dim_value for d in t.shape.dim]==shape,name
    folder=Path(folder);folder.mkdir(exist_ok=False)
    local=onnx.utils.Extractor(m).extract_model(INPUTS,OUTPUTS)
    assert all(n.SerializeToString()==nodes[n.name].SerializeToString() for n in local.graph.node)
    assert all(t.SerializeToString()==initial[t.name].SerializeToString() for t in local.graph.initializer)
    convs=[n.name for n in local.graph.node if n.op_type=='Conv'];assert len(convs)==10 and TARGET in convs and PW in convs
    original_names={n.name for n in local.graph.node}
    rename_ports(local,dict(zip(INPUTS+OUTPUTS,['a','b','cls','reg','neck'])))
    onnx.checker.check_model(local);onnx.save(local,str(folder/'neighborhood.onnx'))
    # Primitive FP16 graph is an oracle plan only. No claim that its native kernel
    # is identical to the deployed Myelin kernel until actual ISA is compared.
    raw=nodes[TARGET].output[0];activated=nodes[ACT+'Mul'].output[0]
    assert infos[raw].type.tensor_type.elem_type==infos[activated].type.tensor_type.elem_type==onnx.TensorProto.FLOAT16
    silu=onnx.utils.Extractor(m).extract_model([raw],[activated]);rename_ports(silu,{raw:'a',activated:'out'})
    assert [n.op_type for n in silu.graph.node]==['Sigmoid','Mul']
    onnx.checker.check_model(silu);onnx.save(silu,str(folder/'silu_oracle.onnx'))
    weightq=next(n for n in m.graph.node if n.output[0]=='model.23.cv3.0.0.0.conv.weight_QuantizeLinear_Output')
    w=numpy_helper.to_array(initial[weightq.input[0]]);ws=numpy_helper.to_array(initial[weightq.input[1]]);wz=numpy_helper.to_array(initial[weightq.input[2]])
    dq=nodes['P3EntryLayout_DequantizeLinear'];xs=numpy_helper.to_array(initial[dq.input[1]]);xz=numpy_helper.to_array(initial[dq.input[2]])
    assert w.shape==(384,1,3,3) and w.dtype==np.float16 and ws.shape==(384,) and np.isfinite(w).all() and np.all(ws>0)
    assert xs.size==1 and np.all(xz==0) and np.all(wz==0)
    tensors=[dq.output[0],raw,nodes[ACT+'Sigmoid'].output[0],activated]
    dtype_flow={name:infos[name].type.tensor_type.elem_type for name in tensors};assert set(dtype_flow.values())=={10}
    matches={node:[x for x in profile_native if node in x['onnx_metadata']] for node in [TARGET,ACT+'Sigmoid',ACT+'Mul',PW]}
    assert all(len(v)==1 for v in matches.values()) and matches[ACT+'Sigmoid']==matches[ACT+'Mul']
    target,activation,consumer=[matches[n][0] for n in [TARGET,ACT+'Mul',PW]]
    assert target['type']=='CaskConvolution' and activation['type']=='kgen'
    chain=[x for x in profile_native if target['index']<=x['index']<=consumer['index']]
    assert len([x for x in chain if x['type']=='NoOp'])==2 and all(x['average_ms']==0 for x in chain if x['type']=='NoOp')
    selected=[x for x in profile_native if original_names.intersection(x['onnx_metadata'])]
    shared=[dict(name=x['name'],outside_metadata=sorted(set(x['onnx_metadata'])-original_names)) for x in selected if set(x['onnx_metadata'])-original_names]
    n,c,h,wid=4,384,80,80;elements=n*c*h*wid
    ledger=dict(elements_per_B4=elements,semantic_DW_MACs_B4=elements*9,input_INT8_bytes=elements,weight_INT8_slots=384*9,source_weight_bytes=w.nbytes,bias_source_bytes=768,DW_half_output_bytes=elements*2,SiLU_half_output_bytes=elements*2,
        ideal_separate_payload_bytes=elements+384*9+elements*2+elements*2+elements*2,
        ideal_fused_payload_bytes=elements+384*9+elements*2,
        potential_intermediate_write_plus_read_bytes=elements*4,
        zero_copy_NoOp_savings_claim_allowed=False,
        theoretical_integer_accumulator_abs_bound=9*128*128,
        native_integer_accumulation_proven=False,
        actual_DRAM_or_memory_bound_claim_allowed=False,
        native_DW_activation_fused=False,
        recovered_time_not_inferred_from_payload=True,
        source_weight_scale_dtype=str(ws.dtype),input_scale_dtype=str(xs.dtype),input_scale=float(xs.reshape(-1)[0]),weight_scale_min=float(ws.min()),weight_scale_max=float(ws.max()))
    result=dict(status='current_parent_P3_DW_scope_graph_and_budget_qualified',parent_graph_sha256=PARENT_SHA,original_Conv_count=10,original_Conv_nodes=convs,source_inputs=INPUTS,source_outputs=OUTPUTS,all_nodes_weights_scales_byteexact=True,no_graph_intervention=True,candidate_selected=False,target=TARGET,target_attrs=attrs,onnx_dtype_flow=dtype_flow,weight_quantization_axis={a.name:helper.get_attribute_value(a) for a in weightq.attribute},current_context_chain=chain,
        full_Profile_selected_layer_set=dict(entries=len(selected),average_ms=sum(x['average_ms'] for x in selected),shared_metadata=shared,scope='Full-engine instrumented layer-set budget only. Cross-boundary metadata retained;not standalone10Conv timing or unique primitive sum.'),
        profile_resources=profile_resources,ledger=ledger,
        graphs={f.name:sha(f) for f in folder.glob('*.onnx')},
        semantic_unknowns=['Native quantized DW accumulator/dequantization/bias evaluation order','Native FP16 store rounding before SiLU','Actual Myelin SiLU FP32/FP16 intermediate DAG and rounding','Whether a native fused tactic can retain those boundaries','Actual DW/Silu kernels,register/shared/warp/ISA/traffic'],
        native_silu_oracle_not_yet_qualified=True,
        limitations=['Original C48 residual Plugin is not a proof for this grouped DW or unary SiLU.','The two Reformatting names are NoOp,not removable copies.','Do not infer Tensor Core usage or bandwidth dominance from INT8 formats.','Complete ten-Conv source scope remains fixed for any candidate local screen.'])
    write(folder/'derivation.json',result);return result
