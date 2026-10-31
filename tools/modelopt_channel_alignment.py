#!/usr/bin/env python3
"""Zero-channel embedding for one fixed ModelOpt B C3 sub-block, not training.

Original channels, learned values, quantization scales and boundaries are audited.
Extra logical zero MACs are reported separately from the original useful budget.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper as nh
from visdrone_contract import sha256, write_json

PARENT_SHA='b38fb5ddd9e8c3cb7e2824f71b969949a686ca63e113a2962fba5f0e1735e224'
BLOCK='/model.2/m.0/'


def require(ok,msg):
    if not ok:raise ValueError(msg)


def derive(model):
    original=model;result=copy.deepcopy(model)
    p={o:n for n in original.graph.node for o in n.output}
    ini={v.name:v for v in original.graph.initializer};arrays={k:nh.to_array(v) for k,v in ini.items()}
    use={}
    for n in original.graph.node:
        for i in n.input:use.setdefault(i,set()).add(n.name)
    convs=[n for n in original.graph.node if n.op_type=='Conv' and n.name.startswith(BLOCK)]
    require(len(convs)==7,'Expected seven local Conv nodes')
    changed={};records=[]
    for n in convs:
        attr={a.name:onnx.helper.get_attribute_value(a) for a in n.attribute}
        require(attr.get('group',1)==1 and attr['strides']==[1,1],'Only audited dense stride1 Conv supported')
        dq=p.get(n.input[1]);require(dq is not None and dq.op_type=='DequantizeLinear','Weight DQ missing')
        q=p.get(dq.input[0]);require(q is not None and q.op_type=='QuantizeLinear','Weight Q missing')
        weight=q.input[0];w=arrays[weight];bias=n.input[2];b=arrays[bias]
        require(w.dtype==np.float16 and b.dtype==np.float16,'Unexpected learned type')
        require(use[weight]=={q.name} and use[bias]=={n.name},'Learned tensors shared outside audited embedding')
        old=list(w.shape)
        if n.name==BLOCK+'cv3/conv/Conv':
            require(old==[96,96,1,1] and b.shape==(96,),'Final projection shape differs')
            nw=np.zeros((96,128,1,1),dtype=w.dtype)
            nw[:,:48]=w[:,:48];nw[:,64:112]=w[:,48:]
            require(np.array_equal(nw[:,:48],w[:,:48]) and np.array_equal(nw[:,64:112],w[:,48:]),'Concat-column map corrupt')
            require(np.count_nonzero(nw[:,48:64])==0 and np.count_nonzero(nw[:,112:])==0,'Nonzero extra input weights')
        else:
            require(old[0]==48 and old[1] in (48,96) and b.shape==(48,),'Hidden Conv shape differs')
            new=old.copy();new[0]=64
            if old[1]==48:new[1]=64
            nw=np.zeros(new,dtype=w.dtype);nw[:48,:old[1]]=w
            nb=np.zeros(64,dtype=b.dtype);nb[:48]=b;changed[bias]=nb
            require(np.array_equal(nw[:48,:old[1]],w) and np.count_nonzero(nw[48:])==0,'Original channel embedding changed')
            require(use[q.input[1]]<= {q.name,dq.name} and use[q.input[2]]<= {q.name,dq.name},'Shared weight quantization parameters')
            axis=next((onnx.helper.get_attribute_value(a) for a in q.attribute if a.name=='axis'),1)
            require(axis==0,'Weight quantization must use output-channel axis')
            # Q and DQ may store separate equal parameter initializers.
            for nd in [q,dq]:
                for ix in [1,2]:
                    key=nd.input[ix];a=arrays[key]
                    require(a.shape==(48,),'Per-channel48 parameters required')
                    require(use[key]<= {q.name,dq.name},'Shared per-channel parameter')
                    tail=np.ones(16,dtype=a.dtype) if ix==1 else np.zeros(16,dtype=a.dtype)
                    na=np.concatenate([a,tail]);require(np.array_equal(na[:48],a),'Original scale entries changed')
                    changed[key]=na
        changed[weight]=nw
        records.append(dict(node=n.name,weight=weight,old_shape=old,new_shape=list(nw.shape),
            original_macs=int(w.size*160*160),padded_logical_macs=int(nw.size*160*160)))
    require(len({x['node'] for x in records})==7,'Repeated Conv')
    # All original activation quantizers are per-tensor, signed and symmetric.
    for n in original.graph.node:
        if n.op_type in ['QuantizeLinear','DequantizeLinear'] and n.name.startswith(BLOCK):
            require(arrays[n.input[1]].size==1 and np.all(arrays[n.input[1]]>0),'Non-scalar activation scale')
            require(np.all(arrays[n.input[2]]==0),'Asymmetric zero point breaks zero invariants')
    for i,v in enumerate(result.graph.initializer):
        if v.name in changed:result.graph.initializer[i].CopyFrom(nh.from_array(changed[v.name],v.name))
    require([n.SerializeToString() for n in result.graph.node]==[n.SerializeToString() for n in original.graph.node],
            'Node operations/boundaries unexpectedly changed')
    # Drop stale inferred shapes only; inference repopulates64/128 hidden widths.
    del result.graph.value_info[:]
    result=onnx.shape_inference.infer_shapes(result,strict_mode=True,data_prop=True)
    onnx.checker.check_model(result,full_check=True)
    require([x.SerializeToString() for x in result.graph.input]==[x.SerializeToString() for x in original.graph.input]
            and [x.SerializeToString() for x in result.graph.output]==[x.SerializeToString() for x in original.graph.output],
            'External bindings changed')
    after={v.name:v for v in result.graph.initializer}
    require(set(after)==set(ini),'Initializer identity set changed')
    require(all(after[k].SerializeToString()==v.SerializeToString() for k,v in ini.items() if k not in changed),
            'Unaffected initializer changed')
    report=dict(scope='One hidden48->64 zero-channel embedding; arithmetic intent, not GPU correctness or speed acceptance',
        block='model.2.m.0',convolutions=records,original_learned_values_mapped_exactly=True,
        unchanged_initializer_count=len(ini)-len(changed),changed_initializer_names=sorted(changed),
        all_operators_and_quantization_boundaries_byte_identical=True,original_scales_preserved=True,
        synthetic_zero_channel_weight_scale=1,external_bindings_identical=True,
        extra_zero_macs_per_image=sum(x['padded_logical_macs']-x['original_macs'] for x in records),
        retrained=False,recalibrated=False,expected_zero_invariant='Zero weights/bias and symmetric quantization keep extra channels zero through Conv, SiLU, Add and Concat; final projection discards/remaps them.')
    return result,report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--parent',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();require(sha256(a.parent)==PARENT_SHA,'Frozen parent graph identity differs')
    m,r=derive(onnx.load(str(a.parent)));a.output.mkdir(parents=True,exist_ok=False)
    onnx.save(m,str(a.output/'model.onnx'))
    r.update(parent_sha256=PARENT_SHA,candidate_sha256=sha256(a.output/'model.onnx'),caller_sha256=sha256(Path(__file__)))
    require(sha256(a.parent)==PARENT_SHA,'Original graph changed')
    write_json(a.output/'derivation.json',r);print(json.dumps({k:r[k] for k in ['block','candidate_sha256','extra_zero_macs_per_image','external_bindings_identical']}))


if __name__=='__main__':main()
