#!/usr/bin/env python3
"""Replace one original-width residual's arithmetic with a scale-bound PluginV3."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh, TensorProto as T

PARENT_SHA = 'b38fb5ddd9e8c3cb7e2824f71b969949a686ca63e113a2962fba5f0e1735e224'
BLOCK = '/model.2/m.0/m/m.0'
PLUGIN = 'VisDroneResidualQuantize'
DOMAIN = 'jetson_visdrone'
NAMESPACE = 'JetsonVisDrone'
PLUGIN_VERSION = '2'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def derive(parent, output):
    if sha(parent) != PARENT_SHA:
        raise ValueError('Wrong frozen parent ONNX')
    model = onnx.load(str(parent))
    original = {n.name: n.SerializeToString() for n in model.graph.node}
    nodes = {n.name: n for n in model.graph.node}
    values = {v.name: nh.to_array(v) for v in model.graph.initializer}
    sig = nodes[BLOCK + '/cv2/act/Sigmoid']
    mul = nodes[BLOCK + '/cv2/act/Mul']
    add = nodes[BLOCK + '/Add']
    quant = nodes[BLOCK + '/Add_output_0_QuantizeLinear']
    dequant = nodes['/model.2/m.0/cv1/act/Mul_output_0_DequantizeLinear']
    if list(mul.input) != [sig.input[0], sig.output[0]] or list(add.input) != [dequant.output[0], mul.output[0]] or quant.input[0] != add.output[0]:
        raise ValueError('Residual topology changed')
    consumers = {}
    for n in model.graph.node:
        for i in n.input:
            consumers.setdefault(i, []).append(n.name)
    for n, expected in [(sig, mul.name), (mul, add.name), (add, quant.name)]:
        if consumers[n.output[0]] != [expected]:
            raise ValueError('Intermediate has additional consumer')
    scales = []
    for n in [dequant, quant]:
        s, z = values[n.input[1]], values[n.input[2]]
        if s.dtype != np.float16 or s.size != 1 or not np.isfinite(s).all() or not (s > 0).all() or z.dtype != np.int8 or z.size != 1 or z.item() != 0:
            raise ValueError('Only positive scalar FP16 scales with symmetricINT8 zero are supported')
        scales.append(float(s.item()))
    removed = {x.name for x in [sig, mul, add, quant]}
    plugin = h.make_node(PLUGIN, [sig.input[0], dequant.input[0]], list(quant.output),
        name=BLOCK + '/ResidualQuantizePlugin', domain=DOMAIN,
        plugin_version=PLUGIN_VERSION, plugin_namespace=NAMESPACE,
        residual_scale=scales[0], output_scale=scales[1])
    new = []
    for n in model.graph.node:
        if n.name == quant.name:
            new.append(plugin)
        elif n.name not in removed:
            new.append(n)
    del model.graph.node[:]
    model.graph.node.extend(new)
    model.opset_import.append(h.make_opsetid(DOMAIN, 1))
    dead = {o for n in [sig, mul, add] for o in n.output}
    value_info = [v for v in model.graph.value_info if v.name not in dead]
    del model.graph.value_info[:]
    model.graph.value_info.extend(value_info)
    onnx.checker.check_model(model)
    if any(n.SerializeToString() != original[n.name] for n in model.graph.node if n.name in original):
        raise ValueError('Unexpected change outside selected arithmetic')
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    onnx.save(model, str(output))
    return dict(scope='One original48-channel residual; same Conv weights, MACs, quantization scales and FP32 external contract. One Q is absorbed into the Plugin, downstreamDQ retained.',
        parent_sha256=sha(parent), candidate_sha256=sha(output), removed_nodes=sorted(removed),
        plugin_node=plugin.name, plugin_inputs=list(plugin.input), plugin_outputs=list(plugin.output),
        residual_scale=scales[0], output_scale=scales[1], all_initializers_unchanged=True,
        original_nodes=len(original), candidate_nodes=len(model.graph.node),
        logical_compute_MACs_unchanged=True, added_zero_MACs=0,
        numeric_policy='Measured native Myelin: FP32 SiLU, FP16 residual DQ and FP16 Add output round. Actual native subgraph equality and fullval remain mandatory gates.')


def fixtures(folder, rs=0.0406494140625, os=0.04254150390625):
    folder.mkdir(exist_ok=False)
    inputs = [h.make_tensor_value_info('x', T.FLOAT16, [4,48,160,160]),
              h.make_tensor_value_info('r', T.INT8, [4,48,160,160])]
    outputs = [h.make_tensor_value_info('out', T.INT8, [4,48,160,160])]
    constants = [nh.from_array(np.array(v, dtype=d), name=n) for n,v,d in
                 [('rs',rs,np.float16),('os',os,np.float16),('z',0,np.int8)]]
    nodes = [h.make_node('DequantizeLinear',['r','rs','z'],['skip']),
             h.make_node('Sigmoid',['x'],['sig']), h.make_node('Mul',['x','sig'],['silu']),
             h.make_node('Add',['skip','silu'],['sum']), h.make_node('QuantizeLinear',['sum','os','z'],['out'])]
    plugin = h.make_node(PLUGIN,['x','r'],['plugin_raw'],domain=DOMAIN,plugin_version=PLUGIN_VERSION,
        plugin_namespace=NAMESPACE,residual_scale=rs,output_scale=os)
    # trtexec's default INT8 dynamic-range helper requires explicit Q/DQ context
    # when stronglyTyped is used. The real network already has downstream DQ.
    # This fixture-only Q(DQ(INT8)) roundtrip is identity for the frozen scale.
    plugin_nodes = [plugin, h.make_node('DequantizeLinear',['plugin_raw','os','z'],['plugin_half']),
                    h.make_node('QuantizeLinear',['plugin_half','os','z'],['out'])]
    for name, ns, cs, opsets in [('reference',nodes,constants,[h.make_opsetid('',21)]),
            ('plugin',plugin_nodes,constants,[h.make_opsetid('',21),h.make_opsetid(DOMAIN,1)])]:
        model = h.make_model(h.make_graph(ns,name,inputs,outputs,initializer=cs),opset_imports=opsets,ir_version=10)
        onnx.checker.check_model(model)
        onnx.save(model,str(folder/(name+'.onnx')))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--fixtures',type=Path,required=True)
    a=parser.parse_args()
    result=derive(a.parent,a.output)
    fixtures(a.fixtures,result['residual_scale'],result['output_scale'])
    (a.output.parent/'derivation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False,indent=2))
