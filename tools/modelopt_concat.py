#!/usr/bin/env python3
"""Isolate one measured Concat/Q boundary without changing learned values/scales."""
from copy import deepcopy
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh

PARENT_SHA = 'c1ae43da6939c9911c7b65ba3ac97bea7a53e99e32fff53f5363aa7cda26c204'
BASE = '/model.2/m.0/'
CONCAT = BASE + 'Concat'
QUANT = BASE + 'Concat_output_0_QuantizeLinear'
INPUT = '/model.2/Split_output_1_QuantizeLinear_Output'
OUTPUT = BASE + 'cv3/act/Mul_output_0_QuantizeLinear_Output'
PLUGIN = 'VisDroneConcatQuantizePack'
DOMAIN = 'jetson_visdrone'
NAMESPACE = 'JetsonVisDrone'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def boundary(model):
    nodes = {n.name: n for n in model.graph.node}
    values = {v.name: nh.to_array(v) for v in model.graph.initializer}
    consumers = {}
    for n in model.graph.node:
        for name in n.input:
            consumers.setdefault(name, []).append(n.name)
    c, q = nodes[CONCAT], nodes[QUANT]
    expected = [BASE + 'm/m.1/Add_output_0', BASE + 'cv2/act/Mul_output_0']
    if c.op_type != 'Concat' or list(c.input) != expected:
        raise ValueError('Concat branch/order changed')
    if {a.name: h.get_attribute_value(a) for a in c.attribute} != {'axis': 1}:
        raise ValueError('Concat axis changed')
    if q.op_type != 'QuantizeLinear' or q.input[0] != c.output[0]:
        raise ValueError('Concat/Q topology changed')
    infos = {v.name: v for v in list(model.graph.input) + list(model.graph.output) + list(model.graph.value_info)}
    for name, dtype, channels in [(x, T.FLOAT16, 48) for x in c.input] + [(q.output[0], T.INT8, 96)]:
        info = infos[name].type.tensor_type
        if info.elem_type != dtype or [d.dim_value for d in info.shape.dim] != [4, channels, 160, 160]:
            raise ValueError('Boundary type/shape changed')
    if consumers[c.output[0]] != [q.name] or consumers[q.output[0]] != [BASE + 'Concat_output_0_DequantizeLinear']:
        raise ValueError('Extra boundary consumer')
    scale, zero = values[q.input[1]], values[q.input[2]]
    if scale.dtype != np.float16 or scale.shape != () or not np.isfinite(scale) or scale <= 0:
        raise ValueError('Unsupported scalar scale')
    if zero.dtype != np.int8 or zero.shape != () or zero.item() != 0:
        raise ValueError('Unsupported zero point')
    dq = nodes[BASE + 'Concat_output_0_DequantizeLinear']
    if not np.array_equal(values[dq.input[1]], scale) or not np.array_equal(values[dq.input[2]], zero):
        raise ValueError('Downstream DQ scale differs')
    return c, q, float(scale)


def rewrite(parent, kind):
    """Q commutes with channel Concat only using its unchanged output scale."""
    model = deepcopy(parent)
    c, q, scale = boundary(model)
    before = {n.name: n.SerializeToString() for n in model.graph.node}
    branch_q = [h.make_node('QuantizeLinear', [source, *q.input[1:]],
                            [BASE + 'concat_branch_' + label + '_q'],
                            name=BASE + 'concat_branch_' + label + '_QuantizeLinear')
                for source, label in zip(c.input, ['residual', 'conv'])]
    if kind == 'commuted':
        replacement = branch_q + [h.make_node('Concat', [x.output[0] for x in branch_q],
                                                list(q.output), name=BASE + 'ConcatQuantized', axis=1)]
    elif kind == 'packed':
        # Preserve the Conv+SiLU+Q opportunity. Residual arithmetic is untouched.
        replacement = [branch_q[1], h.make_node(PLUGIN, [c.input[0], branch_q[1].output[0]],
                         list(q.output), name=BASE + 'ConcatQuantizePackPlugin', domain=DOMAIN,
                         plugin_version='1', plugin_namespace=NAMESPACE, scale=scale)]
    else:
        raise ValueError('Unknown single-factor variant')
    nodes = []
    for n in model.graph.node:
        if n.name == c.name:
            nodes.extend(replacement)
        elif n.name != q.name:
            nodes.append(n)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    keep = [v for v in model.graph.value_info if v.name != c.output[0]]
    del model.graph.value_info[:]
    model.graph.value_info.extend(keep)
    for n in model.graph.node:
        if n.name in before and n.SerializeToString() != before[n.name]:
            raise ValueError('Node outside boundary changed')
    if [v.SerializeToString() for v in parent.graph.initializer] != [v.SerializeToString() for v in model.graph.initializer]:
        raise ValueError('Initializer changed')
    onnx.checker.check_model(model)
    return model


def rename_ports(model, mapping):
    for n in model.graph.node:
        for ports in [n.input, n.output]:
            for i, value in enumerate(ports):
                ports[i] = mapping.get(value, value)
    for v in list(model.graph.input) + list(model.graph.output) + list(model.graph.value_info):
        v.name = mapping.get(v.name, v.name)
    onnx.checker.check_model(model)
    return model


def derive(parent, folder):
    if sha(parent) != PARENT_SHA:
        raise ValueError('Wrong qualified input-packing parent')
    folder.mkdir(exist_ok=False)
    original = onnx.load(str(parent))
    c, q, scale = boundary(original)
    variants = {'reference': original, **{k: rewrite(original, k) for k in ['commuted', 'packed']}}
    for label, model in variants.items():
        if label != 'reference':
            onnx.save(model, str(folder / ('model_' + label + '.onnx')))
        local = onnx.utils.Extractor(model).extract_model([INPUT], [OUTPUT])
        local = rename_ports(local, {INPUT: 'images', OUTPUT: 'out'})
        onnx.save(local, str(folder / ('neighborhood_' + label + '.onnx')))
    prefix = onnx.utils.Extractor(original).extract_model(['images'], [INPUT])
    onnx.save(rename_ports(prefix, {INPUT: 'out'}), str(folder / 'prefix.onnx'))
    # Native oracle for FP16 quantization and channel order; no learned compute.
    oracle = onnx.utils.Extractor(original).extract_model(list(c.input), list(q.output))
    oracle = rename_ports(oracle, {c.input[0]: 'a', c.input[1]: 'b', q.output[0]: 'out'})
    onnx.save(oracle, str(folder / 'concat_reference.onnx'))
    # Boundary fixture keeps Q/DQ context, while all actual residual math is upstream.
    constants = [nh.from_array(np.array(scale, np.float16), name='scale'),
                 nh.from_array(np.array(0, np.int8), name='zero')]
    ns = [h.make_node(PLUGIN, ['a', 'b'], ['packed'], domain=DOMAIN, plugin_version='1',
                      plugin_namespace=NAMESPACE, scale=scale),
          h.make_node('DequantizeLinear', ['packed', 'scale', 'zero'], ['half']),
          h.make_node('QuantizeLinear', ['half', 'scale', 'zero'], ['out'])]
    fixture = h.make_model(h.make_graph(ns, 'concat_pack_fixture',
        [h.make_tensor_value_info('a', T.FLOAT16, [4, 48, 160, 160]),
         h.make_tensor_value_info('b', T.INT8, [4, 48, 160, 160])],
        [h.make_tensor_value_info('out', T.INT8, [4, 96, 160, 160])], initializer=constants),
        opset_imports=[h.make_opsetid('', 21), h.make_opsetid(DOMAIN, 1)], ir_version=10)
    onnx.checker.check_model(fixture)
    onnx.save(fixture, str(folder / 'concat_packed.onnx'))
    result = dict(parent_sha256=sha(parent), parent_engine='qualified packed_l5', scale=scale,
        input_contract='INT8 CHW32 [4,96,160,160] immediately before original DQ and both branches',
        output_contract='INT8 CHW32 [4,96,160,160] after original cv3 Conv/SiLU/Q',
        changed_region=[CONCAT, QUANT], original_residual_arithmetic_unchanged=True,
        all_initializers_unchanged=True, useful_MACs_unchanged=True, extra_zero_MACs=0,
        variants={k: dict(nodes=len(v.graph.node)) for k, v in variants.items()},
        files_sha256={f.name: sha(f) for f in sorted(folder.glob('*.onnx'))})
    (folder / 'derivation.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', type=Path, required=True)
    parser.add_argument('--folder', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(derive(args.parent, args.folder), ensure_ascii=False, indent=2))
