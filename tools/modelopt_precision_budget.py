#!/usr/bin/env python3
"""MAC-weighted precision budgets, with separate graph and native evidence.

Static Q/DQ eligibility is a screening proxy, not measured INT8 utilization.
Native coverage requires exact ONNX metadata attribution and explicit formats;
opaque/fused regions stay unknown instead of being counted as INT8 or FP16.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

from visdrone_contract import sha256, write_json

ONNX_SHA = '0fa60b36521d04ca65b6647dcb12c760f0eb0656dd8f891f41ef9cc458122847'


def require(value, message):
    if not value:
        raise ValueError(message)


def inventory(analysis):
    require(analysis['assets']['onnx']['sha256'] == ONNX_SHA, 'Wrong FLOP reference model')
    rows = [dict(name=r['name'], operator=r['operator'], macs=r['conv_matmul_flops'] // 2)
            for r in analysis['onnx']['nodes_detail'] if r['operator'] in ('Conv', 'MatMul')]
    require(len({r['name'] for r in rows}) == len(rows), 'Duplicate compute name')
    require(sum(r['macs'] for r in rows) * 2 == analysis['onnx']['conv_matmul_flops'],
            'Incomplete MAC attribution')
    return rows


def summarize(rows, key):
    macs = Counter()
    counts = Counter()
    for r in rows:
        macs[r[key]] += r['macs']
        counts[r[key]] += 1
    total = sum(r['macs'] for r in rows)
    require(total > 0, 'Empty compute inventory')
    return dict(total_macs=total, macs_by_status=dict(macs), counts_by_status=dict(counts),
                fraction_by_status={k: v / total for k, v in macs.items()})


def static_budget(model, rows):
    from onnx import numpy_helper
    import numpy as np
    nodes = {n.name: n for n in model.graph.node}
    producers = {o: n for n in model.graph.node for o in n.output}
    initializers = {i.name: i for i in model.graph.initializer}

    def int8_dq(name):
        dq = producers.get(name)
        if dq is None or dq.op_type != 'DequantizeLinear' or len(dq.input) != 3:
            return False
        z = initializers.get(dq.input[2])
        return z is not None and numpy_helper.to_array(z).dtype == np.dtype('int8')

    result = []
    for r in rows:
        n = nodes.get(r['name'])
        require(n is not None and n.op_type == r['operator'], 'Compute identity changed: ' + r['name'])
        eligible = all(int8_dq(i) for i in n.input[:2])
        result.append(dict(r, graph_status='explicit_int8_two_input_eligible' if eligible
                           else 'not_explicit_two_input_int8',
                           dq_inputs=[int8_dq(i) for i in n.input[:2]]))
    return dict(scope='Static two-input signed INT8 Q/DQ eligibility; not native execution or speed',
                summary=summarize(result, 'graph_status'), compute=result)


def native_status(layer, operator):
    """Input and stored-weight formats corroborate Conv precision, not ISA counts."""
    if operator != 'Conv' or 'conv' not in layer.get('LayerType', '').lower():
        return 'opaque_or_mixed'
    idx = layer.get('ConvXAsActInputIdx', -1)
    idx = idx if isinstance(idx, int) and idx >= 0 else 0
    inputs = layer.get('Inputs', [])
    if idx >= len(inputs):
        return 'opaque_or_mixed'
    data = inputs[idx].get('Format/Datatype', '').lower()
    weight = str(layer.get('Weights', {}).get('Type', '')).lower()
    if re.search(r'\bint8\b', data) and weight == 'int8':
        return 'int8_input_weight_formats'
    if re.search(r'\bhalf\b|\bfp16\b', data) and weight in ('half', 'fp16'):
        return 'fp16_input_weight_formats'
    if re.search(r'\bfloat\b|\bfp32\b', data) and weight in ('float', 'fp32'):
        return 'fp32_input_weight_formats'
    return 'opaque_or_mixed'


def native_budget(layers, rows):
    consumers = {}
    for index, layer in enumerate(layers):
        # Metadata is exact: a Conv name prefix must never match another Conv.
        names = set(re.findall(r'\[ONNX Layer: ([^\]]+)\]', layer.get('Metadata', '')))
        for name in names:
            consumers.setdefault(name, []).append(index)
    result = []
    for r in rows:
        matches = consumers.get(r['name'], [])
        if len(matches) == 1:
            layer = layers[matches[0]]
            status = native_status(layer, r['operator'])
        else:
            status = 'unattributed' if not matches else 'ambiguous_multiple_layers'
        result.append(dict(r, native_status=status, layers=[layers[i]['Name'] for i in matches]))
    return dict(scope='Original Conv/MatMul MACs mapped by exact Inspector metadata and input/weight formats; '
                      'not instruction counts, utilization, accumulator precision or latency',
                summary=summarize(result, 'native_status'), compute=result)


def quality(metrics, reference):
    delta = dict(AP=(metrics['AP'] - reference['AP']) * 100,
                 AP50=(metrics['AP50'] - reference['AP50']) * 100)
    require(set(metrics['per_class']) == set(reference['per_class']), 'Class coverage differs')
    per_class = {k: dict(name=reference['per_class'][k]['name'],
                        AP_delta_pp=(metrics['per_class'][k]['AP'] - reference['per_class'][k]['AP']) * 100)
                 for k in reference['per_class']}
    passed = delta['AP'] >= -.5 and delta['AP50'] >= -1 and all(
        r['AP_delta_pp'] >= -2 for r in per_class.values())
    return dict(all_quality_targets_pass=passed, candidate_minus_reference_pp=delta,
                per_class=per_class, thresholds_pp=dict(AP=.5, AP50=1., per_class_AP=2.))


def pareto(rows):
    """AP vs lost eligible MACs; quality gates remain separate hard constraints."""
    return [r['label'] for r in rows if not any(
        other['AP'] >= r['AP'] and other['lost_eligible_macs'] <= r['lost_eligible_macs']
        and (other['AP'] > r['AP'] or other['lost_eligible_macs'] < r['lost_eligible_macs'])
        for other in rows if other['label'] != r['label'])]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--analysis', type=Path, required=True)
    p.add_argument('--model', type=Path)
    p.add_argument('--layers', type=Path)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    require(bool(a.model) != bool(a.layers), 'Choose exactly one model or Inspector file')
    require(not a.output.exists(), 'Budget evidence already exists')
    rows = inventory(json.loads(a.analysis.read_text()))
    if a.model:
        import onnx
        result = static_budget(onnx.load(str(a.model)), rows)
        evidence = a.model
    else:
        result = native_budget(json.loads(a.layers.read_text())['Layers'], rows)
        evidence = a.layers
    result.update(analysis_sha256=sha256(a.analysis), evidence_sha256=sha256(evidence),
                  caller_sha256=sha256(Path(__file__)))
    write_json(a.output, result)
    print(json.dumps(result['summary']), flush=True)


if __name__ == '__main__':
    main()
