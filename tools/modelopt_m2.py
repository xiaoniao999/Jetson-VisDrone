"""One guarded C48 dataflow fusion experiment on the selected m16 graph.

Preparation is CPU-only. No weights, quantization scales or unrelated nodes change.
The complete timed scope includes images -> all 19 Conv through model.3 output.
"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto as T
from modelopt_concat import rename_ports

PARENT_SHA = '8a035384919e854d497ad96d916b8040d4222bf0c3a4cf32637806d6a2ea1328'
PLUGIN = 'VisDroneM2ResidualPack'

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def write(p, value):
    with Path(p).open('x') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')

def derive(parent):
    m = deepcopy(parent)
    nodes = {n.name: n for n in m.graph.node}
    prod = {o: n for n in m.graph.node for o in n.output}
    values = {v.name: numpy_helper.to_array(v) for v in m.graph.initializer}
    users = {}
    for n in m.graph.node:
        for x in n.input:
            users.setdefault(x, []).append(n.name)
    removed, dead, replace, cases = set(), set(), {}, []
    for branch in range(2):
        for index in range(2):
            stem = f'/model.2/m.{branch}/m/m.{index}'
            sig, mul, add = (nodes[stem+s] for s in ['/cv2/act/Sigmoid', '/cv2/act/Mul', '/Add'])
            copy = prod[sig.input[0]]
            assert copy.op_type == 'VisDroneFP16LayoutCopy', copy.op_type
            dq = prod[add.input[0]]
            assert dq.op_type == 'DequantizeLinear'
            assert list(mul.input) == [sig.input[0], sig.output[0]]
            assert list(add.input) == [dq.output[0], mul.output[0]]
            assert users[copy.output[0]] == [sig.name, mul.name]
            assert users[sig.output[0]] == [mul.name] and users[mul.output[0]] == [add.name]
            end = nodes[users[add.output[0]][0]]
            assert users[add.output[0]] == [end.name]
            if index == 0:
                assert end.op_type == 'QuantizeLinear'
                os = float(values[end.input[1]])
                assert values[end.input[2]].item() == 0
                inputs = [copy.input[0], dq.input[0]]
            else:
                assert end.op_type in ['VisDroneConcatQuantizePack', 'VisDroneConcatQuantizePackM1']
                assert end.input[0] == add.output[0]
                os = helper.get_attribute_value(next(a for a in end.attribute if a.name == 'scale'))
                inputs = [copy.input[0], dq.input[0], end.input[1]]
            rs = float(values[dq.input[1]])
            assert values[dq.input[1]].dtype == np.float16 and values[dq.input[2]].item() == 0
            assert np.isfinite(rs) and rs > 0 and np.isfinite(os) and os > 0
            # Keep a shared DQ if the convolution branch still consumes it.
            drop = [copy, sig, mul, add, end]
            if users[dq.output[0]] == [add.name]:
                drop.append(dq)
            # Finite domain for the exhaustive Half x INT8 native oracle.
            conv = prod[copy.input[0]]
            assert conv.op_type == 'Conv'
            idq, wdq = [prod[x] for x in conv.input[:2]]
            assert idq.op_type == wdq.op_type == 'DequantizeLinear'
            wq = prod[wdq.input[0]]
            w = values[wq.input[0]]
            k = int(np.prod(w.shape[1:]))
            bound = (k*128*128*float(np.max(np.abs(values[idq.input[1]])))*float(np.max(np.abs(values[wdq.input[1]])))
                     + float(np.max(np.abs(values[conv.input[2]]))))*1.00001
            assert k*128*128 < 2**31 and bound < 65504
            plug = helper.make_node(PLUGIN, inputs, list(end.output), name=stem+'/ResidualPackPlugin',
                domain='jetson_visdrone', plugin_namespace='JetsonVisDrone', plugin_version='1',
                residual_scale=rs, output_scale=float(os), concat=index)
            replace[end.name] = plug
            removed.update(n.name for n in drop)
            dead.update(o for n in drop for o in n.output if o not in end.output)
            cases.append(dict(index=len(cases), stem=stem, concat=index, residual_scale=rs,
                output_scale=float(os), inputs=inputs, output=end.output[0], removed=[n.name for n in drop],
                original_skip_consumers=users[dq.output[0]], finite_raw_bound=bound,
                producer_Conv=conv.name, plugin=plug.name))
    rebuilt = [replace[n.name] if n.name in replace else n for n in m.graph.node if n.name in replace or n.name not in removed]
    del m.graph.node[:]
    m.graph.node.extend(rebuilt)
    info = [v for v in m.graph.value_info if v.name not in dead]
    del m.graph.value_info[:]
    m.graph.value_info.extend(info)
    before = {n.name: n.SerializeToString() for n in parent.graph.node}
    assert all(n.SerializeToString() == before[n.name] for n in m.graph.node if n.name in before)
    assert [v.SerializeToString() for v in m.graph.initializer] == [v.SerializeToString() for v in parent.graph.initializer]
    onnx.checker.check_model(m)
    return m, cases

def prepare(project, root):
    source = project/'outputs/modelopt_m16_20261030_v1/graph/full_candidate.onnx'
    assert sha(source) == PARENT_SHA
    parent = onnx.load(source)
    candidate, cases = derive(parent)
    root.mkdir(exist_ok=False)
    (root/'graphs').mkdir()
    (root/'logs').mkdir()
    endpoint = '/model.3/act/Mul_output_0_QuantizeLinear_Output'
    scopes = {}
    for label, model in [('reference', parent), ('candidate', candidate)]:
        model = deepcopy(model)
        # Existing accepted Concat plugins leave their INT8 branch port unannotated.
        # Supply only the known Q-output type/shape for ONNX extraction.
        infos = {v.name for v in [*model.graph.input, *model.graph.output, *model.graph.value_info]}
        producers = {o:n for n in model.graph.node for o in n.output}
        for case in cases:
            for port in case['inputs']:
                if port not in infos:
                    assert producers[port].op_type == 'QuantizeLinear'
                    model.graph.value_info.append(helper.make_tensor_value_info(port,T.INT8,[4,48,160,160]))
                    infos.add(port)
        local = onnx.utils.Extractor(model).extract_model(['images'], [endpoint])
        convs = [n.name for n in local.graph.node if n.op_type == 'Conv']
        rename_ports(local, {endpoint:'cls'})
        onnx.checker.check_model(local)
        onnx.save(local, root/f'graphs/neighborhood_{label}.onnx')
        scopes[label] = convs
        for case in cases:
            sub = onnx.utils.Extractor(model).extract_model(case['inputs'], [case['output']])
            rename_ports(sub, dict(zip(case['inputs']+[case['output']], ['a','b','c'][:len(case['inputs'])]+['cls'])))
            onnx.checker.check_model(sub)
            onnx.save(sub, root/f'graphs/oracle_{case["index"]}_{label}.onnx')
    assert scopes['reference'] == scopes['candidate'] and len(scopes['reference']) == 19
    # Draft full graph is deliberately not a qualified or deployable candidate.
    onnx.save(candidate, root/'graphs/full_candidate_unqualified.onnx')
    write(root/'PLAN.json', dict(status='prepared_not_native_qualified',parent_sha256=PARENT_SHA,
        cases=cases, scope='images through model.3 quantized output; all original19Conv',
        Conv_nodes=scopes['reference'], original_math_scales_weights_preserved=True,
        mechanism='Four C48 postops consume original CHW32 producer outputs and write final Q/Concat CHW32 directly; no intermediate layout/DQ/Add tensor',
        launch=dict(vector_elements=4,block_threads=256,why='Aligned8B Half loads and4B INT8 stores,matching accepted C48 pack granularity;one fixed mapping,no sweep'),
        local_gate=dict(mean_reduction_percent=5.0,all_four_pairs_faster=True,scope_frozen_before_timing=True),
        full_gate='Original full548 AP/AP50/per-class gates and B4 C1 RAW/resources;C2 separate',
        candidate_adopted=False,graphs={p.name:sha(p) for p in (root/'graphs').glob('*.onnx')}))

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--project',type=Path,required=True)
    p.add_argument('--study',type=Path,required=True)
    a=p.parse_args()
    prepare(a.project.resolve(),a.study.resolve())
