#!/usr/bin/env python3
"""One C96 residual candidate: native numerical oracles and guarded graph rewrite.

This does not run performance tests or relax the existing promotion gates.
"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(p, d):
    p = Path(p)
    assert not p.exists(), p
    p.write_text(json.dumps(d, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def prepare(study):
    import numpy as np
    import onnx
    from onnx import helper, numpy_helper, TensorProto as T
    study = Path(study)
    root = study / 'linear_candidate_v1'
    analysis = json.loads((study / 'ANALYSIS.json').read_text())
    source = Path('outputs/modelopt_conv0_20261029_v1/full_quality_qualified/graph/model.onnx')
    assert sha(source) == 'c350331855cece986323f29a9f5e0edac851f9c88a04f5ba644d5fb157c5abd7'
    m = onnx.load(source)
    original = {n.name: n for n in m.graph.node}
    initializers = {t.name: t for t in m.graph.initializer}
    cases = []
    for i, r in enumerate(analysis['residual_paths']):
        stem = r['stem']
        dq = original[r['skip_DQ']['node']]
        q = original[r['output_Q']['node']]
        rs, os = (float(numpy_helper.to_array(initializers[n])) for n in [dq.input[1], q.input[1]])
        shape = [4, 96, 80, 80]
        nodes = [
            helper.make_node('DequantizeLinear', ['b', 'rs', 'zero'], ['skip'], name='skip_DQ'),
            helper.make_node('Sigmoid', ['a'], ['sig'], name=stem+'/cv2/act/Sigmoid'),
            helper.make_node('Mul', ['a', 'sig'], ['activated'], name=stem+'/cv2/act/Mul'),
            helper.make_node('Add', ['activated', 'skip'], ['reg'], name=stem+'/Add'),
            helper.make_node('QuantizeLinear', ['reg', 'os', 'zero'], ['cls'], name='output_Q'),
            helper.make_node('Identity', ['skip'], ['neck'], name='observe_native_skip_round'),
        ]
        g = helper.make_graph(nodes, f'm4_native_oracle_{i}',
            [helper.make_tensor_value_info('a', T.FLOAT16, shape), helper.make_tensor_value_info('b', T.INT8, shape)],
            [helper.make_tensor_value_info('cls', T.INT8, shape), helper.make_tensor_value_info('reg', T.FLOAT16, shape), helper.make_tensor_value_info('neck', T.FLOAT16, shape)],
            [numpy_helper.from_array(np.array(rs, np.float16), 'rs'), numpy_helper.from_array(np.array(os, np.float16), 'os'), numpy_helper.from_array(np.array(0, np.int8), 'zero')])
        oracle = helper.make_model(g, opset_imports=[helper.make_opsetid('', 21)], ir_version=10)
        onnx.checker.check_model(oracle)
        f = root / 'graphs' / f'oracle_{i}.onnx'
        assert not f.exists(), f
        onnx.save(oracle, f)
        # Native Q(DQ(q)) is a separate required bridge qualification.
        g2 = helper.make_graph([
            helper.make_node('DequantizeLinear', ['b', 'os', 'zero'], ['x'], name='inverse_DQ'),
            helper.make_node('QuantizeLinear', ['x', 'os', 'zero'], ['cls'], name='original_Q')],
            f'bridge_{i}', [helper.make_tensor_value_info('b', T.INT8, shape)],
            [helper.make_tensor_value_info('cls', T.INT8, shape)], [deepcopy(t) for t in g.initializer if t.name in ('os', 'zero')])
        bridge = helper.make_model(g2, opset_imports=[helper.make_opsetid('', 21)], ir_version=10)
        onnx.checker.check_model(bridge)
        bf = root / 'graphs' / f'bridge_{i}.onnx'
        assert not bf.exists(), bf
        onnx.save(bridge, bf)
        cases.append(dict(index=i, stem=stem, residual_scale=rs, output_scale=os,
                          oracle_sha256=sha(f), bridge_sha256=sha(bf),
                          native_math_tactic=r['SiLU_Add_layer']['tactic'],
                          original_DQ=deepcopy(r['skip_DQ']), original_Q=deepcopy(r['output_Q'])))
    # Retained outputs from the accepted phase2 local engine end exactly at m2 Q.
    parent = Path('outputs/modelopt_conv0_20261029_v1/s2d_candidate_v1/native_pull/outputs')
    lineage = {}
    for mode in ['generated', 'real']:
        f = parent / f'{mode}_neighborhood_candidate.bin'
        assert f.stat().st_size == 39321600
        layers = json.loads(Path(str(f)+'.layers.json').read_text())
        lineage[mode] = dict(path=str(f.resolve()), sha256=sha(f), bytes=f.stat().st_size,
                             endpoint='/model.2/cv2/act/Mul_output_0_QuantizeLinear_Output',
                             derivation_source='tools/modelopt_conv0_s2d.py: END; source 18Conv outputs, not a full-engine intermediate capture')
    write(root/'NATIVE_CASES.json', dict(status='four_original_scale_oracles_prepared_not_executed', cases=cases,
           parent_graph_sha256=sha(source), retained_input_a_lineage=lineage,
           no_candidate_Engine=True, no_timing=True))


def rewrite(study):
    import numpy as np
    import onnx
    from onnx import helper, numpy_helper, TensorProto as T
    from modelopt_concat import rename_ports
    study=Path(study);root=study/'linear_candidate_v1'
    proof=json.loads((root/'native_pull/numeric/EXHAUSTIVE_COMPLETE.json').read_text())
    assert proof['status']=='native_numeric_byteexact' and len(proof['cases'])==28
    source=Path('outputs/modelopt_conv0_20261029_v1/full_quality_qualified/graph/model.onnx')
    assert sha(source)=='c350331855cece986323f29a9f5e0edac851f9c88a04f5ba644d5fb157c5abd7'
    original=onnx.load(source);m=deepcopy(original)
    nodes={n.name:n for n in m.graph.node};init={t.name:t for t in m.graph.initializer}
    values={t.name:numpy_helper.to_array(t) for t in m.graph.initializer}
    producer={v:n for n in m.graph.node for v in n.output}
    users={}
    for n in m.graph.node:
        for v in n.input:users.setdefault(v,[]).append(n.name)
    cases=json.loads((root/'NATIVE_CASES.json').read_text())['cases']
    removed=set();replacement={};dead=set();new_info=[];bounds=[];changes=[]
    for c in cases:
        stem=c['stem'];sig=nodes[stem+'/cv2/act/Sigmoid'];mul=nodes[stem+'/cv2/act/Mul'];add=nodes[stem+'/Add']
        dq=nodes[c['original_DQ']['node']];q=nodes[c['original_Q']['node']]
        assert list(mul.input)==[sig.input[0],sig.output[0]]
        assert set(add.input)=={dq.output[0],mul.output[0]}
        assert users[sig.output[0]]==[mul.name] and users[mul.output[0]]==[add.name]
        assert float(values[dq.input[1]])==c['residual_scale'] and float(values[q.input[1]])==c['output_scale']
        # Conservative finite bound for native rawConv Half: int8 accum, scales and bias.
        conv=producer[sig.input[0]];assert conv.op_type=='Conv'
        idq=producer[conv.input[0]];wdq=producer[conv.input[1]]
        assert idq.op_type==wdq.op_type=='DequantizeLinear'
        weight=values[producer[wdq.input[0]].input[0]]
        k=int(np.prod(weight.shape[1:]));acc=k*128*128
        raw_bound=float(acc*np.max(np.abs(values[idq.input[1]])).astype(np.float64)*np.max(np.abs(values[wdq.input[1]])).astype(np.float64))
        bias=values[conv.input[2]] if len(conv.input)>2 else np.array(0.)
        raw_bound=(raw_bound+float(np.max(np.abs(bias))))*1.00001
        assert np.isfinite(raw_bound) and raw_bound<65504
        bounds.append(dict(conv=conv.name,K=k,accumulator_absolute_bound=acc,
            conservative_raw_float_bound=raw_bound,finite_Half_proven=True,
            note='Int8 operand magnitude <=128; per-channel weight scales bounded by max; 1.00001 margin covers few FP32 operations, no overflowing int32.'))
        direct=q.input[0]==add.output[0]
        if direct:
            assert users[add.output[0]]==[q.name]
            out=q.output[0];insert_at=q.name;bridge=[];remove=[sig,mul,add,q]
        else:
            cat=producer[q.input[0]];assert cat.op_type=='Concat' and add.output[0] in cat.input
            assert users[add.output[0]]==[cat.name]
            out=stem+'/Residual96LinearQuantized';insert_at=add.name;remove=[sig,mul,add]
            bridge=[helper.make_node('DequantizeLinear',[out,q.input[1],q.input[2]],list(add.output),name=stem+'/OriginalConcatScaleInverseDQ')]
            new_info.append(helper.make_tensor_value_info(out,T.INT8,[4,96,80,80]))
        plugin=helper.make_node('VisDroneM4Residual96',[sig.input[0],dq.input[0]],[out],
            name=stem+'/Residual96LinearPlugin',domain='jetson_visdrone',plugin_namespace='JetsonVisDrone',
            plugin_version='1',residual_scale=c['residual_scale'],output_scale=c['output_scale'])
        replacement[insert_at]=[plugin,*bridge];removed.update(n.name for n in remove)
        dead.update(v for n in remove for v in n.output if v not in ([out] if direct else list(add.output)))
        changes.append(dict(stem=stem,direct_Q=direct,removed=[n.name for n in remove],
                            output=out,bridge=[n.name for n in bridge],Concat_kept=True))
    new=[]
    for n in m.graph.node:
        if n.name in replacement:new.extend(replacement[n.name])
        elif n.name not in removed:new.append(n)
    del m.graph.node[:];m.graph.node.extend(new)
    info=[v for v in m.graph.value_info if v.name not in dead]
    del m.graph.value_info[:];m.graph.value_info.extend([*info,*new_info])
    if not any(x.domain=='jetson_visdrone' for x in m.opset_import):m.opset_import.append(helper.make_opsetid('jetson_visdrone',1))
    old={n.name:n.SerializeToString() for n in original.graph.node}
    assert all(n.SerializeToString()==old[n.name] for n in m.graph.node if n.name in old)
    assert [t.SerializeToString() for t in m.graph.initializer]==[t.SerializeToString() for t in original.graph.initializer]
    onnx.checker.check_model(m)
    scope=json.loads((study/'OFFLINE_SCOPE.json').read_text())
    inputs=[v['name'] for v in scope['source_inputs']]
    outputs=[v['name'] for v in scope['source_outputs']]
    local_info={}
    for label,model in [('reference',original),('candidate',m)]:
        local=onnx.utils.Extractor(model).extract_model(inputs,outputs)
        rename_ports(local,dict(zip(inputs,['a','b']))|dict(zip(outputs,['cls','neck'])))
        onnx.checker.check_model(local)
        assert sum(n.op_type=='Conv' for n in local.graph.node)==19
        f=root/f'graphs/neighborhood_{label}.onnx';assert not f.exists();onnx.save(local,f)
        local_info[label]=dict(sha256=sha(f),Conv=19,inputs=['a','b'],outputs=['cls','neck'])
    # The retained phase2 local output is m2/cv2 Q, while this fixed scope starts
    # at m2/Concat Q. Shapes/byte counts coincide but they are different tensors.
    # Generate the actual earlier boundary from the unchanged accepted graph.
    prefix=onnx.utils.Extractor(original).extract_model(['images'],[inputs[0]])
    rename_ports(prefix,{inputs[0]:'cls'});onnx.checker.check_model(prefix)
    pf=root/'graphs/input_a_prefix.onnx';assert not pf.exists();onnx.save(prefix,pf)
    write(root/'INPUT_LINEAGE_CORRECTION.json',dict(status='same_shape_wrong_endpoint_retained_array_not_used',
        previous_metadata='NATIVE_CASES.json.retained_input_a_lineage is a preparation-time hypothesis, not qualified input',
        retained_endpoint='/model.2/cv2/act/Mul_output_0_QuantizeLinear_Output',required_endpoint=inputs[0],
        shapes_coincide=True,regenerate_from_unchanged_current_graph=True,
        prefix_sha256=sha(pf),no_wrong_array_executed=True))
    f=root/'graphs/full_candidate.onnx';assert not f.exists();onnx.save(m,f)
    write(root/'GRAPH_DERIVATION.json',dict(status='one_four_site_residual_graph_rewritten_no_performance',
        parent_sha256=sha(source),candidate_sha256=sha(f),changes=changes,
        local=local_info,finite_bounds=bounds,other_original_nodes_byteexact=True,all_initializers_byteexact=True,
        original19Conv_preserved=True,new_scales=False,new_training=False,bridge_native_all_codes_exact=True,
        promotion_gate='original full19Conv >=5% mean reduction and all four pairs faster, then full val/original class gates and C1 primary full-model evaluation'))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('command', choices=['prepare','rewrite'])
    ap.add_argument('--study', type=Path, required=True)
    args = ap.parse_args()
    (prepare if args.command=='prepare' else rewrite)(args.study)
