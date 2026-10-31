#!/usr/bin/env python3
"""Extract unchanged model.1 paths and an explicit, non-timing work ledger."""
from pathlib import Path
import hashlib
import json
import onnx
from onnx import numpy_helper
from modelopt_concat import rename_ports

PARENT_SHA = 'f3b57fda20cbd3df35eff5da8ace1f66281f5f5db911d819f56a7bbc02efc8cd'
TARGET = '/model.1/conv/Conv'
INPUT = '/model.0/act/Mul_output_0_QuantizeLinear_Output'
OUTPUT = '/model.1/act/Mul_output_0_QuantizeLinear_Output'
NEIGHBOR_OUTPUT = '/model.2/cv2/act/Mul_output_0_QuantizeLinear_Output'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path)
    assert not path.exists(), path
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def derive(parent, folder):
    assert sha(parent) == PARENT_SHA, 'Current accepted copy4 graph required'
    model = onnx.load(str(parent))
    onnx.checker.check_model(model)
    nodes = {n.name:n for n in model.graph.node}
    initial = {t.name:t for t in model.graph.initializer}
    info = {v.name:v for v in [*model.graph.input, *model.graph.output, *model.graph.value_info]}
    attrs = {a.name:onnx.helper.get_attribute_value(a) for a in nodes[TARGET].attribute}
    assert attrs == dict(dilations=[1,1], group=1, kernel_shape=[3,3], pads=[1,1,1,1], strides=[2,2])
    shapes = {name:[d.dim_value for d in info[name].type.tensor_type.shape.dim]
              for name in ['images', INPUT, OUTPUT, NEIGHBOR_OUTPUT]}
    assert shapes == {'images':[4,3,640,640], INPUT:[4,96,320,320],
                      OUTPUT:[4,192,160,160], NEIGHBOR_OUTPUT:[4,384,160,160]}
    assert info['images'].type.tensor_type.elem_type == onnx.TensorProto.FLOAT
    assert all(info[k].type.tensor_type.elem_type == onnx.TensorProto.INT8
               for k in [INPUT, OUTPUT, NEIGHBOR_OUTPUT])
    consumers = {name:[n.name for n in model.graph.node if name in n.input]
                 for name in [INPUT, OUTPUT, NEIGHBOR_OUTPUT]}
    folder.mkdir(exist_ok=False)
    graphs = {}
    for name, start, end, port in [('conv', INPUT, OUTPUT, 'a'),
                                    ('producer', 'images', INPUT, 'images'),
                                    ('neighborhood', 'images', NEIGHBOR_OUTPUT, 'images')]:
        local = onnx.utils.Extractor(model).extract_model([start], [end])
        assert all(n.SerializeToString() == nodes[n.name].SerializeToString() for n in local.graph.node)
        assert all(t.SerializeToString() == initial[t.name].SerializeToString() for t in local.graph.initializer)
        convs = [n.name for n in local.graph.node if n.op_type == 'Conv']
        plugins = [dict(name=n.name, op_type=n.op_type) for n in local.graph.node if n.domain]
        rename_ports(local, {start:port, end:'out'})
        onnx.checker.check_model(local)
        dest = folder/(name+'.onnx')
        onnx.save(local, str(dest))
        graphs[name] = dict(sha256=sha(dest), source_input=start, source_output=end,
                            input=port, output='out', nodes=len(local.graph.node), Conv=convs,
                            plugins=plugins, initializers_byteexact=True, original_nodes_byteexact=True,
                            no_new_QDQ=True)
    assert [len(graphs[n]['Conv']) for n in ['conv','producer','neighborhood']] == [1,1,18]
    assert len(graphs['neighborhood']['plugins']) == 7
    m, n, k = 4*160*160, 192, 96*9
    axis_uses = sum(0 <= 2*o-1+t < 320 for o in range(160) for t in range(3))
    assert axis_uses == 479
    histogram = {}
    for y in range(320):
        uses = sum(2*o-1 <= y <= 2*o+1 for o in range(160))
        histogram[uses] = histogram.get(uses,0)+1
    macs = m*n*k
    ledger = dict(logical_GEMM=dict(M=m,N=n,K=k), MACs_per_B4=macs,
                  MACs_per_image=macs//4, input_INT8_payload_bytes=4*96*320*320,
                  output_INT8_payload_bytes=m*n, native_INT8_weight_bytes=n*k,
                  source_weight_bytes=numpy_helper.to_array(initial['model.1.conv.weight']).nbytes,
                  bias_bytes=numpy_helper.to_array(initial['model.1.conv.bias']).nbytes,
                  minimum_payload_bytes=4*96*320*320+m*n+n*k,
                  valid_input_MACs=4*axis_uses**2*96*192,
                  logical_zero_padding_MACs=macs-4*axis_uses**2*96*192,
                  spatial_reuse_histogram_one_axis=histogram,
                  mean_spatial_taps_per_pixel=axis_uses**2/(320*320),
                  maximum_spatial_taps_per_pixel=4,
                  hypothetical_explicit_im2col_bytes=m*k,
                  NOT_an_existing_im2col_allocation=True,
                  name_implied_tile_unverified=dict(M=256,N=64,K=64,stages=4,warps=[4,1,1]),
                  falsifiable_work_hypotheses=dict(
                      dense_logical_IMMA=macs//(16*8*32),
                      K_rounded_to_64_IMMA=m*n*896//(16*8*32),
                      predicted_CTA_if_M256_N64=400*3,
                      reason='K=864 is 27x32 or 13.5x64. Actual iterator/IMMA must decide tail work; tactic names do not.'),
                  limitations=['Payload/reuse is algorithmic, not actual L1/L2/DRAM traffic.',
                               'No padding, tensor utilization or speed conclusion without actual kernel counters/SASS.',
                               'Full neighborhood includes original FP32 input preparation, model0 producer and entire model2 consumer; do not time only model1.'])
    result = dict(status='exact_current_parent_model1_graph_and_work_ledger_pass',
                  parent_sha256=PARENT_SHA, target=TARGET, attrs=attrs, shapes=shapes,
                  consumers=consumers, graphs=graphs, ledger=ledger,
                  neighborhood='FP32 input packing + model0 producer + model1 target + entire model2 consumer,18Conv/7Plugin',
                  boundary_reason='Preserve all model2 Split/residual/Concat branches and original final Q; no invented quantization endpoint.',
                  candidate_selected=False, graph_intervention=False, precision_gates_unchanged=True)
    write(folder/'derivation.json', result)
    return result
