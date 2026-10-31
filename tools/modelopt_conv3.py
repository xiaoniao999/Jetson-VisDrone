#!/usr/bin/env python3
"""model.3 stride-two study: exact graph extraction and falsifiable traffic ledger."""
from pathlib import Path
import hashlib
import json
import onnx
from onnx import numpy_helper
from modelopt_concat import rename_ports

PARENT_SHA = 'a96f7f400dbb68beab0a3079116d0333c53da03251c7650b01e757e238a12ba3'
TARGET = '/model.3/conv/Conv'
INPUT = '/model.2/cv2/act/Mul_output_0_QuantizeLinear_Output'
OUTPUT = '/model.3/act/Mul_output_0_QuantizeLinear_Output'
NEIGHBOR_INPUT = '/model.2/Concat_output_0_QuantizeLinear_Output'
NEIGHBOR_OUTPUT = '/model.4/cv2/act/Mul_output_0_QuantizeLinear_Output'
REFERENCE_TACTIC = '0x698ab7d6de17ffeb'
CANDIDATE_TACTIC = '0x01cd56dfbdb5c0ee'

def sha(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()

def write(f, value):
    Path(f).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')

def derive(parent, folder):
    assert sha(parent) == PARENT_SHA
    model = onnx.load(str(parent))
    onnx.checker.check_model(model)
    nodes = {n.name:n for n in model.graph.node}
    initial = {t.name:t for t in model.graph.initializer}
    info = {v.name:v for v in [*model.graph.input,*model.graph.output,*model.graph.value_info]}
    attrs = {a.name:onnx.helper.get_attribute_value(a) for a in nodes[TARGET].attribute}
    assert attrs == dict(dilations=[1,1],group=1,kernel_shape=[3,3],pads=[1,1,1,1],strides=[2,2])
    shapes = {k:[d.dim_value for d in info[k].type.tensor_type.shape.dim]
              for k in [INPUT,OUTPUT,NEIGHBOR_INPUT,NEIGHBOR_OUTPUT]}
    assert shapes[INPUT] == shapes[NEIGHBOR_INPUT] == [4,384,160,160]
    assert shapes[OUTPUT] == [4,384,80,80]
    assert shapes[NEIGHBOR_OUTPUT] == [4,768,80,80]
    assert all(info[k].type.tensor_type.elem_type == onnx.TensorProto.INT8 for k in shapes)
    folder.mkdir(exist_ok=False)
    graphs = {}
    for name,start,end,port in [('conv',INPUT,OUTPUT,'a'),
                               ('neighborhood',NEIGHBOR_INPUT,NEIGHBOR_OUTPUT,'images')]:
        local = onnx.utils.Extractor(model).extract_model([start],[end])
        assert all(n.SerializeToString() == nodes[n.name].SerializeToString() for n in local.graph.node)
        assert all(t.SerializeToString() == initial[t.name].SerializeToString() for t in local.graph.initializer)
        convs = [n.name for n in local.graph.node if n.op_type == 'Conv']
        rename_ports(local,{start:port,end:'out'})
        onnx.checker.check_model(local)
        onnx.save(local,str(folder/(name+'.onnx')))
        graphs[name] = dict(sha256=sha(folder/(name+'.onnx')), source_input=start, source_output=end,
                            input=port,output='out',nodes=len(local.graph.node),Conv=convs,
                            initializers_byteexact=True,no_new_QDQ=True)
    assert len(graphs['conv']['Conv']) == 1 and len(graphs['neighborhood']['Conv']) == 18
    n,c,h,w = shapes[INPUT]
    m,cout,k = n*80*80,384,384*9
    macs = m*cout*k
    # A 3-wide, stride-2 window over 160 positions has 239 valid samples
    # per axis: the first output touches -1; the last touches 157..159.
    axis_uses = [sum(0 <= 2*o-1+r < 160 for o in range(80) for r in range(3))]
    assert axis_uses == [239]
    valid_spatial_uses = axis_uses[0]**2
    histogram = {}
    for y in range(160):
        reuse = sum(2*o-1 <= y <= 2*o+1 for o in range(80))
        histogram[reuse] = histogram.get(reuse,0)+1
    ledger = dict(logical_GEMM=dict(M=m,N=cout,K=k),MACs_per_image=macs//n,
        MACs_per_batch=macs,integer_multiply_add_ops_per_batch=2*macs,
        input_bytes=n*c*h*w,output_bytes=m*cout,native_INT8_weight_bytes=cout*k,
        ONNX_source_weight_bytes=numpy_helper.to_array(initial['model.3.conv.weight']).nbytes,
        bias_bytes=numpy_helper.to_array(initial['model.3.conv.bias']).nbytes,
        minimum_payload_bytes=n*c*h*w+m*cout+cout*k,
        valid_spatial_taps_per_image=valid_spatial_uses,dense_spatial_taps_per_image=80*80*9,
        valid_input_MACs_per_batch=n*valid_spatial_uses*c*cout,
        padding_zero_MACs_per_batch=macs-n*valid_spatial_uses*c*cout,
        one_axis_input_use_histogram=histogram,
        mean_spatial_reuse_per_input_pixel=valid_spatial_uses/(160*160),
        maximum_spatial_reuse_per_input_pixel=max(histogram)**2,
        ideal_explicit_im2col_INT8_bytes=n*80*80*k,
        original_tile=dict(spatial=128,output_channels=128,K=64,stages=4,warps=[2,2,1]),
        proposed_tile_unchanged=True,
        predicted_CTA_count=3*200,predicted_tensor_IMMA_count=macs//(16*8*32),
        falsification=['Grid and IMMA predictions must be checked against actual mapping/counters; name alone is insufficient.',
          'Original and candidate both use implicit GEMM; do not claim that candidate removes an explicit im2col buffer.',
          'Spatial reuse is algorithmic opportunity, not actual cache/DRAM traffic. Dedicated iterator may reduce address/predicate work, but can also increase registers or instruction cost.',
          'Same tile/warps/stages does not prove same instructions/register allocation. Actual SASS, local memory, shared memory and scheduling are required.',
          'A 3x3 specialization does not imply an intra-CTA spatial stencil reuse implementation; verify source/SASS/counters.',
          'Builder timing is exploratory, not same-round performance evidence or an efficiency roofline.'])
    result = dict(status='exact_original_graph_and_stride2_ledger_pass',parent_sha256=PARENT_SHA,
        target=TARGET,shapes=shapes,graphs=graphs,ledger=ledger,graph_intervention=False,
        neighborhood='m2 cv2 producer + m3 target + complete m4 consumer,18Conv',
        boundary_reason='m4 cv1 Q is propagated across Split/Concat. Retain whole m4 instead of inventing a Q output or timing only half its output.',
        precision_gates_unchanged=True)
    write(folder/'derivation.json',result)
    return result
