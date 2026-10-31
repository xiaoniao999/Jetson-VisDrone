#!/usr/bin/env python3
"""Exact RGB phase reindexing:3x3 stride2 -> sparse2x2 stride1,all pixels retained."""
from pathlib import Path
from copy import deepcopy
import hashlib,json
import numpy as np
import onnx
from onnx import numpy_helper,helper
from modelopt_concat import rename_ports

PARENT_SHA='f3b57fda20cbd3df35eff5da8ace1f66281f5f5db911d819f56a7bbc02efc8cd'
PLUGIN='VisDroneStemSpaceToDepthPack'
END='/model.2/cv2/act/Mul_output_0_QuantizeLinear_Output'
FIRST='/model.0/act/Mul_output_0_QuantizeLinear_Output'
PACK='images_QuantizeLinear_Output'

def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def write(f,x):
    f=Path(f);assert not f.exists(),f
    f.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')

def phase2(x):
    n,c,h,w=x.shape;assert c==3 and h%2==w%2==0
    # ONNX SpaceToDepth default DCR:phase-major,then original channel.
    return x.reshape(n,c,h//2,2,w//2,2).transpose(0,3,5,1,2,4).reshape(n,12,h//2,w//2)

def reindex_weights(w):
    assert w.ndim==4 and w.shape[1:]==(3,3,3)
    new=np.zeros((w.shape[0],12,2,2),dtype=w.dtype);used=[]
    for c in range(3):
        for ky in range(3):
            for kx in range(3):
                ry=0 if ky==0 else 1;rx=0 if kx==0 else 1
                py=(ky+1)%2;px=(kx+1)%2;channel=(py*2+px)*3+c
                new[:,channel,ry,rx]=w[:,c,ky,kx];used.append((c,ky,kx,channel,ry,rx))
    assert len({v[3:] for v in used})==27
    for c,ky,kx,channel,ry,rx in used:
        assert new[:,channel,ry,rx].tobytes()==w[:,c,ky,kx].tobytes()
    return new,used

def rewrite(model):
    m=deepcopy(model);nodes={n.name:n for n in m.graph.node};init={t.name:t for t in m.graph.initializer}
    node=nodes['images_QuantizePackPlugin'];assert node.op_type=='VisDroneInputQuantizePack' and list(node.input)==['images'] and list(node.output)==[PACK]
    conv=nodes['/model.0/conv/Conv'];attrs={a.name:helper.get_attribute_value(a) for a in conv.attribute}
    assert attrs==dict(dilations=[1,1],group=1,kernel_shape=[3,3],pads=[1,1,1,1],strides=[2,2])
    w=numpy_helper.to_array(init['model.0.conv.weight']);assert w.shape==(96,3,3,3) and np.isfinite(w).all()
    new,mapping=reindex_weights(w);init['model.0.conv.weight'].CopyFrom(numpy_helper.from_array(new,'model.0.conv.weight'))
    node.name='images_QuantizeSpaceToDepthPlugin';node.op_type=PLUGIN
    del conv.attribute[:]
    for key,value in dict(dilations=[1,1],group=1,kernel_shape=[2,2],pads=[1,1,0,0],strides=[1,1]).items():conv.attribute.append(helper.make_attribute(key,value))
    changes={PACK:[4,12,320,320],'images_DequantizeLinear_Output':[4,12,320,320],
             'model.0.conv.weight_QuantizeLinear_Output':[96,12,2,2],
             'model.0.conv.weight_DequantizeLinear_Output':[96,12,2,2]}
    found=set()
    for v in [*m.graph.input,*m.graph.output,*m.graph.value_info]:
        if v.name in changes:
            dims=v.type.tensor_type.shape.dim;assert len(dims)==4
            for d,size in zip(dims,changes[v.name]):d.dim_value=size
            found.add(v.name)
    assert found==set(changes),('Missing original tensor shape metadata',found)
    oldnodes={n.name:n.SerializeToString() for n in model.graph.node}
    assert all(n.SerializeToString()==oldnodes[n.name] for n in m.graph.node if n.name not in ['images_QuantizeSpaceToDepthPlugin','/model.0/conv/Conv'])
    oldinit={t.name:t.SerializeToString() for t in model.graph.initializer}
    assert all(t.SerializeToString()==oldinit[t.name] for t in m.graph.initializer if t.name!='model.0.conv.weight')
    onnx.checker.check_model(m)
    return m,dict(mapping=mapping,original_weight_shape=list(w.shape),new_weight_shape=list(new.shape),original_weight_slots=w.size,inserted_zero_weight_slots=new.size-w.size,learned_values_byteexact=True,other_weights_scales_bias_byteexact=True,quantization_formula_unchanged=True,no_pixel_discard=True,external_input_shape=[4,3,640,640],intermediate_shape=[4,12,320,320],output_shape=[4,96,320,320],original_semantic_MACs_B4=1061683200,new_dense_ONNX_MACs_B4=4*320*320*96*48,inserted_zero_MACs_B4=4*320*320*96*21,MAC_note='Original useful semantic MAC unchanged;new dense graph includes inserted zeros. Measure actual IMMA separately;do not inflate useful INT8 share using zero slots.')

def derive(parent,folder):
    assert sha(parent)==PARENT_SHA;original=onnx.load(str(parent));candidate,proof=rewrite(original)
    folder=Path(folder);folder.mkdir(exist_ok=False);info={}
    for name,model,end in [('neighborhood_reference',original,END),('neighborhood_candidate',candidate,END),('stem_candidate',candidate,FIRST)]:
        local=onnx.utils.Extractor(model).extract_model(['images'],[end]);rename_ports(local,{end:'out'});onnx.checker.check_model(local);f=folder/(name+'.onnx');onnx.save(local,str(f));convs=[n.name for n in local.graph.node if n.op_type=='Conv'];assert len(convs)==(1 if name=='stem_candidate' else 18)
        info[name]=dict(sha256=sha(f),Conv=convs)
    for n in range(1,5):
        for label,model in [('reference',original),('candidate',candidate)]:
            local=onnx.utils.Extractor(model).extract_model(['images'],[PACK]);rename_ports(local,{PACK:'out'})
            for v in [*local.graph.input,*local.graph.output,*local.graph.value_info]:
                if v.type.tensor_type.shape.dim and v.name in ['images','out']:v.type.tensor_type.shape.dim[0].dim_value=n
            onnx.checker.check_model(local);f=folder/f'quant_{label}_b{n}.onnx';onnx.save(local,str(f));info[f.stem]=dict(sha256=sha(f),batch=n)
    result=dict(status='exact_phase2_sparse2x2_graph_rewrite_qualified',parent_sha256=PARENT_SHA,graphs=info,proof=proof,changed_nodes=['images_QuantizePackPlugin','/model.0/conv/Conv'],changed_initializer='model.0.conv.weight',new_calibration=False,new_training=False,new_model=False)
    write(folder/'derivation.json',result);return result
