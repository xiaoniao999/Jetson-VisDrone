#!/usr/bin/env python3
"""Critical graph-embedding guard tests on a small synthetic C3 sub-block."""
import copy
from pathlib import Path
import sys
import unittest
import numpy as np
import onnx
from onnx import helper as h,numpy_helper as nh,TensorProto as T
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from modelopt_channel_alignment import derive,BLOCK


def fixture():
    rng=np.random.default_rng(7);nodes=[];initializers=[]
    def const(name,a):initializers.append(nh.from_array(np.asarray(a),name));return name
    def quant(x,weight=False,rows=0):
        s=const(x+'_s',np.full((rows,) if weight else (),.05,dtype=np.float16))
        z=const(x+'_z',np.zeros((rows,) if weight else (),dtype=np.int8));attrs={'axis':0} if weight else {}
        nodes.append(h.make_node('QuantizeLinear',[x,s,z],[x+'_q'],name=x+'_QuantizeLinear',**attrs))
        nodes.append(h.make_node('DequantizeLinear',[x+'_q',s,z],[x+'_dq'],name=x+'_DequantizeLinear',**attrs))
        return x+'_dq'
    def conv(suffix,x,cout,cin,k):
        key='model.2.m.0.'+suffix.replace('/','.')+'.weight'
        w=const(key,rng.normal(0,.05,(cout,cin,k,k)).astype(np.float16));w=quant(w,True,cout)
        b=const(key+'_bias',rng.normal(0,.01,cout).astype(np.float16));out=BLOCK+suffix+'_out'
        nodes.append(h.make_node('Conv',[x,w,b],[out],name=BLOCK+suffix+'/conv/Conv',group=1,strides=[1,1],pads=[k//2]*4,kernel_shape=[k,k],dilations=[1,1]))
        return quant(out)
    x='input';a=conv('cv1',x,48,96,1);b=conv('cv2',x,48,96,1)
    for i in range(2):
        c=conv(f'm/m.{i}/cv1',a,48,48,3);c=conv(f'm/m.{i}/cv2',c,48,48,3)
        out=BLOCK+f'Add{i}';nodes.append(h.make_node('Add',[a,c],[out],name=out));a=quant(out)
    out=BLOCK+'Concat';nodes.append(h.make_node('Concat',[a,b],[out],name=out,axis=1));out=quant(out)
    out=conv('cv3',out,96,96,1)
    m=h.make_model(h.make_graph(nodes,'test',[h.make_tensor_value_info(x,T.FLOAT16,[1,96,8,8])],[h.make_tensor_value_info(out,T.FLOAT16,[1,96,8,8])],initializers),opset_imports=[h.make_opsetid('',19)])
    return onnx.shape_inference.infer_shapes(m)


class AlignmentTests(unittest.TestCase):
    def test_sparse_embedding_round_trip_and_no_new_boundaries(self):
        m=fixture();before=m.SerializeToString();new,r=derive(m)
        self.assertEqual(before,m.SerializeToString());self.assertEqual(len(new.graph.node),len(m.graph.node))
        self.assertEqual(r['extra_zero_macs_per_image'],1808793600)
        arrays={i.name:nh.to_array(i) for i in new.graph.initializer};old={i.name:nh.to_array(i) for i in m.graph.initializer}
        for n,a in old.items():
            if n not in r['changed_initializer_names']:np.testing.assert_array_equal(arrays[n],a)
        w='model.2.m.0.cv3.weight';np.testing.assert_array_equal(arrays[w][:,:48],old[w][:,:48]);np.testing.assert_array_equal(arrays[w][:,64:112],old[w][:,48:])
        self.assertFalse(arrays[w][:,48:64].any());self.assertFalse(arrays[w][:,112:].any())
    def test_shared_bias_must_be_rejected(self):
        m=fixture();n=next(n for n in m.graph.node if n.op_type=='Conv');m.graph.node.append(h.make_node('Identity',[n.input[2]],['leak'],name='outside'))
        with self.assertRaisesRegex(ValueError,'shared'):derive(m)
    def test_grouped_convolution_is_not_silently_padded(self):
        m=fixture();n=next(n for n in m.graph.node if n.op_type=='Conv')
        next(a for a in n.attribute if a.name=='group').i=2
        with self.assertRaisesRegex(ValueError,'dense'):derive(m)
    def test_nonzero_activation_zero_point_is_rejected(self):
        m=fixture();q=next(n for n in m.graph.node if n.op_type=='QuantizeLinear' and n.name.startswith(BLOCK))
        z=next(i for i in m.graph.initializer if i.name==q.input[2]);z.CopyFrom(nh.from_array(np.asarray(1,dtype=np.int8),z.name))
        with self.assertRaisesRegex(ValueError,'Asymmetric'):derive(m)
    def test_wrong_weight_quantization_axis_is_rejected(self):
        m=fixture();q=next(n for n in m.graph.node if n.op_type=='QuantizeLinear' and n.name.startswith('model.2.m.0.'))
        next(a for a in q.attribute if a.name=='axis').i=1
        with self.assertRaisesRegex(ValueError,'axis'):derive(m)


if __name__=='__main__':unittest.main()
