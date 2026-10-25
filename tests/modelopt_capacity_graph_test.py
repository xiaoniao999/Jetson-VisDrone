"""Meaningful guards against changing precision or flattening different batch members."""
from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh,TensorProto as T
from onnx.reference import ReferenceEvaluator
from modelopt_capacity_graph import derive_batch

def model(shared=False):
    nodes=[];name='images'
    for i in range(15):
        shape=f'shape{i}';out=f'x{i}' if i<14 else 'output0'
        target=[1,3,640,640] if i<14 else [1,15,8400]
        nodes.append(h.make_node('Constant',[],[shape],name=f'c{i}',value=nh.from_array(np.array(target,np.int64))))
        # The final slice makes this synthetic graph preserve enough elements
        # for the required output binding without cross-member mixing.
        if i==14:
            nodes.append(h.make_node('Flatten',[name],['flat'],name='flat',axis=1))
            nodes.append(h.make_node('Slice',['flat','starts','ends','axes'],['small'],name='slice'))
            name='small'
        nodes.append(h.make_node('Reshape',[name,shape],[out],name=f'r{i}'));name=out
    if shared:nodes.append(h.make_node('Identity',['shape0'],['extra'],name='shared'))
    g=h.make_graph(nodes,'guard',[h.make_tensor_value_info('images',T.FLOAT,[1,3,640,640])],
        [h.make_tensor_value_info('output0',T.FLOAT,[1,15,8400])],
        [nh.from_array(np.array([0],np.int64),'starts'),nh.from_array(np.array([126000],np.int64),'ends'),nh.from_array(np.array([1],np.int64),'axes')])
    return h.make_model(g,opset_imports=[h.make_opsetid('',17)],ir_version=10)

class CapacityGraphTests(unittest.TestCase):
    def test_distinct_batch_members_remain_distinct(self):
        original=model();derived,change=derive_batch(original,4)
        x=np.stack([np.full((3,640,640),v,np.float32) for v in [0,.1,.5,1]])
        got=ReferenceEvaluator(derived).run(None,{'images':x})[0]
        for i in range(4):np.testing.assert_array_equal(got[i],ReferenceEvaluator(original).run(None,{'images':x[i:i+1]})[0][0])
        self.assertEqual(len(change['changed_constants']),15)
        self.assertEqual([a.SerializeToString() for a in original.graph.initializer],[a.SerializeToString() for a in derived.graph.initializer])
    def test_shared_shape_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'Shared/ambiguous'):derive_batch(model(True),2)
    def test_unsupported_batch_rejected(self):
        with self.assertRaises(ValueError):derive_batch(model(),8)
    def test_batch1_does_not_change_graph(self):
        m=model();n,_=derive_batch(m,1);self.assertEqual(m.SerializeToString(),n.SerializeToString())

if __name__=='__main__':unittest.main(verbosity=2)
