"""Graph safety guards for the one-residual rewrite, independent of native CUDA."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh, TensorProto as T
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import modelopt_residual_fusion as fusion


def graph():
    b=fusion.BLOCK
    nodes=[h.make_node('DequantizeLinear',['r','rs','z'],['skip'],name='/model.2/m.0/cv1/act/Mul_output_0_DequantizeLinear'),
           h.make_node('Sigmoid',['x'],['sig'],name=b+'/cv2/act/Sigmoid'),
           h.make_node('Mul',['x','sig'],['activated'],name=b+'/cv2/act/Mul'),
           h.make_node('Add',['skip','activated'],['sum'],name=b+'/Add'),
           h.make_node('QuantizeLinear',['sum','os','z'],['out'],name=b+'/Add_output_0_QuantizeLinear')]
    constants=[nh.from_array(np.array(v,dtype=d),name=n) for n,v,d in
               [('rs',.0406494140625,np.float16),('os',.04254150390625,np.float16),('z',0,np.int8)]]
    return h.make_model(h.make_graph(nodes,'residual',
        [h.make_tensor_value_info('x',T.FLOAT16,[4,48,160,160]),h.make_tensor_value_info('r',T.INT8,[4,48,160,160])],
        [h.make_tensor_value_info('out',T.INT8,[4,48,160,160]),h.make_tensor_value_info('skip',T.FLOAT16,[4,48,160,160])],
        initializer=constants),opset_imports=[h.make_opsetid('',21)],ir_version=10)


class FusionGuards(unittest.TestCase):
    def apply(self, model, directory):
        src=Path(directory)/'parent.onnx';out=Path(directory)/'candidate.onnx'
        onnx.save(model,str(src))
        with patch.object(fusion,'PARENT_SHA',fusion.sha(src)):
            result=fusion.derive(src,out)
        return result,onnx.load(str(out))

    def test_binding_and_parameters_preserved(self):
        m=graph()
        with tempfile.TemporaryDirectory() as d:
            result,c=self.apply(m,d)
        self.assertEqual([x.SerializeToString() for x in m.graph.initializer],[x.SerializeToString() for x in c.graph.initializer])
        self.assertEqual([x.SerializeToString() for x in m.graph.output],[x.SerializeToString() for x in c.graph.output])
        plugin=next(x for x in c.graph.node if x.op_type==fusion.PLUGIN)
        self.assertEqual(list(plugin.input),['x','r'])
        self.assertEqual(list(plugin.output),['out'])
        self.assertEqual(result['added_zero_MACs'],0)
        self.assertEqual(result['original_nodes']-result['candidate_nodes'],3)

    def test_intermediate_fanout_rejected(self):
        m=graph();m.graph.node.append(h.make_node('Identity',['activated'],['extra'],name='extra'))
        with tempfile.TemporaryDirectory() as d,self.assertRaisesRegex(ValueError,'additional consumer'):
            self.apply(m,d)

    def test_nonzero_zero_point_rejected(self):
        m=graph();m.graph.initializer[2].CopyFrom(nh.from_array(np.array(1,dtype=np.int8),name='z'))
        with tempfile.TemporaryDirectory() as d,self.assertRaisesRegex(ValueError,'symmetric'):
            self.apply(m,d)

    def test_vector_scale_rejected(self):
        m=graph();m.graph.initializer[1].CopyFrom(nh.from_array(np.ones(48,dtype=np.float16),name='os'))
        with tempfile.TemporaryDirectory() as d,self.assertRaisesRegex(ValueError,'scalar'):
            self.apply(m,d)

    def test_wrong_parent_identity_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            src=Path(d)/'parent.onnx';onnx.save(graph(),str(src))
            with self.assertRaisesRegex(ValueError,'frozen parent'):
                fusion.derive(src,Path(d)/'candidate.onnx')


if __name__=='__main__':unittest.main()
