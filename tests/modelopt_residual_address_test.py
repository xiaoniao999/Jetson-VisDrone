"""Address coverage/bounds and graph-mutation safety before native validation."""
from pathlib import Path
import sys
import unittest
import numpy as np
from onnx import helper as h, TensorProto as T
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import modelopt_residual_address as address


def graph(version='2'):
    n=h.make_node(address.PLUGIN,['x','r'],['y'],domain='jetson_visdrone',
        plugin_namespace='JetsonVisDrone',plugin_version=version,
        residual_scale=.0406494140625,output_scale=.04254150390625)
    return h.make_model(h.make_graph([n],'local',
        [h.make_tensor_value_info('x',T.FLOAT16,[4,48,160,160]),h.make_tensor_value_info('r',T.INT8,[4,48,160,160])],
        [h.make_tensor_value_info('y',T.INT8,[4,48,160,160])]),
        opset_imports=[h.make_opsetid('',21),h.make_opsetid('jetson_visdrone',1)],ir_version=10)


class AddressSafety(unittest.TestCase):
    def test_all_physical_addresses_and_padding(self):
        # Every index reached by the actual4096x256 launch is unique, in bounds,
        # and agrees with the generic physical CHW32 channel classification.
        count=4*64*160*160
        i=np.arange(count,dtype=np.uint32)
        old=((i.astype(np.uint64)//(160*160*32))%2)*32+i%32
        new=((i//np.uint32(160*160*32))&1)*32+(i&31)
        self.assertTrue(np.array_equal(old,new))
        self.assertEqual(np.count_nonzero(new<48),4*48*160*160)
        threads=4096*256
        visits=np.zeros(count,dtype=np.uint8)
        for start in range(0,count,threads): visits[start:min(start+threads,count)]+=1
        self.assertTrue(np.all(visits==1))
        self.assertLess(count+threads,np.iinfo(np.uint32).max)

    def test_math_source_is_unchanged(self):
        root=Path(__file__).resolve().parents[1]/'tools/residual_fusion'
        a=(root/'residual_quantize.cu').read_text()
        b=(root/'residual_quantize_fixed.cu').read_text()
        def math(s): return s.split('        float v =',1)[1].split('\n    }\n}',1)[0]
        self.assertEqual(math(a),math(b))
        self.assertIn('dims.d[2] != 160 || in[0].dims.d[3] != 160',b)
        self.assertIn('std::min<int64_t>((count+255)/256, 4096)',b)

    def test_only_version_attribute_changes(self):
        m=graph();expected=graph('3')
        self.assertEqual(address.upgrade(m).SerializeToString(),expected.SerializeToString())

    def test_wrong_version_rejected(self):
        with self.assertRaisesRegex(ValueError,'version'):address.upgrade(graph('1'))

    def test_additional_plugin_rejected(self):
        m=graph();m.graph.node.append(m.graph.node[0])
        with self.assertRaisesRegex(ValueError,'exactly one'):address.upgrade(m)


if __name__=='__main__':unittest.main()
