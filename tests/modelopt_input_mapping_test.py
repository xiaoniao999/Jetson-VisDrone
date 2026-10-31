"""Guard the actual accepted graph and single version change before native builds."""
from pathlib import Path
import sys,unittest
import onnx
from onnx import helper as h
P=Path(__file__).resolve().parents[1];sys.path.insert(0,str(P/'tools'))
import modelopt_input_mapping as m
class GraphGuards(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.parent=onnx.load(str(P/'outputs/modelopt_concat_m1_20261028_v1/full_quality_qualified/graph/model.onnx'))
    def model(self):r=onnx.ModelProto();r.CopyFrom(self.parent);return r
    def node(self,x):return next(n for n in x.graph.node if n.name==m.NODE)
    def test_one_version_attribute_only(self):
        result=m.replace(self.parent);self.assertEqual(m.attrs(self.node(result))['plugin_version'],b'2')
        n=self.node(result)
        for a in n.attribute:
            if a.name=='plugin_version':a.s=b'1'
        self.assertEqual(result.SerializeToString(),self.parent.SerializeToString())
    def test_no_mutation_of_parent(self):
        before=self.parent.SerializeToString();m.replace(self.parent);self.assertEqual(before,self.parent.SerializeToString())
    def test_wrong_version_rejected(self):
        x=self.model()
        for a in self.node(x).attribute:
            if a.name=='plugin_version':a.s=b'2'
        with self.assertRaises(ValueError):m.replace(x)
    def test_wrong_scale_rejected(self):
        x=self.model()
        for a in self.node(x).attribute:
            if a.name=='scale':a.f=.01
        with self.assertRaises(ValueError):m.replace(x)
    def test_wrong_namespace_rejected(self):
        x=self.model()
        for a in self.node(x).attribute:
            if a.name=='plugin_namespace':a.s=b'Other'
        with self.assertRaises(ValueError):m.replace(x)
    def test_extra_attribute_rejected(self):
        x=self.model();self.node(x).attribute.append(h.make_attribute('unrequested',1))
        with self.assertRaises(ValueError):m.replace(x)
    def test_extra_consumer_rejected(self):
        x=self.model();x.graph.node.append(h.make_node('Identity',['images_QuantizeLinear_Output'],['unexpected'],name='extra'))
        with self.assertRaises(ValueError):m.replace(x)
    def test_missing_plugin_rejected(self):
        x=self.model();self.node(x).name='missing'
        with self.assertRaises(ValueError):m.replace(x)
if __name__=='__main__':unittest.main()
