import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from modelopt_conv35_pack import pack_numpy,reorder_weights,rewrite
class ExactWindowTest(unittest.TestCase):
    def test_full_signed_integer_dot_and_padding(self):
        rng=np.random.default_rng(35);x=rng.integers(-128,128,(2,64,8,10),dtype=np.int16).astype(np.int8)
        w=rng.integers(-128,128,(17,64,3,3),dtype=np.int16).astype(np.int8)
        z=pack_numpy(x).astype(np.int64);v=reorder_weights(w)[:,:,0,0].astype(np.int64)
        got=np.einsum('ok,nkyx->noyx',v,z)
        padded=np.pad(x.astype(np.int64),((0,0),(0,0),(1,1),(1,1)));expected=np.zeros_like(got)
        for y in range(4):
            for xx in range(5):expected[:,:,y,xx]=np.einsum('ocr s,ncr s->no'.replace(' ',''),w.astype(np.int64),padded[:,:,2*y:2*y+3,2*xx:2*xx+3])
        np.testing.assert_array_equal(expected,got)
    def test_physical_chw32_vector_mapping(self):
        x=np.arange(2*64*8*8,dtype=np.int32).reshape(2,64,8,8)
        packed=pack_numpy(x).reshape(2,18,32,4,4).transpose(0,1,3,4,2)
        for batch in range(2):
            for cg in range(2):
                for tap in range(9):
                    for y,xx in [(0,0),(1,2),(3,3)]:
                        iy,ix=2*y+tap//3-1,2*xx+tap%3-1
                        want=x[batch,cg*32:(cg+1)*32,iy,ix]if iy>=0 and ix>=0 else np.zeros(32,np.int32)
                        np.testing.assert_array_equal(packed[batch,cg*9+tap,y,xx],want)
    def test_per_output_quantization_commutes_with_reorder(self):
        rng=np.random.default_rng(5);w=rng.normal(size=(32,64,3,3)).astype(np.float16);scale=np.linspace(.01,.08,32,dtype=np.float32)
        quant=lambda a:np.clip(np.rint(a.astype(np.float32)/scale[:,None,None,None]),-128,127).astype(np.int8)
        np.testing.assert_array_equal(quant(reorder_weights(w)),reorder_weights(quant(w)))
    def test_reject_incompatible_channels(self):
        with self.assertRaises(AssertionError):pack_numpy(np.zeros((1,33,8,8),np.int8))
    def test_only_requested_layer_can_change(self):
        import onnx
        from onnx import numpy_helper
        p=Path(__file__).resolve().parents[1]/'outputs/modelopt_m2_20261031_v1/full_model/graph/model.onnx'
        m=onnx.load(p)
        for index in [3,5]:
            changed,case=rewrite(m,index)
            before={t.name:t.SerializeToString()for t in m.graph.initializer};different=[t.name for t in changed.graph.initializer if t.SerializeToString()!=before[t.name]]
            self.assertEqual(different,[f'model.{index}.conv.weight']);self.assertTrue(case['scales_bias_byteexact'])
            w={t.name:numpy_helper.to_array(t)for t in changed.graph.initializer}[different[0]]
            original={t.name:numpy_helper.to_array(t)for t in m.graph.initializer}[different[0]]
            np.testing.assert_array_equal(w.reshape(case['C'],case['C']//32,9,32).transpose(0,1,3,2).reshape(original.shape),original)
if __name__=='__main__':unittest.main()
