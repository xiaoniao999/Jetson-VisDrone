"""Exact coordinate/weight/QDQ guards for the sole spatial reindex candidate."""
from pathlib import Path
import json,sys,unittest
import numpy as np,onnx
from onnx.reference.ops.op_space_to_depth import SpaceToDepth
P=Path(__file__).resolve().parents[1];sys.path.insert(0,str(P/'tools'))
import modelopt_conv0_s2d as s2d

class Equivalence(unittest.TestCase):
    def test_phase_order_matches_official_reference(self):
        x=np.arange(2*3*8*10,dtype=np.int32).reshape(2,3,8,10)
        actual=SpaceToDepth._run(None,x,blocksize=2)[0]
        np.testing.assert_array_equal(s2d.phase2(x),actual)
    def test_no_pixel_loss(self):
        x=np.arange(2*3*8*10,dtype=np.int32).reshape(2,3,8,10);y=s2d.phase2(x)
        z=y.reshape(2,2,2,3,4,5).transpose(0,3,4,1,5,2).reshape(x.shape)
        np.testing.assert_array_equal(x,z)
    def test_all_real_axis_coordinates(self):
        for o in range(320):
            for tap in range(3):
                k=0 if tap==0 else 1;phase=(tap+1)%2
                self.assertEqual(2*o+tap-1,2*(o+k-1)+phase)
    def test_weight_slots_and_zero_fill(self):
        w=np.arange(96*27,dtype=np.int16).reshape(96,3,3,3);v,mapping=s2d.reindex_weights(w)
        self.assertEqual(v.shape,(96,12,2,2));self.assertEqual(len(mapping),27)
        mask=np.ones((12,2,2),bool)
        for c,ry,rx,ch,ky,kx in mapping:
            np.testing.assert_array_equal(v[:,ch,ky,kx],w[:,c,ry,rx]);mask[ch,ky,kx]=False
        self.assertEqual(int(mask.sum()),21);self.assertTrue((v[:,mask]==0).all())
    def test_scalar_integer_convolution(self):
        rng=np.random.default_rng(29);x=rng.integers(-128,128,(2,3,8,10),dtype=np.int32);w=rng.integers(-128,128,(5,3,3,3),dtype=np.int32)
        v,_=s2d.reindex_weights(w);y=s2d.phase2(x);old=np.zeros((2,5,4,5),np.int64);new=np.zeros_like(old)
        for n in range(2):
            for o in range(5):
                for row in range(4):
                    for col in range(5):
                        for c in range(3):
                            for ky in range(3):
                                for kx in range(3):
                                    yy,xx=2*row+ky-1,2*col+kx-1
                                    if 0<=yy<8 and 0<=xx<10:old[n,o,row,col]+=int(x[n,c,yy,xx])*int(w[o,c,ky,kx])
                        for c in range(12):
                            for ky in range(2):
                                for kx in range(2):
                                    yy,xx=row+ky-1,col+kx-1
                                    if 0<=yy<4 and 0<=xx<5:new[n,o,row,col]+=int(y[n,c,yy,xx])*int(v[o,c,ky,kx])
        np.testing.assert_array_equal(old,new)
    def test_original_quantization_formula_byteexact(self):
        root=P/'tools/input_pack';old=(root/'input_quantize_pack.cu').read_text();new=(root/'input_quantize_s2d.cu').read_text()
        def body(t):return t[t.index('__device__ __forceinline__ uint32_t quantize('):t.index('\n__global__')]
        self.assertEqual(body(old),body(new));self.assertIn('<<<blocks,256,0,stream>>>',new);self.assertIn('4096',new)
    def test_actual_graph_and_scales(self):
        source=P/'outputs/modelopt_fp16_family_20261029_v1/full_quality_qualified/graph/model.onnx';m=onnx.load(source);v,proof=s2d.rewrite(m)
        self.assertTrue(proof['other_weights_scales_bias_byteexact']);self.assertTrue(proof['no_pixel_discard']);onnx.checker.check_model(v)
        self.assertEqual(proof['external_input_shape'],[4,3,640,640]);self.assertEqual(proof['new_dense_ONNX_MACs_B4']-proof['original_semantic_MACs_B4'],proof['inserted_zero_MACs_B4'])
    def test_new_plugin_does_not_shadow_original(self):
        text=(P/'tools/input_pack/input_quantize_s2d.cu').read_text();self.assertNotIn('"VisDroneInputQuantizePack"',text);self.assertIn('namespace visdrone_stem_s2d',text);self.assertIn('"VisDroneStemSpaceToDepthPack"',text)
    def test_native_root_metadata_closure(self):
        plan=json.loads((P/'outputs/modelopt_conv0_20261029_v1/s2d_candidate_v1/native_plan.json').read_text())
        root='/home/zhang/Jetson-VisDrone/outputs/modelopt_conv0_20261029_v1/'
        for name in ['reused_tools.json','original_runner_identity.json','board_property_probe.json']:
            self.assertIn(root+name,plan['external_assets_sha256'])

if __name__=='__main__':unittest.main(verbosity=2)
