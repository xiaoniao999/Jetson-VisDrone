from pathlib import Path
import copy,hashlib,json,sys,unittest
import numpy as np
import onnx
from onnx import helper,numpy_helper
P=Path(__file__).resolve().parents[1];sys.path.insert(0,str(P/'tools'))
import modelopt_p3_dw_local as local
import modelopt_p3_local as original
R=P/'outputs/modelopt_p3_dw_20261030_v1';C=R/'fusion_candidate_v1';D=R/'local_fusion_v1'
read=lambda f:json.loads(Path(f).read_text());sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
class FusionQualification(unittest.TestCase):
    def setUp(self):self.p=read(D/'local_plan.json')
    def test_actual_plan(self):local.validate_plan(self.p)
    def test_existing_timing_protocol_identical(self):
        for profile in [False,True]:self.assertEqual(local.command(D,self.p['identity'],'packed',D/'result',profile),original.command(D,self.p['identity'],'packed',D/'result',profile))
    def reject(self,change):
        change(self.p)
        with self.assertRaises(ValueError):local.validate_plan(self.p)
    def test_C1_required(self):self.reject(lambda p:p['rounds'][0]['command'].__setitem__(p['rounds'][0]['command'].index('--infStreams=1'),'--infStreams=2'))
    def test_no_short_warmup(self):self.reject(lambda p:p['rounds'][0]['command'].__setitem__(p['rounds'][0]['command'].index('--warmUp=2000'),'--warmUp=0'))
    def test_no_lower_gate(self):self.reject(lambda p:p.update(minimum_local_reduction_percent=1))
    def test_no_shrunken_scope(self):self.reject(lambda p:p['identity'].update(original_semantic_Conv_count=1))
    def test_fixed_B4(self):self.reject(lambda p:p['identity'].update(supported_static_batch=2))
    def test_seven_libraries(self):self.reject(lambda p:p['identity']['libraries'].pop('p3_dw_fused'))
    def test_no_order_change(self):self.reject(lambda p:p['order'].__setitem__(0,'packed'))
    def test_all_bit_patterns_and_raw_boundaries(self):
        q=read(D/'NUMERICAL_COMPLETE.json');self.assertEqual(q['silu_all_half_comparison']['elements'],9830400);self.assertEqual(q['silu_all_half_comparison']['all_bitwise_mismatches'],0)
        for v in q['results'].values():
            for x in v.values():self.assertEqual(x['mismatches'],0);self.assertEqual(x['expected_sha256'],x['actual_sha256'])
    def test_original_three_exports_and_current_reference(self):
        q=read(D/'native_review.json');self.assertTrue(q['all10_reference_tactics_match_current_full']);self.assertTrue(q['other9_Conv_tactics_and_formats_preserved'])
        for case in ['generated','real']:
            self.assertEqual(q['results'][case+'_reference'],q['results'][case+'_candidate'])
            for label,source in [('reference','reference'),('packed','candidate')]:
                for out in ['cls','reg','neck']:self.assertEqual(sha(D/'qualified_outputs'/(case+'_'+label+'.'+out+'.bin')),q['results'][case+'_'+source][out])
    def test_graph_original_values_and_other_nodes(self):
        a=onnx.load(str(D/'graph_reference.onnx'));b=onnx.load(str(D/'graph_candidate.onnx'));gone=set(read(D/'GRAPH_REWRITE.json')['removed'])
        self.assertEqual([x.SerializeToString() for x in a.graph.initializer],[x.SerializeToString() for x in b.graph.initializer]);self.assertEqual([x.SerializeToString() for x in a.graph.node if x.name not in gone],[x.SerializeToString() for x in b.graph.node if x.name!='P3DepthwiseSiLUFusionPlugin'])
        plugin=next(x for x in b.graph.node if x.name=='P3DepthwiseSiLUFusionPlugin');attrs={v.name:helper.get_attribute_value(v) for v in plugin.attribute};w=np.fromfile(C/'candidate_pull/native_oracles/generated.weights.bin',dtype='i1');np.testing.assert_array_equal(attrs['weights'],w)
    def test_tile_outputs_partition_and_shared_bounds(self):
        owners={(t//4,(t%4)*8+k) for t in range(256) for k in range(8)};self.assertEqual(len(owners),64*32);self.assertEqual(4800*len(owners),9830400)
        for t in range(256):
            p=t//4;y,x=p//8,p%8;ch=(t%4)*8
            for k in range(9):
                base=((y+k//3)*10+x+k%3)*32+ch;self.assertEqual(base%8,0);self.assertLess(base+7,3200)
    def test_shared_bank_model_for_64bit_reads(self):
        # Each 128B half-warp subtransaction has32 distinct words; weights
        # broadcast repeated identical addresses. This is a static model,not NCU.
        for cy in range(8):
            for k in range(9):
                for halfwarp in [0,16]:
                    words=[]
                    for lane in range(halfwarp,halfwarp+16):
                        pixel=cy*8+lane//4;idx=((pixel//8+k//3)*10+pixel%8+k%3)*32+(lane%4)*8
                        words.extend([idx//4,(idx+4)//4])
                    self.assertEqual(len({x%32 for x in words}),32)
    def test_global_vector_alignment_and_complete_halo(self):
        self.assertEqual({(t//2,(t%2)*16+i) for t in range(200) for i in range(16)},{(p,c) for p in range(100) for c in range(32)})
        for n in [0,3]:
            for cb in [0,352]:
                for ty in [0,1,9]:
                    for tx in [0,1,9]:
                        for t in range(200):
                            p=t//2;y=ty*8+p//10-1;x=tx*8+p%10-1
                            if 0<=y<80 and 0<=x<80:
                                idx=((n*80+y)*80+x)*384+cb+(t%2)*16;self.assertEqual(idx%16,0);self.assertLess(idx+15,9830400)
    def test_production_code_identity_not_efficiency(self):
        q=read(D/'DEVICE_CODE_IDENTITY.json');self.assertEqual(q['instructions'],656);self.assertEqual(q['source_sha256'],sha(P/'tools/p3_dw/fused_dw_silu.cu'));self.assertTrue(all(a==b=='0' for a,b in q['spills']));self.assertEqual(q['extra_device_constants_bytes_per_context'],6528)
if __name__=='__main__':unittest.main(verbosity=2)
