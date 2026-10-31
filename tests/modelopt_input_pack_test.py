from pathlib import Path
import copy,sys,tempfile,unittest
import numpy as np
import onnx
from onnx import helper as h,numpy_helper as nh,TensorProto as T
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import modelopt_input_pack as graph
import modelopt_input_pack_local as local

def model():
 cs=[nh.from_array(np.array(v,d),n) for n,v,d in [('s1',.007843017578125,np.float16),('s2',.007843017578125,np.float16),('z1',0,np.int8),('z2',0,np.int8)]]
 ns=[h.make_node('Cast',['images'],['images_cast_to_fp16'],name=graph.CAST,to=T.FLOAT16),h.make_node('QuantizeLinear',['images_cast_to_fp16','s1','z1'],['q'],name=graph.QUANT),h.make_node('DequantizeLinear',['q','s2','z2'],['out'],name='images_DequantizeLinear')]
 return h.make_model(h.make_graph(ns,'guard',[h.make_tensor_value_info('images',T.FLOAT,[4,3,640,640])],[h.make_tensor_value_info('out',T.FLOAT16,[4,3,640,640])],initializer=cs),opset_imports=[h.make_opsetid('',21)],ir_version=10)
class GraphGuards(unittest.TestCase):
 def test_preserves_all_learned_and_downstream_values(self):
  m=model();before=[v.SerializeToString() for v in m.graph.initializer];dq=m.graph.node[-1].SerializeToString();m,s=graph.replace(m);self.assertEqual(before,[v.SerializeToString() for v in m.graph.initializer]);self.assertEqual(dq,m.graph.node[-1].SerializeToString());self.assertEqual(s,.007843017578125);self.assertEqual(list(m.graph.node[0].input),['images']);onnx.checker.check_model(m)
 def test_rejects_extra_cast_consumer(self):
  m=model();m.graph.node.append(h.make_node('Identity',['images_cast_to_fp16'],['extra'],name='extra'))
  with self.assertRaisesRegex(ValueError,'consumer'):graph.replace(m)
 def test_rejects_extra_quant_consumer(self):
  m=model();m.graph.node.append(h.make_node('Identity',['q'],['extra'],name='extra'))
  with self.assertRaisesRegex(ValueError,'consumer'):graph.replace(m)
 def test_rejects_asymmetric_zero(self):
  m=model();m.graph.initializer[2].CopyFrom(nh.from_array(np.array(1,np.int8),'z1'))
  with self.assertRaisesRegex(ValueError,'scale/zero'):graph.replace(m)
 def test_rejects_different_dequant_scale(self):
  m=model();m.graph.initializer[1].CopyFrom(nh.from_array(np.array(.01,np.float16),'s2'))
  with self.assertRaisesRegex(ValueError,'DQ scale'):graph.replace(m)
 def test_rejects_wrong_parent_without_writing_output(self):
  with tempfile.TemporaryDirectory() as q:
   p=Path(q);(p/'wrong.onnx').write_bytes(b'wrong')
   with self.assertRaisesRegex(ValueError,'frozen'):graph.derive(p/'wrong.onnx',p/'candidate')
   self.assertFalse((p/'candidate').exists())
class ProtocolGuards(unittest.TestCase):
 def plan(self):
  p=Path('/board/study');identity=dict(LD_PRELOAD='/board/lib.so',engines={n:dict(path='/board/'+n+'.engine') for n in local.LABELS});return dict(scope=local.SCOPE,order=local.ORDER,minimum_local_reduction_percent=5.,study_on_board=str(p),identity=identity,environment=dict(LD_PRELOAD=identity['LD_PRELOAD']),rounds=[dict(id=f'{i:02d}_{n}',label=n,command=local.command(p,identity,n,p/'local_measurement'/f'{i:02d}_{n}')) for i,n in enumerate(local.ORDER,1)])
 def test_rejects_free_prequantized_input(self):
  p=self.plan();p['rounds'][0]['command'][6]='--loadInputs=images:/free/quantized.bin'
  with self.assertRaises(Exception):local.validate_plan(p)
 def test_rejects_weakening_gate(self):
  p=self.plan();p['minimum_local_reduction_percent']=0.
  with self.assertRaises(Exception):local.validate_plan(p)
 def test_rejects_shortened_sampling(self):
  p=self.plan();p['rounds'][0]['command'][p['rounds'][0]['command'].index('--iterations=400')]='--iterations=1'
  with self.assertRaises(Exception):local.validate_plan(p)
 def process(self,root,pid,ppid,args):
  d=root/str(pid);d.mkdir();(d/'stat').write_text(f'{pid} (process with space) S {ppid} 0 0');(d/'cmdline').write_bytes(b'\0'.join(x.encode() for x in args)+b'\0')
 def test_missing_children_uses_ppid_and_exact_argv(self):
  with tempfile.TemporaryDirectory() as q:
   p=Path(q);self.process(p,10,1,['timeout']);self.process(p,11,10,['/usr/bin/trtexec','expected']);self.process(p,12,1,['/usr/bin/trtexec','expected']);self.process(p,13,10,['/usr/bin/trtexec','other']);self.assertEqual(local.find_child(10,['/usr/bin/trtexec','expected'],p),11)
 def test_multiple_exact_children_fail(self):
  with tempfile.TemporaryDirectory() as q:
   p=Path(q);self.process(p,10,1,['timeout']);self.process(p,11,10,['/usr/bin/trtexec']);self.process(p,12,10,['/usr/bin/trtexec'])
   with self.assertRaises(Exception):local.find_child(10,['/usr/bin/trtexec'],p)
 def test_wrapper_rss_is_never_substituted(self):
  with tempfile.TemporaryDirectory() as q:
   p=Path(q);self.process(p,10,1,['timeout']);self.assertIsNone(local.find_child(10,['/usr/bin/trtexec'],p))
if __name__=='__main__':unittest.main()
