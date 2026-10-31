"""Fixed exact model.5 experiment; create independent integer oracles before GPU work."""
from pathlib import Path
import argparse, hashlib, json, time, shutil
import numpy as np
import onnx, onnxruntime as ort, torch
from onnx import helper, numpy_helper, TensorProto as T
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def write(f,v):
    with Path(f).open('x') as s:json.dump(v,s,ensure_ascii=False,indent=2);s.write('\n')
def prepare(project,root):
    root.mkdir(exist_ok=False);d=root/'oracle';d.mkdir();source=root/'source';source.mkdir()
    for n in ['implicit.cu','probe.cpp','prepare.py']:shutil.copyfile(project/'tools/conv5_direct'/n,source/n)
    old=project/'outputs/modelopt_conv35_pack_20261031_v1';graph=old/'graphs/conv5_reference.onnx'
    m=onnx.load(graph);init={t.name:numpy_helper.to_array(t)for t in m.graph.initializer}
    q=next(n for n in m.graph.node if n.op_type=='QuantizeLinear' and n.input[0]=='model.5.conv.weight')
    qm=helper.make_model(helper.make_graph([q],'unchanged_weight_quantizer',[],[helper.make_tensor_value_info(q.output[0],T.INT8,[768,768,3,3])],[t for t in m.graph.initializer if t.name in q.input]),opset_imports=[helper.make_opsetid('',21)],ir_version=10)
    onnx.save(qm,d/'weight_quantizer.onnx');w=ort.InferenceSession(qm.SerializeToString(),providers=['CPUExecutionProvider']).run(None,{})[0]
    assert w.shape==(768,768,3,3) and w.dtype==np.int8
    ws=np.asarray(init['model.5.conv.weight_scale_2'],np.float32);sx=np.float32(init['/model.4/cv2/act/Mul_output_0_scale_2']);sy=np.float32(init['/model.5/act/Mul_output_0_scale_1'])
    assert np.array_equal(init['model.5.conv.weight_scale_1'],init['model.5.conv.weight_scale_2'])
    assert all(np.all(v==0)for k,v in init.items()if 'zero_point' in k)
    w.tofile(d/'weight_oihw.bin');w.reshape(768,12,64,9).transpose(1,3,0,2).copy().tofile(d/'weight_c64_tap_oc_c64.bin')
    (ws*sx).astype('<f4').tofile(d/'alpha.bin');init['model.5.conv.bias'].astype('<f4').tofile(d/'bias.bin');np.array(1/sy,dtype='<f4').tofile(d/'inverse_scale.bin')
    write(d/'parameters.json',dict(input_scale=float(sx),output_scale=float(sy),inverse_scale=float(np.float32(1/sy)),weight_order='[Cin/64=12,tap9,Cout768,Cin64]',original_quantizer=True))
    ready=json.loads((old/'NATIVE_READY.json').read_text())
    write(root/'PLAN.json',dict(scope='fixed_model5_direct_shared_window_INT8',parent_graph_sha256='b42ca6c01206068c564e1f2ac69d0591931741e0366b4bd6e2bdc1c567876f10',reference_engine_sha256='a897e6e7689ca434c8e090219fec5e58ab71d95901c030dc078602f423eb9883',reference_tactic='0xad8a45d1c06da185',tile=[128,128,64],stages=3,threads=128,shared_bytes=49152,global_window_bytes=0,weight_values_preserved=True,precision_gate_unchanged=True,new_mechanism='Direct CHW32 asynchronous gather to simple shared tiles, no global window and no spatial-reuse metadata',risk='Extra gather instructions/synchronization and duplicate loads may still exceed native implicit Conv.',adopted=False))
    torch.set_num_threads(4);weight=torch.from_numpy(w.astype(np.float64).reshape(768,-1));results=[]
    for mode in ['generated','real']:
        f=root/mode;f.mkdir();start=time.monotonic();p=old/f'native_pull/qualification/conv5_{mode}'
        for a,b in [('a.bin','a.bin'),('reference.cls.bin','reference.i8.bin')]:shutil.copyfile(p/a,f/b)
        physical=np.fromfile(f/'a.bin',np.int8).reshape(4,24,80,80,32);logical=physical.transpose(0,1,4,2,3).reshape(4,768,80,80)
        answers=[]
        for batch in range(4):
            x=torch.from_numpy(logical[batch:batch+1].astype(np.float64));patch=torch.nn.functional.unfold(x,3,padding=1,stride=2)[0];y=weight@patch
            assert torch.isfinite(y).all() and torch.equal(y,torch.round(y)) and float(y.abs().max())<2**31
            answers.append(y.numpy().astype(np.int32).reshape(768,40,40))
        answer=np.stack(answers).reshape(4,24,32,40,40).transpose(0,1,3,4,2).copy();answer.tofile(f/'oracle.s32.bin')
        results.append(dict(mode=mode,wall_seconds=time.monotonic()-start,maximum_abs_acc=int(np.abs(answer.astype(np.int64)).max())));print(results[-1],flush=True)
    write(root/'ORACLE_COMPLETE.json',dict(results=results,proof='INT8 products and all partial sums bounded by6912*128*128=113246208<2^53. CPU FP64 GEMM is exact integer arithmetic here; independent layout/order from GPU.',source_graph_sha256=sha(graph)))
    assets={str(f.relative_to(root)):sha(f)for f in root.rglob('*')if f.is_file()}
    write(root/'READY.json',dict(files=assets,device=ready['accepted_properties'],property_probe=ready['property_probe'],external=ready['external'],LD_PRELOAD=ready['LD_PRELOAD'],checker=ready['checker']))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--project',type=Path,required=True);a.add_argument('--study',type=Path,required=True);v=a.parse_args();prepare(v.project.resolve(),v.study.resolve())
