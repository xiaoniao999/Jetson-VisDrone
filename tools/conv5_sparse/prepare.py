"""A model.5-only 2:4 magnitude mask for hardware screening, never deployment."""
from pathlib import Path
import argparse,hashlib,json,shutil
import numpy as np,onnx,onnxruntime as ort
from onnx import helper,numpy_helper,TensorProto as T
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def write(f,v):
    with Path(f).open('x')as s:json.dump(v,s,ensure_ascii=False,indent=2);s.write('\n')
def mask24(w):
    o,c,r,s=w.shape;assert c%4==0
    groups=w.transpose(0,2,3,1).reshape(o,r,s,c//4,4)
    order=np.argsort(np.abs(groups.astype(np.float32)),axis=-1,kind='stable')
    mask=np.ones(groups.shape,dtype=np.bool_);np.put_along_axis(mask,order[...,:2],False,axis=-1)
    return mask.reshape(o,r,s,c).transpose(0,3,1,2).copy()
def prepare(project,root):
    source=project/'outputs/modelopt_m2_20261031_v1/full_model/graph/model.onnx'
    assert sha(source)=='b42ca6c01206068c564e1f2ac69d0591931741e0366b4bd6e2bdc1c567876f10'
    root.mkdir(exist_ok=False);g=root/'graphs';g.mkdir();s=root/'source';s.mkdir();fixtures=root/'fixtures';fixtures.mkdir()
    old=project/'outputs/modelopt_conv35_pack_20261031_v1';shutil.copyfile(old/'graphs/conv5_reference.onnx',g/'original.onnx')
    m=onnx.load(g/'original.onnx');weight=next(v for v in m.graph.initializer if v.name=='model.5.conv.weight');w=numpy_helper.to_array(weight);mask=mask24(w);pruned=np.where(mask,w,np.float16(0))
    assert np.array_equal(pruned[mask],w[mask]) and np.all(pruned[~mask]==0)
    np.save(root/'mask.npy',mask);weight.CopyFrom(numpy_helper.from_array(pruned,weight.name))
    onnx.checker.check_model(m);onnx.save(m,g/'masked.onnx')
    before=onnx.load(g/'original.onnx');assert [n.SerializeToString()for n in before.graph.node]==[n.SerializeToString()for n in m.graph.node]
    assert all(a.SerializeToString()==b.SerializeToString()for a,b in zip(before.graph.initializer,m.graph.initializer)if a.name!='model.5.conv.weight')
    qnode=next(n for n in m.graph.node if n.op_type=='QuantizeLinear'and n.input[0]=='model.5.conv.weight')
    qm=helper.make_model(helper.make_graph([qnode],'actual_original_weight_quantizer',[],[helper.make_tensor_value_info(qnode.output[0],T.INT8,list(w.shape))],[v for v in m.graph.initializer if v.name in qnode.input]),opset_imports=[helper.make_opsetid('',21)],ir_version=10)
    onnx.save(qm,g/'masked_weight_quantizer.onnx');qw=ort.InferenceSession(qm.SerializeToString(),providers=['CPUExecutionProvider']).run(None,{})[0]
    counts=np.count_nonzero(qw.transpose(0,2,3,1).reshape(768,3,3,192,4),axis=-1);assert counts.max()<=2
    qw.tofile(root/'masked_weight_i8.bin')
    for mode in ['generated','real']:
        d=fixtures/mode;d.mkdir();shutil.copyfile(old/f'native_pull/qualification/conv5_{mode}/a.bin',d/'a.bin')
    for n in ['builder.cpp','prepare.py','native.py']:shutil.copyfile(project/'tools/conv5_sparse'/n,s/n)
    ready=json.loads((old/'NATIVE_READY.json').read_text());external=ready['external'].copy()
    engine='/home/zhang/Jetson-VisDrone/outputs/modelopt_conv35_pack_20261031_v1/build/conv5_reference/model.engine'
    external[engine]='a897e6e7689ca434c8e090219fec5e58ab71d95901c030dc078602f423eb9883'
    write(root/'PLAN.json',dict(scope='model5_only_sparse_hardware_first',parent_sha256=sha(source),weight_groups=int(counts.size),actual_quantized_groups_eligible=int(np.sum(counts<=2)),keep_slots_fraction=float(mask.mean()),removed_weight_energy_fraction=float(np.square(w.astype(np.float64)[~mask]).sum()/np.square(w.astype(np.float64)).sum()),same_graph_dense_and_sparse=True,only_changed_initializer='model.5.conv.weight',reference_engine=engine,training_started=False,accuracy_not_qualified=True,adopted=False,decision='First prove selected sparse tactic and complete target benefit. Train only if hardware benefit is present. Retain original accuracy acceptance gates unless user explicitly changes them.'))
    write(root/'READY.json',dict(files={str(f.relative_to(root)):sha(f)for f in root.rglob('*')if f.is_file()},external=external,LD_PRELOAD=ready['LD_PRELOAD'],device=ready['accepted_properties'],property_probe=ready['property_probe'],checker=ready['checker']))
    print('2:4 quantized eligible groups',counts.size,'removed energy',float(np.square(w.astype(np.float64)[~mask]).sum()/np.square(w.astype(np.float64)).sum()),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--project',type=Path,required=True);a.add_argument('--study',type=Path,required=True);v=a.parse_args();prepare(v.project.resolve(),v.study.resolve())
