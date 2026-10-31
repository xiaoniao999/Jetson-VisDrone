"""Embed verified exact integer weights and epilogue parameters in one V3 graph."""
from pathlib import Path
import argparse,hashlib,json,shutil
import numpy as np,onnx
from onnx import helper,numpy_helper,TensorProto as T
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main(project,r):
    native=json.loads((r/'native_pull/native/COMPLETE.json').read_text());assert native['all_i8_exact'] and native['s32_exact']
    out=r/'plugin';out.mkdir(exist_ok=False)
    shutil.copyfile(project/'tools/conv5_direct/plugin.cpp',out/'plugin.cpp')
    names=['weight_c64_tap_oc_c64','alpha','bias'];types=[np.int8,np.float32,np.float32]
    initial=[numpy_helper.from_array(np.fromfile(r/'oracle'/(n+'.bin'),t),n)for n,t in zip(names,types)]
    inv=float(np.fromfile(r/'oracle/inverse_scale.bin',np.float32)[0])
    node=helper.make_node('VisDroneDirect5',['a',*names],['cls'],name='/model.5/DirectWindowConv',domain='jetson_visdrone',plugin_namespace='JetsonVisDrone',plugin_version='1',inverse_scale=inv)
    graph=helper.make_graph([node],'direct5',[helper.make_tensor_value_info('a',T.INT8,[4,768,80,80])],[helper.make_tensor_value_info('cls',T.INT8,[4,768,40,40])],initial)
    m=helper.make_model(graph,opset_imports=[helper.make_opsetid('',21),helper.make_opsetid('jetson_visdrone',1)],ir_version=10);onnx.checker.check_model(m);onnx.save(m,out/'candidate.onnx')
    old=project/'outputs/modelopt_conv35_pack_20261031_v1';shutil.copyfile(old/'graphs/conv5_reference.onnx',out/'reference.onnx')
    with(out/'READY.json').open('x')as f:json.dump(dict(files={p.name:sha(p)for p in out.iterdir()if p.is_file()and p.name!='READY.json'},qualified_kernel_sha256=sha(r/'source/implicit.cu'),native_library_sha256=native['library_sha256']),f,indent=2)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True);p.add_argument('--study',type=Path,required=True);a=p.parse_args();main(a.project.resolve(),a.study.resolve())
