"""Bound one pure-layout mechanism at two measured model19 boundaries."""
from pathlib import Path
import json,hashlib,shutil
import onnx
from onnx import helper as H,TensorProto as T
import numpy as np
P=Path(__file__).resolve().parents[2];R=P/'outputs/modelopt_m19_layout_20261031_v1';OLD=P/'outputs/modelopt_m19_20261031_v1'
read=lambda f:json.loads(f.read_text())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
def write(f,v):
    with f.open('x')as s:json.dump(v,s,indent=2)
def main():
    selected=read(OLD/'SELECTED_RESEARCH_REFERENCE.json');assert selected['engine_sha256']=='6b4a342266d7c2b794640cdf6cf26f9908c94113d60bc05821aa6adca452954d'and selected['launch']=='graph'
    R.mkdir(exist_ok=False)
    for n in ['source','graphs','fixtures']:(R/n).mkdir()
    for name in ['prepare.py','native.py','bitcopy.cu']:shutil.copy2(P/'tools/m19_layout'/name,R/'source'/name)
    for c in [384,768]:
        for label in ['reference','candidate']:
            attrs=dict(domain='jetson_visdrone',plugin_version='1',plugin_namespace='JetsonVisDrone',tile=64)if label=='candidate'else{}
            node=H.make_node('VisDroneM19FP16Layout'if label=='candidate'else'Identity',['a'],['cls'],name='M19LayoutCopy',**attrs)
            model=H.make_model(H.make_graph([node],'m19_copy',[H.make_tensor_value_info('a',T.FLOAT16,[4,c,40,40])],[H.make_tensor_value_info('cls',T.FLOAT16,[4,c,40,40])]),opset_imports=[H.make_opsetid('',21),H.make_opsetid('jetson_visdrone',1)],ir_version=10)
            onnx.checker.check_model(model);onnx.save(model,R/f'graphs/c{c}_{label}.onnx')
        for mode in ['all_bits','address_random']:
            d=R/f'fixtures/c{c}_{mode}';d.mkdir();count=4*c*1600
            logical=(np.arange(count,dtype=np.uint64)%65536).astype(np.uint16)if mode=='all_bits'else np.random.default_rng(20261031+c).integers(0,65536,count,dtype=np.uint16)
            logical=logical.reshape(4,c,40,40)
            if mode=='all_bits':assert len(np.unique(logical))==65536
            physical=logical.reshape(4,c//32,32,40,40).transpose(0,1,3,4,2).copy();expected=logical.transpose(0,2,3,1).copy()
            physical.tofile(d/'a.bin');expected.tofile(d/'expected.bin')
    before=read(OLD/'READY.json');full=read(OLD/'full_model/build_plan.json');external=before['external'].copy()
    for v in full['runtime_extensions'].values():external[v['path']]=v['sha256']
    external[selected['engine']['path']]=selected['engine_sha256']
    plan=dict(scope='pure_model19_C384_C768_layout_copy_micro_screen_not_full_model',parent_engine_sha256=selected['engine_sha256'],parent_capacity_FPS=selected['capacity_FPS'],remaining_ms_B4=read(OLD/'FULL_RESULT.json')['remaining_capacity_ms_per_B4'],target_native_profile_ms=dict(C768=0.45178372093023256,C384=0.15061782945736435),one_kernel_mechanism=True,weights_scales_unchanged=True,all65536_patterns_and_address_random=True,no_deployment=True,profile_not_additive_to_capacity=True)
    write(R/'PLAN.json',plan)
    write(R/'READY.json',dict(files={str(f.relative_to(R)):sha(f)for f in R.rglob('*')if f.is_file()},external=external,LD_PRELOAD=full['LD_PRELOAD'],builder=before['builder'],checker=before['checker'],property_probe=before['property_probe'],device=before['device']))
    print('One pure-copy mechanism prepared for2 physical shapes; no full candidate built.')
if __name__=='__main__':main()
