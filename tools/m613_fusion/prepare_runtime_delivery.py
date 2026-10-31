"""Verify pulled runtime libraries and bind golden I/O; does not deploy or run GPU."""
from pathlib import Path
import hashlib,json
P=Path(__file__).resolve().parents[2];R=P/'outputs/modelopt_m613_20261031_v1'
read=lambda f:json.loads(Path(f).read_text())
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
root=Path('/home/zhang/Jetson-VisDrone')
extensions=read(R/'full_model/runtime_extensions.json')
libs={}
for name,x in extensions['extensions'].items():
    relative=Path(x['path']).relative_to(root)
    local=R/'runtime_delivery/board_project'/relative
    assert sha(local)==x['sha256'],name
    libs[name]=dict(board_path=x['path'],host_path=str(local),sha256=x['sha256'])
golden={}
for label in ['m2_fused_l5','m613_fused_l5']:
    smoke=R/'full_pull/quality'/label/'smoke_context1/session'
    outputs=[smoke/f'{i:04d}/raw.bin'for i in range(4)]
    golden[label]=dict(input_path=str(R/'full_model/input4.bin'),input_sha256=sha(R/'full_model/input4.bin'),
        per_image_outputs=[dict(path=str(f),sha256=sha(f))for f in outputs],
        concatenated_B4_output_sha256=hashlib.sha256(b''.join(f.read_bytes()for f in outputs)).hexdigest())
value=dict(status='host_delivery_assets_verified_not_deployed',libraries=libs,
    board_LD_PRELOAD=extensions['LD_PRELOAD'],library_load_order=list(libs),golden=golden,
    input=dict(name='images',dtype='float32',layout='NCHW',shape=[4,3,640,640]),
    output=dict(name='output0',dtype='float32',shape=[4,15,8400],channels='xywh + 11 class scores;official evaluation uses original10-class mapping'),
    preprocessing='Original BGR8 centered letterbox,114 padding,ties-to-even resize,RGB CHW,/255',
    decoder='Existing evaluate_visdrone.py coordinate restoration and class-aware NMS;application threshold differs from AP evaluation',
    hardware='Native Jetson Orin SM87;libraries are AArch64,not host x86 binaries',
    board_properties=read(R/'full_raw_qualified/properties_before.json'),deployment_replaced=False)
with(R/'RUNTIME_DELIVERY.json').open('x')as f:json.dump(value,f,ensure_ascii=False,indent=2);f.write('\n')
print(json.dumps(dict(status='pass',libraries=len(libs),golden_engines=len(golden))))
