"""Stage the existing eight-round C1 protocol after complete native qualification."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import shutil
import sys

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,v):
    with Path(p).open('x')as f:json.dump(v,f,ensure_ascii=False,indent=2);f.write('\n')

def prepare(p,r):
    review=read(r/'NATIVE_REVIEW.json');assert review['status']=='original19Conv_C48_native_qualified'
    assert review['reference_matches_current_full']and review['candidate_preserves19Conv']and review['other_fused_arithmetic_preserved']
    old=p/'outputs/modelopt_m16_20261030_v1/local_v1';d=r/'local_v1';d.mkdir(exist_ok=False)
    for name in ['callers','real_neighborhood','qualified_outputs','logs']:(d/name).mkdir()
    identity=read(old/'measurement_identity.json');board=Path('/home/zhang/Jetson-VisDrone/outputs')/r.name
    identity['libraries']['m2_residual_pack']=dict(path=str(board/'build/libm2_residual_pack.so'),sha256=sha(r/'native_pull/build/libm2_residual_pack.so'))
    identity['LD_PRELOAD']=':'.join(x['path']for x in identity['libraries'].values())
    ready=read(r/'NATIVE_READY.json');identity.update(original_semantic_Conv_count=19,candidate_native_Conv_count=19,
        checker_path=ready['checker'],checker_sha256=ready['external'][ready['checker']],
        trtexec_sha256='94a5b196c4706ad2277841573c66381431115a11bb7dbaae3242ef523ec1ecf5',
        engines={label:dict(path=str(board/'neighborhood'/source/'model.engine'),sha256=sha(r/'native_pull/neighborhood'/source/'model.engine'))for label,source in [('reference','reference'),('packed','candidate')]},
        inputs_sha256={'images':sha(r/'native_pull/neighborhood/real/images.bin')})
    write(d/'measurement_identity.json',identity);write(d/'native_review.json',review)
    for name in ['original_runner_identity.json','board_property_probe.json','sampler_probe.json']:shutil.copy2(old/name,d/name)
    for name in ['MATH_IDENTITY.json','PLAN.json','BUDGET.json']:shutil.copy2(r/name,d/name)
    shutil.copy2(r/'native_pull/exhaustive/COMPLETE.json',d/'NUMERICAL_COMPLETE.json')
    for label in ['reference','candidate']:shutil.copy2(r/f'graphs/neighborhood_{label}.onnx',d/f'graph_{label}.onnx')
    shutil.copy2(r/'native_pull/neighborhood/real/images.bin',d/'real_neighborhood/images.bin')
    for mode in ['generated','real']:
        for label,source in [('reference','reference'),('packed','candidate')]:shutil.copy2(r/f'native_pull/neighborhood/{mode}/{source}.cls.bin',d/f'qualified_outputs/{mode}_{label}.cls.bin')
    pending=['modelopt_m2_local'];seen=set();edges=[]
    while pending:
        name=pending.pop()
        if name in seen:continue
        source=p/'tools'/f'{name}.py';assert source.exists();seen.add(name)
        for node in ast.walk(ast.parse(source.read_text())):
            modules=([node.module]if isinstance(node,ast.ImportFrom)and node.module else [v.name for v in node.names]if isinstance(node,ast.Import)else [])
            for module in modules:
                dep=module.split('.')[0]
                if(p/'tools'/f'{dep}.py').exists():pending.append(dep)
            if isinstance(node,ast.Call)and isinstance(node.func,ast.Attribute)and node.func.attr=='with_name'and node.args and isinstance(node.args[0],ast.Constant)and isinstance(node.args[0].value,str)and node.args[0].value.endswith('.py'):
                dep=Path(node.args[0].value).stem;assert(p/'tools'/f'{dep}.py').exists();pending.append(dep);edges.append([name,dep])
    for name in sorted(seen):shutil.copy2(p/'tools'/f'{name}.py',d/'callers'/f'{name}.py')
    assert sha(d/'callers/modelopt_input_pack_local.py')==read(d/'sampler_probe.json')['module_sha256']
    write(d/'CALLER_CLOSURE.json',dict(modules=sorted(seen),file_edges=edges,AST_imports_checked=True))
    shutil.copy2(p/'tools/m2_fusion/local_launcher.sh',d/'run_local.sh');(d/'run_local.sh').chmod(0o755)
    sys.path.insert(0,str(d/'callers'));import modelopt_m2_local as m
    study=board/'local_v1';out=study/'local_measurement'
    plan=dict(scope=m.SCOPE,study_on_board=str(study),identity=identity,order=m.ORDER,
        environment={k:identity['LD_PRELOAD']if k=='LD_PRELOAD'else'4'for k in ['LD_PRELOAD',*m.THREADS]},minimum_local_reduction_percent=5.,
        rounds=[dict(id=f'{i:02d}_{n}',label=n,command=m.command(study,identity,n,out/f'{i:02d}_{n}'))for i,n in enumerate(m.ORDER,1)],
        profiles=[dict(id='profile_'+n,label=n,command=m.command(study,identity,n,out/('profile_'+n),True))for n in m.LABELS])
    m.validate_plan(plan);write(d/'local_plan.json',plan)
    write(d/'SOURCE_REUSE.json',dict(protocol_parent='tools/modelopt_conv2_local.py',
        parent_sha256=sha(p/'tools/modelopt_conv2_local.py'),new_adapter_sha256=sha(p/'tools/modelopt_m2_local.py'),
        measurement_equations_and_resource_windows_unchanged=True,original_gate_percent=5,original_pair_order=m.ORDER,
        new_scope='images through model3, original19Conv, four C48 postop paths',no_full_model_claim=True))

def finalize(p,r):
    d=r/'local_v1';log=r/'logs/host_tests_final.log';text=log.read_text()
    assert 'Ran 15 tests' in text and text.rstrip().endswith('OK')
    write(d/'TOOL_TESTS.json',dict(status='pass',tests=15,source_sha256={str(f.relative_to(p)):sha(f)for f in (p/'tests').glob('modelopt_m2*_test.py')},log_sha256=sha(log),TTY_tests_are_owned_stubs=True))
    files=[f for f in d.rglob('*')if f.is_file()and'__pycache__'not in f.parts and'logs'not in f.relative_to(d).parts]
    external=read(r/'NATIVE_READY.json')['external'].copy()
    external['/usr/bin/timeout']='2db30bc57746c940a0643581cd5e2671e505442bea16164143f0ea8ff4e36453'
    probe=read(d/'board_property_probe.json');external[probe['path']]=probe['sha256']
    write(d/'LOCAL_READY.json',dict(scope=read(d/'local_plan.json')['scope'],hardware_reports=0,
        callers=sorted(f.name for f in(d/'callers').glob('*.py')),board_files={str(f.relative_to(d)):sha(f)for f in files},
        host_files={str(f.relative_to(p)):sha(f)for f in files},external_assets_sha256=external))

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('command',choices=['prepare','finalize']);a.add_argument('--project',type=Path,required=True);a.add_argument('--study',type=Path,required=True)
    v=a.parse_args();(prepare if v.command=='prepare'else finalize)(v.project.resolve(),v.study.resolve())
