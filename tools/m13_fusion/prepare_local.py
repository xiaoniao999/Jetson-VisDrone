"""Stage monitored model13 confirmation after independent numeric/readback gates."""
from pathlib import Path
import ast,json,hashlib,shutil,sys
P=Path(__file__).resolve().parents[2];R=P/'outputs/modelopt_m13_20261031_v1';D=R/'local_v1';B=Path('/home/zhang/Jetson-VisDrone/outputs')/R.name
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):
    with p.open('x')as f:json.dump(x,f,indent=2)
def main():
    review=read(R/'NATIVE_REVIEW.json');screen=read(R/'SCREEN_REVIEW.json')
    assert review['status']=='model13_native_numerical_and_16Conv_qualified' and screen['all_pairs_faster'] and screen['reduction_percent']>=5
    D.mkdir(exist_ok=False)
    for n in ['callers','real_neighborhood','qualified_outputs','logs']:(D/n).mkdir()
    old=P/'outputs/modelopt_m2_20261031_v1/local_v1';identity=read(old/'measurement_identity.json')
    lib=R/'native_pull/build/libm13_residual_pack.so'
    # Use all eight selected runtime libraries, plus the new isolated model13 library.
    ready=read(R/'READY.json');identity['libraries']={f'accepted_{i}':dict(path=n,sha256=ready['external'][n])for i,n in enumerate(ready['LD_PRELOAD'].split(':'))}
    identity['libraries']['m13_residual_pack']=dict(path=str(B/'build'/lib.name),sha256=sha(lib))
    identity['LD_PRELOAD']=':'.join(v['path']for v in identity['libraries'].values())
    identity.update(original_semantic_Conv_count=16,candidate_native_Conv_count=16,original_scope_not_shrunk=True,
        engines={label:dict(path=str(B/f'neighborhood/{source}/model.engine'),sha256=sha(R/f'native_pull/neighborhood/{source}/model.engine'))for label,source in [('reference','reference'),('packed','candidate')]},
        inputs_sha256={'a':sha(R/'native_pull/fixtures/real/a.bin')},checker_path=ready['checker'],checker_sha256=ready['external'][ready['checker']])
    write(D/'measurement_identity.json',identity)
    for n in ['original_runner_identity.json','board_property_probe.json','sampler_probe.json']:shutil.copy2(old/n,D/n)
    for src,dst in [('NATIVE_REVIEW.json','native_review.json'),('MATH_IDENTITY.json','MATH_IDENTITY.json'),('MATH_DAG_REVIEW.json','MATH_DAG_REVIEW.json'),('PLAN.json','PLAN.json'),('SCREEN_REVIEW.json','SCREEN_REVIEW.json'),('native_pull/exhaustive/COMPLETE.json','NUMERICAL_COMPLETE.json')]:shutil.copy2(R/src,D/dst)
    shutil.copy2(R/'native_pull/fixtures/real/a.bin',D/'real_neighborhood/a.bin')
    for mode in ['generated','real']:
        for label,source in [('reference','reference'),('packed','candidate')]:shutil.copy2(R/f'native_pull/neighborhood/{mode}/{source}.cls.bin',D/f'qualified_outputs/{mode}_{label}.cls.bin')
    pending=['modelopt_m13_local'];seen=set()
    while pending:
        name=pending.pop()
        if name in seen:continue
        f=P/'tools'/f'{name}.py';assert f.exists();seen.add(name)
        for n in ast.walk(ast.parse(f.read_text())):
            modules=([n.module]if isinstance(n,ast.ImportFrom)and n.module else [v.name for v in n.names]if isinstance(n,ast.Import)else [])
            for module in modules:
                dep=module.split('.')[0]
                if(P/'tools'/f'{dep}.py').exists():pending.append(dep)
            if isinstance(n,ast.Call)and isinstance(n.func,ast.Attribute)and n.func.attr=='with_name'and n.args and isinstance(n.args[0],ast.Constant)and isinstance(n.args[0].value,str)and n.args[0].value.endswith('.py'):
                dep=Path(n.args[0].value).stem
                if(P/'tools'/f'{dep}.py').exists():pending.append(dep)
    for name in seen:shutil.copy2(P/'tools'/f'{name}.py',D/'callers'/f'{name}.py')
    write(D/'CALLER_CLOSURE.json',dict(modules=sorted(seen)))
    sys.path.insert(0,str(D/'callers'));import modelopt_m13_local as m
    study=B/'local_v1';out=study/'local_measurement'
    plan=dict(scope=m.SCOPE,study_on_board=str(study),identity=identity,order=m.ORDER,minimum_local_reduction_percent=5.,environment={k:identity['LD_PRELOAD']if k=='LD_PRELOAD'else'4'for k in ['LD_PRELOAD',*m.THREADS]},rounds=[dict(id=f'{i:02d}_{n}',label=n,command=m.command(study,identity,n,out/f'{i:02d}_{n}'))for i,n in enumerate(m.ORDER,1)],profiles=[dict(id='profile_'+n,label=n,command=m.command(study,identity,n,out/('profile_'+n),True))for n in m.LABELS])
    m.validate_plan(plan);write(D/'local_plan.json',plan)
    launcher=(P/'tools/m2_fusion/local_launcher.sh').read_text().replace('modelopt_m2_local','modelopt_m13_local').replace('modelopt_m2_20261031_v1','modelopt_m13_20261031_v1').replace("len(identity['libraries'])==8","len(identity['libraries'])==9").replace('Original complete19Conv','Original complete model13 16Conv')
    (D/'run_local.sh').write_text(launcher);(D/'run_local.sh').chmod(0o755)
    external=ready['external'].copy();external['/usr/bin/timeout']='2db30bc57746c940a0643581cd5e2671e505442bea16164143f0ea8ff4e36453'
    files=[f for f in D.rglob('*')if f.is_file()and '__pycache__'not in f.parts]
    write(D/'LOCAL_READY.json',dict(scope=m.SCOPE,hardware_reports=0,callers=sorted(f.name for f in(D/'callers').glob('*.py')),board_files={str(f.relative_to(D)):sha(f)for f in files},host_files={str(f.relative_to(P)):sha(f)for f in files},external_assets_sha256=external))
    print('Monitored model13 entry prepared',len(files),'files')
if __name__=='__main__':main()
