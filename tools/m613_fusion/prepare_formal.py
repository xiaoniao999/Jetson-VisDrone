"""Bind the accepted RAW protocol to one combined candidate after full quality."""
from pathlib import Path
import json,hashlib,shutil,subprocess,sys
P=Path(__file__).resolve().parents[2];R=P/'outputs/modelopt_m613_20261031_v1';D=R/'full_model'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):
    with p.open('x')as f:json.dump(x,f,indent=2)
def labels(s):return s.replace('m2_fused_l5','__NEW__').replace('m16_linear_l5','m2_fused_l5').replace('__NEW__','m613_fused_l5')
def main():
    gate=read(D/'quality_gate.json');assert gate['scope']=='native_m613_fused_full_val_and_context_smoke'
    assert all(v['enqueue']['quality_pass']and v['enqueue']['input_checks_pass']for v in gate['models'].values())
    parent=P/'outputs/modelopt_m2_20261031_v1/full_model'
    for name in ['direct_sampler_probe.json','ncu_plan.json']:shutil.copy2(parent/name,D/name)
    assert not read(D/'ncu_plan.json')['cases']
    callers=D/'measurement_callers';callers.mkdir(exist_ok=False)
    for f in (parent/'measurement_callers').glob('*.py'):
        if f.name!='modelopt_m2_full_study.py':shutil.copy2(f,callers/f.name)
    s=labels((P/'tools/modelopt_m2_full_study.py').read_text()).replace('native_m2_fused','native_m613_fused').replace('modelopt_m2_full_study','modelopt_m613_full_study')
    s=s.replace("CONTROL_ENGINE='55ae214051793545c8a00877f93b3064b0ca1b289db7dfa37a8ccc5edcb2dd1e'","CONTROL_ENGINE='53022e908906a091a0c869ba78bedabfb2538402342f843cb6c971ec01ab49e7'")
    s=s.replace("CONTROL_GRAPH='8a035384919e854d497ad96d916b8040d4222bf0c3a4cf32637806d6a2ea1328'","CONTROL_GRAPH='b42ca6c01206068c564e1f2ac69d0591931741e0366b4bd6e2bdc1c567876f10'")
    s=s.replace("CANDIDATE_GRAPH='b42ca6c01206068c564e1f2ac69d0591931741e0366b4bd6e2bdc1c567876f10'",'CANDIDATE_GRAPH='+repr(sha(D/'graph/model.onnx')))
    s=s.replace('len(assets)==8','len(assets)==10').replace('eight-library','ten-library').replace('eight qualified','ten qualified').replace('C48','C192').replace('Four model2','Eight model6/model13').replace('original19Conv','two complete16Conv modules')
    needle='        from modelopt_tactic_collect import collect'
    assert needle in s
    s=s.replace(needle,"        if not args.preflight_only:\n            local=fp.read(args.study.resolve().parents[1]/'modelopt_m13_20261031_v1/local_v1/local_measurement/review/summary.json')\n            fp.require(local['eligible_for_full_engine_build'] and local['comparison']['passes_screen'],'model13 monitored local gate must pass first')\n"+needle)
    (P/'tools/modelopt_m613_full_study.py').write_text(s);(callers/'modelopt_m613_full_study.py').write_text(s)
    assert (callers/'modelopt_tactic_study.py').read_bytes()==(P/'tools/modelopt_tactic_study.py').read_bytes()
    sys.path.insert(0,str(callers));from modelopt_m4_recovery_support import check_process_dependencies
    deps=check_process_dependencies(callers)
    write(D/'measurement_dependency_closure.json',dict(status='qualified_parent_callers_reused_only_scope_adapter_new',files_sha256={f.name:sha(f)for f in callers.glob('*.py')},file_dependencies=deps,strict_RAW_auditor_unchanged=True,observer_readiness_guard_retained=True))
    # Reuse meaningful negative protocol/clock tests, with the new identities.
    t=labels((P/'tests/modelopt_m2_full_test.py').read_text()).replace('modelopt_m2_full_study','modelopt_m613_full_study')
    t=t.replace("R=P/'outputs/modelopt_m2_20261031_v1'","R=P/'outputs/modelopt_m613_20261031_v1'")
    t=t.replace('modelopt_m16_20261030_v1','modelopt_m2_20261031_v1')
    t=t.replace("rename={'m4_linear_l5':'m2_fused_l5','m2_fused_l5':'m613_fused_l5'}","rename={'m16_linear_l5':'m2_fused_l5','m2_fused_l5':'m613_fused_l5'}")
    t=t.replace("assets['/qualified/libm2.so']='cd'*32","assets['/qualified/libm6.so']='cd'*32;assets['/qualified/libm13.so']='ef'*32")
    # The source regression compares the prior full build options after path/label normalization.
    line="        self.assertEqual(old,[x.replace('/modelopt_m2_20261031_v1/full_model/','/modelopt_m2_20261031_v1/full_model/').replace('/engines/m613_fused_l5/','/engines/m2_fused_l5/')for x in new])"
    assert line in t
    t=t.replace(line,"        self.assertEqual(old,[x.replace('/modelopt_m613_20261031_v1/full_model/','/modelopt_m2_20261031_v1/full_model/').replace('/engines/m613_fused_l5/','/engines/m2_fused_l5/')for x in new])")
    test=P/'tests/modelopt_m613_full_test.py';test.write_text(t)
    (R/'logs').mkdir(exist_ok=True)
    with(R/'logs/full_protocol_tests.log').open('x')as f:q=subprocess.run([str(P/'.venv/bin/python'),str(test)],stdout=f,stderr=subprocess.STDOUT)
    assert q.returncode==0,'Inspect full_protocol_tests.log'
    write(D/'TOOL_TESTS.json',dict(status='pass',tests=18,source_sha256=sha(test),log_sha256=sha(R/'logs/full_protocol_tests.log')))
    print('Full RAW scope/caller gates and18 protocol tests prepared; launcher binding follows.')
if __name__=='__main__':main()
