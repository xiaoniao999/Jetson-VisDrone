"""Stage an explicit 2x2 model/launch experiment; reuse the strict RAW reconciler."""
from pathlib import Path
import json,hashlib,shutil
P=Path(__file__).resolve().parents[2];R=P/'outputs/modelopt_m19_20261031_v1';D=R/'full_model';OLD=P/'outputs/modelopt_m613_20261031_v1/full_model'
def replace(s,a,b):
    assert a in s,a
    return s.replace(a,b)
def main():
    assert json.loads((D/'quality_gate.json').read_text())['models']['m19_fused_l5']['graph']['quality_pass']
    c=D/'measurement_callers';c.mkdir(exist_ok=False)
    for f in (OLD/'measurement_callers').glob('*.py'):
        if f.name!='modelopt_m613_full_study.py':shutil.copy2(f,c/f.name)
    s=(c/'modelopt_tactic_collect.py').read_text()
    s=replace(s,"configurations=[dict(label=n,contexts=c,batch=4,launch='enqueue',quality_pass=gate['models'][n]['enqueue']['quality_pass']) for c in [1,2] for n in labels]","configurations=[dict(label=n,contexts=1,batch=4,launch=m,quality_pass=gate['models'][n][m]['quality_pass']) for n in labels for m in ['enqueue','graph']]")
    s=replace(s,"name=f\"{i:02d}_{spec['label']}_c{spec['contexts']}\"","name=f\"{i:02d}_{spec['label']}_{spec['launch']}_c{spec['contexts']}\"")
    s=replace(s,"'--launch','enqueue','--input'","'--launch',spec['launch'],'--input'")
    (c/'modelopt_tactic_collect.py').write_text(s)
    s=(c/'modelopt_tactic_study.py').read_text()
    s=replace(s,"x=reconcile(q,rows,clocks);require(x['launch']=='enqueue'","x=reconcile(q,rows,clocks);require(x['launch']==spec['launch']")
    s=replace(s,"grouped[(spec['label'],spec['contexts'])]","grouped[(spec['label'],spec['launch'],spec['contexts'])]")
    s=replace(s,"for (label,contexts),values in grouped.items():","for (label,launch,contexts),values in grouped.items():")
    s=replace(s,"groups[f'{label}_c{contexts}']=dict(label=label,contexts=contexts,batch=4,launch='enqueue'","groups[f'{label}_{launch}_c{contexts}']=dict(label=label,contexts=contexts,batch=4,launch=launch")
    (c/'modelopt_tactic_study.py').write_text(s)
    shutil.copy2(P/'tools/modelopt_m19_full_study.py',c/'modelopt_m19_full_study.py')
    for n in ['direct_sampler_probe.json','ncu_plan.json']:shutil.copy2(OLD/n,D/n)
    assert (c/'modelopt_optimization.py').read_bytes()==(P/'tools/modelopt_optimization.py').read_bytes()
    import sys
    sys.path.insert(0,str(c));from modelopt_m4_recovery_support import check_process_dependencies
    deps=check_process_dependencies(c)
    value=dict(status='2x2_launch_aware_collection_and_grouping',strict_RAW_reconciler_unchanged=True,observer_readiness_guard_retained=True,file_dependencies=deps,files_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest()for f in c.glob('*.py')})
    (D/'measurement_dependency_closure.json').write_text(json.dumps(value,indent=2))
if __name__=='__main__':main()
