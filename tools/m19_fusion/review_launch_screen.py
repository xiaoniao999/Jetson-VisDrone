"""Independently reconcile the bounded 2x2 exploratory screen, never formal acceptance."""
from pathlib import Path
import json,csv,sys,hashlib
P=Path(__file__).resolve().parents[2];R=P/'outputs/modelopt_m19_20261031_v1';N=R/'full_pull/launch_screen'
sys.path.insert(0,str(P/'tools'))
from modelopt_optimization import reconcile
from modelopt_m19_full_study import validate_capture
read=lambda f:json.loads(f.read_text())
def main():
    assert read(N/'COMPLETE.json')['no_formal_FPS_acceptance']
    plan=read(N/'PLAN.json');cases=[('m613_fused_l5','enqueue'),('m613_fused_l5','graph'),('m19_fused_l5','enqueue'),('m19_fused_l5','graph')];assert plan['order']==[list(x)for x in cases+list(reversed(cases))]
    rows=[];groups={}
    engines=read(R/'full_model/engine_manifest.json');identity=read(R/'full_model/runner_identity.json')
    for i,(label,launch)in enumerate(plan['order'],1):
        d=N/f'{i:02d}_{label}_{launch}';cmd=read(d/'command.json');assert cmd[0]==identity['path'] and cmd[1]==engines[label]['path']
        assert read(d/'execution.json')['returncode']==0
        with(d/'session/batches.csv').open()as f:b=list(csv.DictReader(f))
        with(d/'session/clocks.csv').open()as f:c=list(csv.DictReader(f))
        x=reconcile(read(d/'session/summary.json'),b,c);assert x['launch']==launch and x['contexts']==1 and not x['strict_interval_failures'] and not x['completion_query_errors'] and not x['event_repeat_mismatches']
        validate_capture(dict(contexts=1,launch=launch),(d/'run.log').read_text())
        x.update(id=d.name,label=label);rows.append(x);groups.setdefault(label+'_'+launch,[]).append(x)
    pooled={k:dict(images=sum(x['images']for x in v),duration_ms=sum(x['duration_ms']for x in v),FPS=sum(x['images']for x in v)*1000/sum(x['duration_ms']for x in v),rounds=[x['id']for x in v])for k,v in groups.items()}
    pairs=[('model_only','m613_fused_l5_enqueue','m19_fused_l5_enqueue'),('graph_only_control','m613_fused_l5_enqueue','m613_fused_l5_graph'),('graph_only_candidate','m19_fused_l5_enqueue','m19_fused_l5_graph'),('combined_two_factors','m613_fused_l5_enqueue','m19_fused_l5_graph')]
    changes=[]
    for name,a,b in pairs:
        ratios=[y['completed_images_per_second']/x['completed_images_per_second']for x,y in zip(groups[a],groups[b])]
        changes.append(dict(name=name,control=a,candidate=b,pooled_gain_percent=(pooled[b]['FPS']/pooled[a]['FPS']-1)*100,paired_ratios=ratios,all_pairs_faster=all(x>1 for x in ratios)))
    value=dict(status='exploratory_2x2_RAW_readback_pass',formal_resources_qualified=False,formal_FPS_accepted=False,groups=pooled,comparisons=changes,rounds=rows)
    with(R/'LAUNCH_SCREEN_REVIEW.json').open('x')as f:json.dump(value,f,indent=2)
    print(json.dumps(dict(groups=pooled,comparisons=changes),indent=2))
if __name__=='__main__':main()
