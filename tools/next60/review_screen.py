"""Strict RAW reconciliation for eight exploratory Graph rounds; no formal FPS claim."""
from pathlib import Path
import json,csv,sys,argparse
P=Path(__file__).resolve().parents[2];R=P/'outputs/modelopt_next60_20261031_v1';sys.path.insert(0,str(P/'tools'))
from modelopt_optimization import reconcile
from modelopt_m19_full_study import validate_capture
read=lambda p:json.loads(p.read_text())
def main(isolated=False):
 N=R/('full_pull/launch_screen_isolated'if isolated else 'full_pull/launch_screen')
 assert read(N/'COMPLETE.json')['status']=='bounded_graph_pair_screen_complete';plan=read(N/'PLAN.json');keys=[['m19_fused_l5','graph'],['m8_m2unary_l5','graph']];assert plan['order']==(keys+list(reversed(keys)))*2
 identity=read(R/'full_model/runner_identity.json');engines=read(R/'full_model/engine_manifest.json');rows=[];groups={}
 for i,(label,launch)in enumerate(plan['order'],1):
  d=N/f'{i:02d}_{label}_{launch}';cmd=read(d/'command.json');assert cmd[:2]==[identity['path'],engines[label]['path']]and read(d/'execution.json')['returncode']==0
  with(d/'session/batches.csv').open()as f:b=list(csv.DictReader(f))
  with(d/'session/clocks.csv').open()as f:c=list(csv.DictReader(f))
  x=reconcile(read(d/'session/summary.json'),b,c);assert x['launch']=='graph'and x['contexts']==1 and not x['strict_interval_failures']and not x['completion_query_errors']and not x['event_repeat_mismatches'];validate_capture(dict(contexts=1,launch='graph'),(d/'run.log').read_text());x.update(id=d.name,label=label);rows.append(x);groups.setdefault(label,[]).append(x)
 pooled={k:dict(FPS=sum(x['images']for x in v)*1000/sum(x['duration_ms']for x in v),images=sum(x['images']for x in v),duration_ms=sum(x['duration_ms']for x in v),rounds=[x['completed_images_per_second']for x in v])for k,v in groups.items()};ratios=[]
 for i in range(0,8,2):
  p={x['label']:x['completed_images_per_second']for x in rows[i:i+2]};ratios.append(p['m8_m2unary_l5']/p['m19_fused_l5'])
 result=dict(status='exploratory_Graph_RAW_readback_pass',groups=pooled,gain_percent=(pooled['m8_m2unary_l5']['FPS']/pooled['m19_fused_l5']['FPS']-1)*100,paired_ratios=ratios,all_pairs_faster=all(v>1 for v in ratios),rounds=rows,formal_resources_qualified=False,formal_FPS_accepted=False)
 if isolated:
  import hashlib
  original=read(R/'LAUNCH_SCREEN_REVIEW.json')
  assert plan['repeat_count']==1 and read(R/'SCREEN_INTERFERENCE_REVIEW.json')['original_results_retained']
  assert plan['first_plan_sha256']==hashlib.sha256((R/'full_pull/launch_screen/PLAN.json').read_bytes()).hexdigest()
  result.update(first_screen_retained=True,first_screen_all_pairs_faster=original['all_pairs_faster'],first_screen_candidate_FPS=original['groups']['m8_m2unary_l5']['FPS'],repeat_reason=plan['reason'],repeat_count=1)
 with(R/('ISOLATED_SCREEN_REVIEW.json'if isolated else 'LAUNCH_SCREEN_REVIEW.json')).open('x')as f:json.dump(result,f,indent=2)
 print(json.dumps({k:v for k,v in result.items()if k!='rounds'},indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--isolated',action='store_true');main(p.parse_args().isolated)
