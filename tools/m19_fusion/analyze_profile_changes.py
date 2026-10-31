"""Explain observed whole-engine changes without adding profile timings to capacity."""
from pathlib import Path
import collections,json,re
R=Path(__file__).resolve().parents[2]/'outputs/modelopt_m19_20261031_v1'
read=lambda f:json.loads(f.read_text())
def main():
    result=read(R/'FULL_RESULT.json');profiles=result['profiles'];a=profiles['profile_m613_fused_l5']['all_native_layers'];b=profiles['profile_m19_fused_l5']['all_native_layers'];names=set(read(R/'PLAN.json')['Conv_nodes']);assert len(names)==16
    def cmap(rows):
        out=collections.defaultdict(list)
        for v in rows:
            if v['type']not in ['CaskConvolution','CaskJitConv','CaskGemmConvolution']:continue
            for n in v['metadata']:
                if n.endswith('/conv/Conv')or n.endswith('/Conv'):out[n].append(v)
        return out
    aa,bb=cmap(a),cmap(b);assert set(aa)==set(bb)and all(len(v)==1 for v in list(aa.values())+list(bb.values()))
    conv=[]
    for n in aa:
        x,y=aa[n][0],bb[n][0];conv.append(dict(name=n,in_model19=n in names,before_ms=x['average_ms'],after_ms=y['average_ms'],delta_ms=y['average_ms']-x['average_ms'],tactic_changed=x['tactic_value']!=y['tactic_value']or x['tactic']!=y['tactic']))
    assert len([v for v in conv if v['in_model19']])==16
    # Native names/metadata/ports identify module; avoid treating unrelated kgen moves as residual math.
    def model19(v):return '/model.19/'in ' '.join([v['name'],*v['metadata'],*[q['Name']for q in v['inputs']+v['outputs']]])
    retained={v['name']for v in b if v['type']=='Reformat'}
    removed=[v for v in a if model19(v)and v['type']=='Reformat'and v['name']not in retained]
    before=removed+[v for v in a if model19(v)and v['type']=='kgen'and 'CastCastMulTanhMulAddMulAddCast'in str(v['tactic'])]
    after=[v for v in b if model19(v)and (v['type']=='PluginV3'and 'ResidualPackPlugin'in v['name']or v['type']=='kgen'and '__myl_Resh_'in str(v['tactic']))]
    # The actual new concat copies must be included; counts are evidence, not assumed savings.
    delta=sum(v['average_ms']for v in after)-sum(v['average_ms']for v in before)
    total=profiles['profile_m19_fused_l5']['sum_layer_ms']-profiles['profile_m613_fused_l5']['sum_layer_ms'];c19=sum(v['delta_ms']for v in conv if v['in_model19']);otherconv=sum(v['delta_ms']for v in conv if not v['in_model19'])
    value=dict(scope='Independent instrumented enqueue Profiles; identifies candidates, never substitutes for formal RAW or Graph critical-path timing',Conv_count=len(conv),Conv_changes=sorted(conv,key=lambda v:v['delta_ms'],reverse=True),model19_residual_and_new_copy=dict(before=before,after=after,delta_ms=delta),decomposition_ms=dict(total_profile_delta=total,model19_residual_and_new_copies=delta,model19_original16Conv=c19,other_Conv=otherconv,all_other_layers=total-delta-c19-otherconv),candidate_largest_remaining_reformats=sorted([v for v in b if v['type']=='Reformat'],key=lambda v:v['average_ms'],reverse=True)[:12],candidate_largest_native_entries=sorted(b,key=lambda v:v['average_ms'],reverse=True)[:20])
    with(R/'FULL_PROFILE_CHANGE_REVIEW.json').open('x')as f:json.dump(value,f,indent=2)
    print(json.dumps(value['decomposition_ms'],indent=2));print([(v['name'],v['delta_ms'])for v in value['Conv_changes'][:8]])
if __name__=='__main__':main()
