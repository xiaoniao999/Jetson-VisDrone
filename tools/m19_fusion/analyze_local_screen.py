"""Account isolated exploratory profiles including newly materialized concat copies."""
from pathlib import Path
import json,collections
R=Path(__file__).resolve().parents[2]/'outputs/modelopt_m19_20261031_v1'
read=lambda f:json.loads(f.read_text())
def main():
    data={}
    for label,sub in [('reference','09_profile_reference'),('candidate','10_profile_candidate')]:
        d=R/'native_pull/screen'/sub;ls=read(d/'layers.json')['Layers'];prof=read(d/'profile.json');times={x['name']:x['averageMs']for x in prof[1:]};assert set(times)=={v['Name']for v in ls}
        data[label]=[dict(name=v['Name'],type=v['LayerType'],ms=times[v['Name']],inputs=v.get('Inputs',[]),outputs=v.get('Outputs',[]))for v in ls]
    retained_rf={v['name']for v in data['candidate']if v['type']=='Reformat'}
    removed=[v for v in data['reference']if v['type']=='Reformat'and v['name']not in retained_rf];assert len(removed)==12
    ref=removed+[v for v in data['reference']if v['type']=='kgen' and 'CastCastMulTanhMulAddMulAddCast'in v['name']];assert len(ref)==16
    cand=[v for v in data['candidate']if v['type']=='PluginV3' or (v['type']=='kgen'and '__myl_Resh_'in v['name'])];assert len(cand)==6
    out={}
    for label,paths in [('reference',ref),('candidate',cand)]:
        rows=data[label];conv=[v for v in rows if v['type']in ['CaskConvolution','CaskJitConv','CaskGemmConvolution']];assert len(conv)==16
        out[label]=dict(profile_sum_ms=sum(v['ms']for v in rows),conv_sum_ms=sum(v['ms']for v in conv),residual_and_new_concat_copy_sum_ms=sum(v['ms']for v in paths),residual_and_new_concat_copy_layers=paths,remaining_reformats=sorted([v for v in rows if v['type']=='Reformat'and v not in paths],key=lambda v:v['ms'],reverse=True),counts=dict(collections.Counter(v['type']for v in rows)))
    result=dict(scope='Independent isolated16Conv exploratory profile; not full-model or formal latency',new_two_concat_Resh_entries_charged_to_candidate=True,engines=out)
    (R/'LOCAL_PROFILE_EXPLORATORY.json').write_text(json.dumps(result,indent=2))
    print({k:{n:v for n,v in x.items()if n.endswith('_ms')}for k,x in out.items()})
if __name__=='__main__':main()
