"""Independent CPU readback of model19 numerical and implementation evidence."""
from pathlib import Path
import json,hashlib,re,sys
import numpy as np
import onnx
P=Path(__file__).resolve().parents[2];R=P/'outputs/modelopt_m19_20261031_v1';N=R/'native_pull'
def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    ready=read(R/'READY.json');plan=read(R/'PLAN.json')
    for n,h in ready['files'].items():assert sha(R/n)==sha(N/n)==h,n
    complete=read(N/'build/COMPLETE.json');assert sha(N/'build/libm19_residual_pack.so')==complete['library_sha256']
    for n,h in complete['engines'].items():assert sha(N/'build'/n)==h
    parent=onnx.load(P/'outputs/modelopt_m613_20261031_v1/full_model/graph/model.onnx');candidate=onnx.load(R/'graphs/full_candidate_unqualified.onnx')
    assert [v.SerializeToString()for v in parent.graph.initializer]==[v.SerializeToString()for v in candidate.graph.initializer]
    old={n.name:n.SerializeToString()for n in parent.graph.node}
    assert all(n.SerializeToString()==old[n.name]for n in candidate.graph.node if n.name in old)
    data=read(N/'exhaustive/COMPLETE.json');assert data['all_finite_half_by_all_int8'] and data['unique_pairs_per_case']==63488*256
    assert len(data['cases'])==56
    verified=0
    finite=np.arange(65536,dtype=np.uint16);finite=finite[(finite&0x7c00)!=0x7c00];count=4*192*40*40;total=len(finite)*256
    for c in plan['cases']:
        rows=[v for v in data['cases']if v['case']==c['index']];assert [v['chunk']for v in rows]==list(range(14))
        for row in rows:
            d=N/f'exhaustive/case{c["index"]}_chunk{row["chunk"]+1}'
            assert read(d/'COMPARISON.json')==row and row['different']==0
            for n,h in row['files'].items():assert sha(d/n)==h
            k=(np.arange(count,dtype=np.int64)+row['chunk']*count)%total
            assert np.array_equal(np.fromfile(d/'a.bin',np.uint16),finite[k//256])
            assert np.array_equal(np.fromfile(d/'b.bin',np.uint8),(k%256).astype(np.uint8))
            a=np.fromfile(d/'reference.cls.bin',np.int8);b=np.fromfile(d/'candidate.cls.bin',np.int8)
            assert a.size==b.size==count*(1+c['concat']) and np.array_equal(a,b);verified+=a.size
    neighborhood=read(N/'neighborhood/COMPLETE.json')
    for label,h in neighborhood['engines'].items():assert sha(N/f'neighborhood/{label}/model.engine')==h
    for mode in ['generated','real']:
        a=np.fromfile(N/f'neighborhood/{mode}/reference.cls.bin',np.uint16);b=np.fromfile(N/f'neighborhood/{mode}/candidate.cls.bin',np.uint16)
        assert a.size==b.size==4915200 and np.array_equal(a,b)
    ls={l:read(N/f'neighborhood/real/{l}.layers.json')['Layers']for l in ['reference','candidate']}
    ls['full']=read(P/'outputs/modelopt_m613_20261031_v1/full_raw_qualified/profile_m613_fused_l5/layers.json')['Layers']
    conv=[]
    for name in plan['Conv_nodes']:
        found={k:[v for v in arr if v['LayerType'] in ['CaskConvolution','CaskJitConv','CaskGemmConvolution'] and name in re.findall(r'\[ONNX Layer: ([^\]]+)\]',v.get('Metadata',''))]for k,arr in ls.items()}
        assert all(len(v)==1 for v in found.values())
        tactics={k:v[0]['TacticValue']for k,v in found.items()};assert len(set(tactics.values()))==1
        # Names can change under zero-copy concat; compare arithmetic and physical formats.
        def signature(x):
            return {k:v for k,v in x.items()if k not in ['Name','Metadata','StreamId','Inputs','Outputs']},[[{k:v for k,v in z.items()if k!='Name'}for z in x[io]]for io in ['Inputs','Outputs']]
        a,b=signature(found['reference'][0]),signature(found['candidate'][0]);assert a==b,name
        conv.append(dict(name=name,tactics=tactics,reference_candidate_signature_equal=True))
    assert read(R/'MATH_DAG_REVIEW.json')['pass_check']
    core=read(P/'outputs/modelopt_m2_20261031_v1/local_v1/original_runner_identity.json')['source_sha256']
    for n,h in core.items():assert sha(P/n)==h,n
    assert sha(P/'outputs/modelopt_m613_20261031_v1/full_pull/engines/m613_fused_l5/model.engine')=='7c6edf3786dacad27402592ec9133e30692545d2323aa9c3ff318c46e0a3fc8f'
    result=dict(status='model19_native_numerical_and_16Conv_qualified',exhaustive_compared_int8_values=verified,unique_half_int8_pairs_per_scale=total,scales=4,neighborhood_compared_half_values=9830400,conv=conv,unchanged_application_core_files=len(core),current_engine_unchanged=True,full_model_accuracy_accepted=False,model19_started=True)
    with (R/'NATIVE_REVIEW.json').open('x')as f:json.dump(result,f,indent=2)
    print(json.dumps({k:v for k,v in result.items()if k!='conv'}))
if __name__=='__main__':main()
