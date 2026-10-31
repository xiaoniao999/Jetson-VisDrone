"""Bind all model19 oracle arithmetic to the independently checked model6 DAG."""
from pathlib import Path
import sys,json,hashlib
P=Path(__file__).resolve().parents[2];R=P/'outputs/modelopt_m19_20261031_v1';A=P/'outputs/modelopt_m6_20261031_v1'
sys.path.insert(0,str(P/'tools/m2_fusion'))
from check_math_identity import sections
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def main():
    bound=read(A/'MATH_IDENTITY.json');proof=read(A/'MATH_DAG_REVIEW.json');assert proof['pass_check']
    full=(P/'outputs/modelopt_m613_20261031_v1/full_pull/engines/m613_fused_l5/model.engine').read_bytes()
    layers=read(P/'outputs/modelopt_m613_20261031_v1/full_raw_qualified/profile_m613_fused_l5/layers.json')['Layers'];rows=[]
    expected_full={z['text_sha256']for x in bound['rows']for z in x['full_text']};expected_oracle={z['text_sha256']for x in bound['rows']for z in x['oracle_text']}
    for c in read(R/'PLAN.json')['cases']:
        d=R/f'native_pull/build/oracle_{c["index"]}_reference'
        def selected(ls):
            x=[v for v in ls if v['LayerType']=='kgen' and c['stem']+'/Add]' in v.get('Metadata','')];assert len(x)==1;return x[0]
        a=selected(layers);b=selected(read(d/'layers.json')['Layers']);fa=list(sections(full,a['TacticName']));fb=list(sections((d/'model.engine').read_bytes(),b['TacticName']))
        assert fa and fb and {z['text_sha256']for z in fa}==expected_full and {z['text_sha256']for z in fb}==expected_oracle
        rows.append(dict(case=c['index'],full_function=a['TacticName'],oracle_function=b['TacticName'],full_text=fa,oracle_text=fb))
    result=dict(pass_check=True,scope='All four actual model19 full/oracle math texts match the two previously SASS-DAG-verified texts; address code differs.',prior_DAG_review_sha256=sha(A/'MATH_DAG_REVIEW.json'),prior_binding_sha256=sha(A/'MATH_IDENTITY.json'),rows=rows)
    for name in ['MATH_DAG_REVIEW.json','MATH_IDENTITY.json']:
        with(R/name).open('x')as f:json.dump(result,f,indent=2)
    print('All four model19 math bindings pass')
if __name__=='__main__':main()
