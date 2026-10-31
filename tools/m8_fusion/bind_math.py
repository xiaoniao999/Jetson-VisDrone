"""Extract complete observed CUDA ELFs; bind all four full/oracle arithmetic DAGs."""
from pathlib import Path
import hashlib,json,re,struct,sys
P=Path(__file__).resolve().parents[2]
R=P/'outputs/modelopt_m8_20261031_v1'
OLD=P/'outputs/modelopt_m19_20261031_v1'
sys.path.insert(0,str(P/'tools/m2_fusion'))
sys.path.insert(0,str(P/'tools/m8_fusion'))
from check_math_identity import sections
from math_binding import math_dag
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def extract(blob,off):
    h=struct.unpack_from('<16sHHIQQQIHHHHHH',blob,off)
    extent=max(h[8],h[5]+h[9]*h[10],h[6]+h[11]*h[12])
    for i in range(h[10]):
        v=struct.unpack_from('<IIQQQQQQ',blob,off+h[5]+i*h[9]);extent=max(extent,v[2]+v[5])
    for i in range(h[12]):
        v=struct.unpack_from('<IIQQQQIIQQ',blob,off+h[6]+i*h[11])
        if v[1]!=8:extent=max(extent,v[4]+v[5])
    result=blob[off:off+extent];assert len(result)==extent
    return result
def prepare():
    d=R/'math_v2';d.mkdir(exist_ok=False);rows=[]
    full=OLD/'full_pull/engines/m19_fused_l5/model.engine'
    assert sha(full)=='6b4a342266d7c2b794640cdf6cf26f9908c94113d60bc05821aa6adca452954d'
    for c in read(R/'PLAN.json')['cases']:
        item=dict(case=c['index'],artifacts={})
        for label,engine,layers in [
            ('full',full,OLD/'formal_pull/profile_m19_fused_l5/layers.json'),
            ('oracle',R/f'native_pull/oracle_v2/build/oracle_{c["index"]}_reference/model.engine',R/f'native_pull/oracle_v2/build/oracle_{c["index"]}_reference/layers.json')]:
            ls=read(layers)['Layers'];a=[v for v in ls if v['LayerType']=='kgen'and c['stem']+'/Add]'in v.get('Metadata','')];assert len(a)==1
            fn=a[0]['TacticName'];blob=engine.read_bytes();parts=list(sections(blob,fn));assert parts and len({x['text_sha256']for x in parts})==1
            name=f'{label}_{c["index"]}';cub=d/(name+'.cubin');cub.write_bytes(extract(blob,parts[0]['engine_offset']))
            item['artifacts'][label]=dict(function=fn,text=parts,engine_sha256=sha(engine),cubin_sha256=sha(cub),name=name)
        rows.append(item)
    (d/'MANIFEST.json').write_text(json.dumps(rows,indent=2))
def instructions(path,fn):
    text=path.read_text();part=text.split('Function : '+fn+'\n');assert len(part)==2
    part=part[1].split('Function : ',1)[0]
    lines=re.findall(r'/\*[0-9a-f]+\*/\s+(.*?)\s*;',part)
    assert len(lines)>50;return lines
def review():
    rows=read(R/'math_v2/MANIFEST.json');out=[]
    for row in rows:
        dag={}
        for label,a in row['artifacts'].items():
            assert sha(R/'math_v2'/(a['name']+'.cubin'))==a['cubin_sha256']
            dag[label]=math_dag(instructions(R/'math_v2'/(a['name']+'.cubin.sass'),a['function']))
        assert dag['full']['output_words']==dag['oracle']['output_words'],row['case']
        out.append(dict(case=row['case'],output_words=dag['full']['output_words'],artifacts=row['artifacts']))
    result=dict(pass_check=True,scope='Actual full/oracle four residual arithmetic DAGs; address and scale correctness separately require native output checks.',rows=out)
    with(R/'MATH_DAG_REVIEW.json').open('x')as f:json.dump(result,f,indent=2)
    print('All four full/oracle arithmetic DAGs equal')
if __name__=='__main__':
    {'prepare':prepare,'review':review}[sys.argv[1]]()
