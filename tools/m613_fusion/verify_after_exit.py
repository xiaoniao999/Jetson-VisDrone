"""Independent post-writer verification of both completed artifact seals."""
from pathlib import Path
import hashlib,json
P=Path(__file__).resolve().parents[2]
def sha(f):
    with f.open('rb')as s:return hashlib.file_digest(s,'sha256').hexdigest()
for name,seal in [('modelopt_m13_20261031_v1','LOCAL_RESULT_FROZEN.json'),('modelopt_m613_20261031_v1','RESULT_FROZEN.json')]:
    r=P/'outputs'/name;v=json.loads((r/seal).read_text());count=0
    for base,items in [(r,v['files_sha256']),(P,v.get('public_sources_sha256',{})),(P,v.get('public_results_sha256',{})),(P,v.get('original_core_sha256',{}))]:
        for n,h in items.items():assert sha(base/n)==h,(name,n);count+=1
    result=dict(status='pass',independent_after_writer_exit=True,files_verified=count,seal_sha256=sha(r/seal))
    with(r/('LOCAL_RESULT_POST_EXIT_CHECK.json'if name=='modelopt_m13_20261031_v1'else'RESULT_POST_EXIT_CHECK.json')).open('x')as f:json.dump(result,f,indent=2)
    print(name,result)
