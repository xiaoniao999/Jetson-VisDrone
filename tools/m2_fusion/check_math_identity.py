"""Bind each primitive oracle to current full-engine CUDA text, CPU-only."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

def sha(b):return hashlib.sha256(b).hexdigest()

def sections(blob,function):
    pos=0
    while True:
        off=blob.find(b'\x7fELF',pos)
        if off<0:return
        pos=off+4
        try:
            h=struct.unpack_from('<16sHHIQQQIHHHHHH',blob,off)
            if h[0][4:6]!=b'\x02\x01' or h[2]!=190 or h[8]!=64 or h[11]!=64 or not 0<h[12]<4096 or h[13]>=h[12]:continue
            rows=[struct.unpack_from('<IIQQQQIIQQ',blob,off+h[6]+64*i)for i in range(h[12])]
            strings=rows[h[13]];table=blob[off+strings[4]:off+strings[4]+strings[5]]
            for z in rows:
                end=table.find(b'\0',z[0]);name=table[z[0]:end].decode('ascii')
                if name=='.text.'+function:
                    text=blob[off+z[4]:off+z[4]+z[5]]
                    assert len(text)==z[5] and text
                    yield dict(engine_offset=off,text_bytes=len(text),text_sha256=sha(text),registers=z[7]>>24)
        except(struct.error,UnicodeDecodeError,IndexError):continue

def check(project,root):
    parent=project/'outputs/modelopt_m16_20261030_v1'
    full=(parent/'full_pull/engines/m16_linear_l5/model.engine').read_bytes()
    assert sha(full)=='55ae214051793545c8a00877f93b3064b0ca1b289db7dfa37a8ccc5edcb2dd1e'
    ls=json.loads((parent/'full_raw_qualified/profile_m16_linear_l5/layers.json').read_text())['Layers']
    plan=json.loads((root/'PLAN.json').read_text());rows=[]
    for c in plan['cases']:
        actual=[x for x in ls if x['LayerType']=='kgen'and c['stem']+'/Add]'in x.get('Metadata','')]
        oracle=json.loads((root/f'native_pull/smoke/case{c["index"]}_chunk0/reference.layers.json').read_text())['Layers']
        math=[x for x in oracle if x['LayerType']=='kgen'and c['stem']+'/Add]'in x.get('Metadata','')]
        assert len(actual)==len(math)==1
        function=actual[0]['TacticName'];assert math[0]['TacticName']==function
        reference=(root/f'native_pull/build/oracle_{c["index"]}_reference/model.engine').read_bytes()
        fulltext=list(sections(full,function));subtext=list(sections(reference,function))
        assert fulltext and subtext and len({x['text_sha256']for x in fulltext+subtext})==1
        rows.append(dict(case=c['index'],function=function,full_text=fulltext,oracle_text=subtext,oracle_engine_sha256=sha(reference)))
    result=dict(status='current_full_and_four_native_oracle_text_byteexact',full_engine_sha256=sha(full),cases=rows,
        scope='Static math code identity only; numerical domain, producer/consumer formats and19Conv implementations require separate gates.')
    with (root/'MATH_IDENTITY.json').open('x')as f:json.dump(result,f,indent=2);f.write('\n')
    print(result['status'])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True);p.add_argument('--study',type=Path,required=True)
    a=p.parse_args();check(a.project,a.study)
