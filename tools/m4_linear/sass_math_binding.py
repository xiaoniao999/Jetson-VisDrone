#!/usr/bin/env python3
"""Conservative symbolic check of the two observed Myelin arithmetic DAGs.

Ignores address/control prologues; requires all 8 stored Half expressions to
match exactly, including predication, FMA, MUFU, constants, bit ops and packing.
This is a math check, not an address/stride or whole-kernel identity proof.
"""
import hashlib
import json
from pathlib import Path
import re
import struct


def math_dag(texts):
    regs={};preds={'PT':'true'};loads=0;stores=[];seen=[]
    def node(op,*args):
        s=json.dumps([op,*args],separators=(',',':'))
        d=hashlib.sha256(s.encode()).hexdigest();seen.append((d,s));return d
    def val(s):
        s=s.strip().replace('.reuse','')
        if s.startswith('|') and s.endswith('|'):return node('abs',val(s[1:-1]))
        if s.startswith('-'):return node('neg',val(s[1:]))
        if s=='RZ':return node('bits',0)
        if s.startswith('R'):
            m=re.fullmatch(r'(R\d+)(?:\.(H[01]_H[01]))?',s)
            assert m and m[1] in regs,('Unknown arithmetic register',s)
            return node(m[2],regs[m[1]]) if m[2] else regs[m[1]]
        if s.startswith('c['):return node('parameter',s)
        if s.startswith('0x'):return node('bits',int(s,16))
        return node('bits',struct.unpack('<I',struct.pack('<f',float(s)))[0])
    def pred(p):
        return node('not',preds[p[1:]]) if p.startswith('!') else preds[p]
    def put(dst,v,guard):
        if guard:
            old=regs[dst]
            v=node('select',preds[guard[1:]],old,v) if guard.startswith('!') else node('select',preds[guard],v,old)
        regs[dst]=v
    for text in texts:
        m=re.fullmatch(r'(?:(@!?P\d+)\s+)?([\w.]+)\s*(.*)',text.strip().replace('.reuse',''))
        assert m,text
        guard=m[1][1:] if m[1] else None;op=m[2];a=[x.strip() for x in m[3].split(',')]
        if op.startswith('LDG.E.128'):
            assert guard is None
            base=int(a[0][1:])
            for j in range(4):regs[f'R{base+j}']=node('input_word',loads,j)
            loads+=1
        elif loads==2 and op in ('FMUL','FFMA','FADD','MUFU.EX2','MUFU.RCP','HADD2.F32'):
            put(a[0],node(op,*[val(x) for x in a[1:]]),guard)
        elif loads==2 and op=='FSETP.GE.AND':
            assert a[1]=='PT' and a[-1]=='PT' and guard is None
            preds[a[0]]=node('GE',val(a[2]),val(a[3]))
        elif loads==2 and op=='FSEL':
            assert guard is None
            if a[3].startswith('!'):v=node('select',preds[a[3][1:]],val(a[2]),val(a[1]))
            else:v=node('select',preds[a[3]],val(a[1]),val(a[2]))
            put(a[0],v,None)
        elif loads==2 and op=='LOP3.LUT':
            assert a[-1]=='!PT' and guard is None
            put(a[0],node('LOP3',*[val(x) for x in a[1:4]],int(a[4],16)),None)
        elif op=='HFMA2.MMA':
            assert a[1:3]==['-RZ','RZ'] and guard is None
            # Two exact immediate constructors observed in both complete reports.
            constants={('0','0'):0,('1.125','-9232'):0x3c80f082}
            put(a[0],node('bits',constants[tuple(a[3:])]),None)
        elif loads==2 and op=='MOV':put(a[0],val(a[1]),guard)
        elif loads==2 and op=='F2FP.PACK_AB':put(a[0],node(op,val(a[1]),val(a[2])),guard)
        elif op=='STG.E.128':
            base=int(a[1][1:]);stores.append([regs[f'R{base+j}'] for j in range(4)])
    assert loads==2 and len(stores)==1
    return dict(output_words=stores[0],expressions=dict(seen),scope='arithmetic only; address/stride and invocation parameters require separate native output qualification')


def main():
    study=Path('outputs/modelopt_m4_20261030_v1');root=study/'linear_candidate_v1'
    full=json.loads((study/'evidence_raw_qualified/native_silu_add96/sass_review.json').read_text())
    full_dag=math_dag([x['text'] for x in full['instructions']])
    f=root/'native_sass_source/oracle0_embedded_1.cubin.sass'
    oracle=[m[1] for line in f.read_text().splitlines() if (m:=re.search(r'/\*[0-9a-f]+\*/\s*(.*?)\s*;',line))]
    oracle_dag=math_dag(oracle)
    result=dict(status='pass' if full_dag['output_words']==oracle_dag['output_words'] else 'fail',
                full_function=full['kernel'],oracle_function='__myl_CastCastMulTanhMulAddMulAddCast_0x445475d600648fea9cc262ca1e9e86cd',
                full_dag=full_dag,oracle_dag=oracle_dag,exact_function_identity=False,
                native_whole19_correctness_still_required=True)
    p=root/'numeric/SASS_MATH_BINDING.json';assert not p.exists();p.write_text(json.dumps(result,indent=2)+'\n')
    assert result['status']=='pass','Actual arithmetic DAG differs; stop'


if __name__=='__main__':main()
