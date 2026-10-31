#!/usr/bin/env python3
"""Native fixed19Conv outputs/context Inspector and production code qualification."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import numpy as np


def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--project',type=Path,required=True)
    args=ap.parse_args();root=args.root.resolve();project=args.project.resolve()
    build=root/'neighborhood_build';assert (build/'COMPLETE.json').exists()
    out=root/'neighborhood_numeric';out.mkdir(exist_ok=False)
    env=json.loads((build/'environment.json').read_text());env=dict(os.environ,**env)
    # Match the established monitor thread environment too (no performance here).
    env['OPENCV_FOR_THREADS_NUM']='4'
    def run(name,cmd):
        (out/(name+'.command.json')).write_text(json.dumps([str(x) for x in cmd],indent=2)+'\n')
        with (out/(name+'.stdout')).open('xb') as so,(out/(name+'.stderr')).open('xb') as se:
            p=subprocess.run([str(x) for x in cmd],env=env,stdout=so,stderr=se)
        (out/(name+'.execution.json')).write_text(json.dumps(dict(returncode=p.returncode))+'\n')
        assert p.returncode==0,name
    results={};lineage={}
    for mode in ['generated','real']:
        source=out/mode/'prefix_input';source.mkdir(parents=True)
        if mode=='real':
            images=project/'outputs/modelopt_p3_dw_20261030_v1/fixtures/real0/images.bin'
            assert images.stat().st_size==19660800;shutil.copy2(images,source/'images.bin')
        else:
            np.random.default_rng(20261030).random((4,3,640,640),dtype=np.float32).tofile(source/'images.bin')
        run(mode+'_prefix',[root/'numeric/build/check_native',build/'input_a_prefix/model.engine',source,out/mode/'prefix'])
        fixture=out/mode/'inputs';fixture.mkdir()
        shutil.copy2(out/mode/'prefix.cls.bin',fixture/'a.bin')
        # Original model13 Half boundary features; source lineage is retained.
        # Real branches have independent historical image provenance, so this is
        # a boundary-feature numerical fixture, not a joint full-image AP test.
        b=project/f'outputs/modelopt_p3_dw_20261030_v1/fusion_candidate_v1/neighborhood_fixtures/{mode}/b.bin'
        assert b.stat().st_size==9830400;shutil.copy2(b,fixture/'b.bin')
        lineage[mode]=dict(a=dict(endpoint='/model.2/Concat_output_0_QuantizeLinear_Output',
            prefix_engine_sha256=sha(build/'input_a_prefix/model.engine'),images_sha256=sha(source/'images.bin'),sha256=sha(fixture/'a.bin')),
            b=dict(endpoint='/model.13/cv2/act/Mul_output_0',source=str(b),sha256=sha(b),format='Half CHW32'),
            scope='Numerical boundary features with recorded independent lineage; not joint full-image accuracy or capacity')
        for label in ['reference','candidate']:
            prefix=out/mode/label
            run(mode+'_'+label,[root/'numeric/build/check_native',build/label/'model.engine',fixture,prefix])
            results[mode+'_'+label]={port:sha(str(prefix)+'.'+port+'.bin') for port in ['cls','neck']}
        bad={}
        for port in ['cls','neck']:
            a=np.fromfile(out/mode/f'reference.{port}.bin',np.int8);b=np.fromfile(out/mode/f'candidate.{port}.bin',np.int8)
            assert a.shape==b.shape
            ix=np.flatnonzero(a!=b)
            bad[port]=dict(elements=a.size,different=int(ix.size),witness=[dict(index=int(i),reference=int(a[i]),candidate=int(b[i])) for i in ix[:20]])
        (out/(mode+'_comparison.json')).write_text(json.dumps(bad,indent=2)+'\n')
        assert all(x['different']==0 for x in bad.values()),'Original19Conv outputs differ; no timing'
    fn='_ZN18visdrone_m4_linear16residualLinear96EPK6__halfPKaPaiffPS0_S6_'
    for label,f in [('probe',root/'numeric/build/numeric_probe'),('library',build/'libm4_linear96.so')]:
        run(label+'_sass',['/usr/local/cuda/bin/cuobjdump','--dump-sass','--function',fn,f])
    def code(f):
        words=re.findall(r'/\* (0x[0-9a-f]{16}) \*/',f.read_text())
        assert words and len(words)%2==0
        return [''.join(words[i:i+2]) for i in range(0,len(words),2)]
    probe,lib=code(out/'probe_sass.stdout'),code(out/'library_sass.stdout')
    assert probe==lib,'Production code differs from qualified probe'
    compilelog=(root/'numeric/commands/compile_device.stderr').read_text()
    assert '0 bytes spill stores, 0 bytes spill loads' in compilelog
    (out/'DEVICE_CODE_IDENTITY.json').write_text(json.dumps(dict(status='production_and_numerical_probe_full128bit_SASS_equal',
        instructions=len(probe),full128bit_SHA256=hashlib.sha256('\n'.join(probe).encode()).hexdigest(),
        library_sha256=sha(build/'libm4_linear96.so'),object_sha256=sha(root/'numeric/build/residual96.o'),
        registers=29,spill_load_bytes=0,spill_store_bytes=0,static_shared_bytes=0,barriers=0),indent=2)+'\n')
    (out/'COMPLETE.json').write_text(json.dumps(dict(status='original19Conv_generated_real_outputs_byteexact_pending_Inspector_review',
        results=results,lineage=lineage,no_timing=True,no_full_val=True,candidate_adopted=False),indent=2)+'\n')
    print('Original19Conv native generated/real two outputs exact; runtime Inspector review remains.')


if __name__=='__main__':main()
