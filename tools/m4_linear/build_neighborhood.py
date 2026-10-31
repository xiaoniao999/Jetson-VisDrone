#!/usr/bin/env python3
"""Native builds only, fixed Builder5, no parameter search or inference timing."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess


def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--project',type=Path,required=True)
    a=ap.parse_args();root=a.root.resolve();project=a.project.resolve();out=root/'neighborhood_build'
    assert not out.exists();out.mkdir()
    def run(name,cmd,env=None):
        (out/(name+'.command.json')).write_text(json.dumps([str(v) for v in cmd],indent=2)+'\n')
        with (out/(name+'.stdout')).open('xb') as so,(out/(name+'.stderr')).open('xb') as se:
            p=subprocess.run([str(v) for v in cmd],env=env,stdout=so,stderr=se)
        (out/(name+'.execution.json')).write_text(json.dumps(dict(returncode=p.returncode))+'\n')
        assert p.returncode==0,name
    nvcc='/usr/local/cuda/bin/nvcc';obj=root/'numeric/build/residual96.o'
    q=json.loads((root/'numeric/build/COMPLETE.json').read_text());assert sha(obj)==q['object_sha256']
    lib=out/'libm4_linear96.so'
    run('compile_plugin',[nvcc,'-std=c++17','-O2','-arch=sm_87','-shared','-Xcompiler=-fPIC',
        '-I/usr/include/aarch64-linux-gnu',root/'source/plugin_v3.cpp',obj,'-lnvinfer','-lnvinfer_plugin','-o',lib])
    plan=json.loads((root/'NATIVE_PARENT.json').read_text())
    for asset in plan['libraries'].values():assert sha(asset['path'])==asset['sha256']
    env=dict(os.environ,LD_PRELOAD=plan['LD_PRELOAD']+':'+str(lib))
    for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:env[v]='4'
    (out/'environment.json').write_text(json.dumps({k:env[k] for k in ['LD_PRELOAD','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']},indent=2)+'\n')
    builder=project/'outputs/modelopt_p3_20261028_v1/build_layout/p3_cache_builder'
    run('reference',[builder,root/'graphs/neighborhood_reference.onnx',out/'reference','chw32,chw32','chw32,chw32'],env)
    (out/'no_tactic_patches.tsv').write_text('')
    run('candidate',[builder,root/'graphs/neighborhood_candidate.onnx',out/'candidate','chw32,chw32','chw32,chw32',
         out/'reference/timing.cache',out/'no_tactic_patches.tsv','--new-graph-keys'],env)
    run('input_a_prefix',[builder,root/'graphs/input_a_prefix.onnx',out/'input_a_prefix','linear','chw32'],env)
    (out/'COMPLETE.json').write_text(json.dumps(dict(status='native_neighborhood_engines_built_not_numerically_or_tactic_qualified',
        engines={k:sha(out/k/'model.engine') for k in ['reference','candidate','input_a_prefix']},
        library_sha256=sha(lib),qualified_device_object_sha256=sha(obj),builder_sha256=sha(builder)),indent=2)+'\n')


if __name__=='__main__':main()
