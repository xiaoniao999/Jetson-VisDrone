#!/usr/bin/env python3
"""Board-only numerical work; reuses the existing native Builder5 and checker.

No monitor, profiling, capacity timing, sudo or modification of old assets.
Every native command/output and first mismatch is retained.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(p, value):
    p = Path(p)
    assert not p.exists(), p
    p.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def run(root, name, argv):
    logs = root/'numeric'/'commands'
    logs.mkdir(parents=True, exist_ok=True)
    receipt=logs/(name+'.execution.json')
    if receipt.exists():
        assert json.loads(receipt.read_text())['returncode']==0, 'Never overwrite a failed command'
        assert json.loads((logs/(name+'.command.json')).read_text())==[str(x) for x in argv]
        return  # Reuse successful native execution; output bytes are audited below.
    write(logs/(name+'.command.json'), [str(x) for x in argv])
    with (logs/(name+'.stdout')).open('xb') as out, (logs/(name+'.stderr')).open('xb') as err:
        p = subprocess.run([str(x) for x in argv], stdout=out, stderr=err)
    write(logs/(name+'.execution.json'), dict(returncode=p.returncode))
    if p.returncode:
        raise RuntimeError(f'{name} failed: {p.returncode}; see retained logs')


def build(root, project):
    out=root/'numeric'/'build'
    out.mkdir(exist_ok=False)
    nvcc='/usr/local/cuda/bin/nvcc'
    run(root,'compile_device',[nvcc,'-std=c++17','-O3','-arch=sm_87','-lineinfo','-Xptxas=-v','-Xcompiler=-fPIC',
                             '-c',root/'source/residual96.cu','-o',out/'residual96.o'])
    run(root,'compile_probe',[nvcc,'-std=c++17','-O2','-arch=sm_87',root/'source/numeric_probe.cpp',out/'residual96.o','-o',out/'numeric_probe'])
    run(root,'compile_checker',[nvcc,'-std=c++17','-O2','-arch=sm_87','-I/usr/include/aarch64-linux-gnu',
                               root/'source/check_native.cpp','-lnvinfer','-ldl','-o',out/'check_native'])
    builder=project/'outputs/modelopt_p3_20261028_v1/build_layout/p3_cache_builder'
    for case in json.loads((root/'NATIVE_CASES.json').read_text())['cases']:
        i=case['index']
        run(root,f'build_oracle_{i}',[builder,root/f'graphs/oracle_{i}.onnx',out/f'oracle_{i}',
                                      'hwc16,chw32','chw32,hwc16,hwc16'])
        run(root,f'build_bridge_{i}',[builder,root/f'graphs/bridge_{i}.onnx',out/f'bridge_{i}','chw32','chw32'])
    write(out/'COMPLETE.json',dict(status='native_numeric_oracles_built_no_performance',
          builder_sha256=sha(builder), checker_sha256=sha(out/'check_native'), object_sha256=sha(out/'residual96.o'),
          probe_sha256=sha(out/'numeric_probe')))


def from_hwc(x):
    return x.reshape(4,80,80,3,32).transpose(0,3,1,2,4).copy().reshape(-1)


def compare(root, name, native, candidate, bits, skips):
    records=[]
    for port,dtype in [('cls',np.int8),('reg',np.uint16),('neck',np.uint16)]:
        a=np.fromfile(str(native)+f'.{port}.bin',dtype)
        b=np.fromfile(str(candidate)+f'.{port}.bin',dtype)
        if port!='cls':a=from_hwc(a)
        assert a.shape==b.shape==(4*96*80*80,)
        bad=np.flatnonzero(a!=b)
        record=dict(port=port,elements=a.size,different=bad.size,
                    native_sha256=sha(str(native)+f'.{port}.bin'),candidate_sha256=sha(str(candidate)+f'.{port}.bin'))
        if bad.size:
            record['first_witness']=[dict(index=int(k), raw_half_bits=int(bits[k]),skip=int(skips[k]),
                                          native=int(a[k]),candidate=int(b[k])) for k in bad[:20]]
        records.append(record)
    write(root/'numeric'/f'{name}.comparison.json',records)
    assert all(r['different']==0 for r in records), f'{name} differs; preserve and inspect witnesses'


def qualify(root, exhaustive):
    build=root/'numeric'/'build'
    assert (build/'COMPLETE.json').exists()
    cases=json.loads((root/'NATIVE_CASES.json').read_text())['cases']
    count=4*96*80*80
    finite=np.arange(65536,dtype=np.uint16)
    finite=finite[(finite&0x7c00)!=0x7c00]
    assert finite.size==63488
    total=int(finite.size)*256
    chunks=range((total+count-1)//count) if exhaustive else [-1]
    entries=[]
    for case in cases:
        i=case['index'];rs=case['residual_scale'];os=case['output_scale']
        for chunk in chunks:
            tag=f'{"finite" if exhaustive else "smoke"}_scale{i}_chunk{chunk+1}'
            folder=root/'numeric'/tag;folder.mkdir(exist_ok=True)
            if chunk==-1:
                # Covers all Half finite patterns, all skip codes, polynomial branch edges,
                # both signs and quantization saturation before exhaustive Cartesian work.
                k=np.arange(count,dtype=np.int64)
                bits=finite[k%finite.size]
                skips=((k*73+k//finite.size)%256).astype(np.uint8).view(np.int8)
            else:
                k=(np.arange(count,dtype=np.int64)+chunk*count)%total
                bits=finite[k//256]
                skips=(k%256).astype(np.uint8).view(np.int8)
            for filename,values in [('raw_chw32.bin',bits),('a.bin',bits.reshape(4,3,80,80,32).transpose(0,2,3,1,4).copy()),('b.bin',skips)]:
                f=folder/filename
                if f.exists():assert f.read_bytes()==values.tobytes(), 'Existing numeric input changed'
                else:values.tofile(f)
            run(root,tag+'_native',[build/'check_native',build/f'oracle_{i}/model.engine',folder,folder/'native'])
            layers=json.loads((folder/'native.layers.json').read_text())['Layers']
            tactics=[x.get('TacticName') for x in layers]
            binding=dict(expected=case['native_math_tactic'],actual=tactics,
                         exact_native_math_tactic=case['native_math_tactic'] in tactics)
            if not binding['exact_native_math_tactic']:
                # Initial strict function-name guard stopped before any candidate work.
                # CPU extraction now proves all four packed output expressions identical,
                # including FMA/predication/MUFU/bit ops; address code is not called identical.
                proof=json.loads((root/'numeric/SASS_MATH_BINDING.json').read_text())
                assert proof['status']=='pass' and proof['oracle_function'] in tactics
                cubin=(root/'source/oracle0_embedded_1.cubin').read_bytes()
                assert sha(root/'source/oracle0_embedded_1.cubin')=='bac73134d219321cc07e8261d3a89d0d4fec5e00c424c96d085b0976d17fca1c'
                assert (build/f'oracle_{i}/model.engine').read_bytes().count(cubin)==1
                binding.update(arithmetic_DAG_bytecode_bound=True,exact_kernel_address_identity=False,
                    proof_sha256=sha(root/'numeric/SASS_MATH_BINDING.json'))
            write(folder/'MATH_EQUIVALENCE.json',binding)
            run(root,tag+'_candidate',[build/'numeric_probe',folder,folder/'candidate',str(rs),str(os),'4','1'])
            compare(root,tag,folder/'native',folder/'candidate',bits,skips)
            # Null debug pointers exercise the future production path of the same kernel.
            if chunk in (-1,0):
                run(root,tag+'_nodebug',[build/'numeric_probe',folder,folder/'nodebug',str(rs),str(os),'4','0'])
                assert (folder/'nodebug.cls.bin').read_bytes()==(folder/'candidate.cls.bin').read_bytes()
                run(root,tag+'_bridge',[build/'check_native',build/f'bridge_{i}/model.engine',folder,folder/'bridge'])
                assert (folder/'bridge.cls.bin').read_bytes()==(folder/'b.bin').read_bytes(), 'Native inverse-DQ/Q changes code'
            entries.append(dict(case=i,chunk=chunk,elements=count))
            print(json.dumps(dict(status='numeric_case_pass',tag=tag)),flush=True)
    write(root/'numeric'/('EXHAUSTIVE_COMPLETE.json' if exhaustive else 'SMOKE_COMPLETE.json'),
          dict(status='native_numeric_byteexact',cases=entries, no_timing=True,
               all_finite_Half_by_all_INT8_per_scale=exhaustive,
               unique_pairs_per_scale=total if exhaustive else None,
               nonfinite_domain='not covered; require original quantized-Conv finite bound before production use'))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('command',choices=['build','smoke','exhaustive'])
    ap.add_argument('--root',type=Path,required=True);ap.add_argument('--project',type=Path,required=True)
    a=ap.parse_args();root=a.root.resolve()
    if a.command=='build':build(root,a.project.resolve())
    else:qualify(root,a.command=='exhaustive')
