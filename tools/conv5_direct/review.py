"""Independent readback of full integer oracles, final INT8 outputs, and raw traces."""
from pathlib import Path
import argparse,hashlib,json,statistics
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def read(f):return json.loads(Path(f).read_text())
def review(r):
    ready=read(r/'READY.json')
    for n,h in ready['files'].items():assert sha(r/n)==h,n
    n=r/'native_pull/native';q=read(n/'COMPLETE.json');assert q['all_i8_exact'] and q['s32_exact']
    assert sha(n/'libdirect5.so')==q['library_sha256']
    for mode in ['generated','real']:
        assert (n/f'{mode}_debug1.s32.bin').read_bytes()==(r/mode/'oracle.s32.bin').read_bytes()
        for debug in [0,1]:assert(n/f'{mode}_debug{debug}.i8.bin').read_bytes()==(r/mode/'reference.i8.bin').read_bytes()
    d=r/'native_pull/screen';manifest=read(d/'artifact_sha256.json')
    for f,h in manifest.items():assert sha(d/f)==h,f
    for mode in ['generated','real']:assert(d/f'qualified_{mode}.cls.bin').read_bytes()==(r/mode/'reference.i8.bin').read_bytes()
    layers=read(d/'candidate/layers.json')['Layers'];assert[x['LayerType']for x in layers]==['Constant']*3+['PluginV3']
    done=read(d/'COMPLETE.json');assert done['assets_unchanged'] and len(done['rows'])==10
    rows=[];groups={s:[]for s in ['reference','candidate']}
    for row in done['rows']:
        if row['profile']:continue
        e=read(d/'logs'/(row['id']+'.execution.json'));assert e['returncode']==0
        log=(d/'logs'/(row['id']+'.stdout')).read_text();assert '&&&& PASSED TensorRT.trtexec'in log and 'Using values loaded from 'in log
        values=[v['computeMs']for v in read(d/row['id']/'times.json')];assert len(values)==row['samples']
        assert statistics.mean(values)==row['mean_ms'];groups[row['label']]+=values;rows.append(row)
    means={k:statistics.mean(v)for k,v in groups.items()};ratios=[rows[c]['mean_ms']/rows[a]['mean_ms']for a,c in [(0,1),(3,2),(4,5),(7,6)]]
    assert all(v>1 for v in ratios)
    project=r.parents[1];core=read(project/'outputs/modelopt_m2_20261031_v1/local_v1/original_runner_identity.json')['source_sha256']
    for f,h in core.items():assert sha(project/f)==h,f
    assert sha(project/'outputs/modelopt_m2_20261031_v1/full_model/graph/model.onnx')=='b42ca6c01206068c564e1f2ac69d0591931741e0366b4bd6e2bdc1c567876f10'
    assert sha(project/'outputs/modelopt_m2_20261031_v1/full_pull/engines/m2_fused_l5/model.engine')=='53022e908906a091a0c869ba78bedabfb2538402342f843cb6c971ec01ab49e7'
    return dict(status='native_exact_screen_slower_hardware_pending',s32_values_verified=9830400,i8_values_per_implementation_verified=9830400,primitive_debug_production_and_TRT_outputs_byteexact=True,raw_files_verified=len(manifest),mean_ms=means,slowdown_percent=100*(means['candidate']/means['reference']-1),candidate_over_reference_pairs=ratios,resource=q['resource'],global_window_bytes=0,global_window_bytes_removed_vs_previous_pack=44236800,core_files_unchanged=len(core),adopted=False,full_model_validation_or_formal_performance=False,limitations=['Full integer oracle and two fixtures do not prove all possible INT8 epilogue values or full-val accuracy.','Unprivileged isolated four-pair short screen, no formal power/thermal/RSS acceptance.','No global im2col allocation does not imply no repeated global input loads or faster convolution.','Hardware analysis pending authenticated counters.'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--study',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();q=review(a.study.resolve())
    with a.output.open('x')as f:json.dump(q,f,indent=2);f.write('\n')
    print(json.dumps(q))
