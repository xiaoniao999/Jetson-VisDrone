"""Audit sparse eligibility versus actual selection and same-round target timings."""
from pathlib import Path
import argparse,hashlib,json,re,statistics
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def read(f):return json.loads(Path(f).read_text())
def review(r):
    d=r/'native_pull';ready=read(r/'READY.json')
    for n,h in ready['files'].items():assert sha(r/n)==h,n
    build=read(d/'build/COMPLETE.json')
    for label,h in build['engines'].items():assert sha(d/'build'/label/'model.engine')==h
    assert read(d/'build/dense/settings.json')['sparse_weights']is False
    assert read(d/'build/sparse/settings.json')['sparse_weights']is True
    for mode in ['generated','real']:
        a=d/f'qualification/{mode}_dense.cls.bin';b=d/f'qualification/{mode}_sparse.cls.bin'
        assert a.stat().st_size==4915200 and a.read_bytes()==b.read_bytes()
    selection=[]
    for label,folder,log in [('fused3x3',d/'build/sparse',d/'logs/build_sparse.stdout'),('conv_only',d/'probe_build/conv_only',d/'probe_build/logs/conv_only.stdout'),('packed1x1',d/'probe_build/pack_sparse',d/'probe_build/logs/pack_sparse.stdout')]:
        s=log.read_text();eligible=re.findall(r'\(Sparsity\) Found (\d+) layer\(s\) eligible',s);selected=re.findall(r'\(Sparsity\) Chose (\d+) layer\(s\) using sparse tactics',s)
        assert '1'in eligible and selected and all(int(n)==0 for n in selected)
        layers=read(folder/'layers.json')['Layers'];conv=[x for x in layers if 'Convolution'in x['LayerType']];assert len(conv)==1
        x=conv[0];assert x['Weights']['Type']=='Int8'
        selection.append(dict(label=label,eligible_counts=list(map(int,eligible)),selected_counts=list(map(int,selected)),layer_type=x['LayerType'],has_sparse_weights=x['HasSparseWeights'],tactic=x['TacticName'],tactic_value=x['TacticValue'],inputs=x['Inputs'],outputs=x['Outputs'],log_sha256=sha(log)))
    pd=read(d/'probe_build/COMPLETE.json')
    for label,h in pd['engines_sha256'].items():assert sha(d/'probe_build'/label/'model.engine')==h
    rows=read(d/'screen/COMPLETE.json')['rows'];assert len(rows)==15;groups={k:[]for k in ['original','dense','sparse']}
    for row in rows:
        n=row['id'];assert read(d/'logs'/(n+'.execution.json'))['returncode']==0
        log=(d/'logs'/(n+'.stdout')).read_text();assert '&&&& PASSED TensorRT.trtexec'in log and 'Using values loaded from 'in log
        if row['profile']:continue
        values=[x['computeMs']for x in read(d/'screen'/n/'times.json')];assert len(values)==row['samples'] and statistics.mean(values)==row['mean_ms'];groups[row['label']]+=values
    means={k:statistics.mean(v)for k,v in groups.items()}
    project=r.parents[1];core=read(project/'outputs/modelopt_m2_20261031_v1/local_v1/original_runner_identity.json')['source_sha256']
    for n,h in core.items():assert sha(project/n)==h,n
    prior={}
    for name in ['modelopt_conv35_pack_20261031_v1','modelopt_conv5_direct_20261031_v1']:
        root=project/'outputs'/name;manifest=read(root/'RESULT_FROZEN.json')['files']
        for n,h in manifest.items():assert sha(root/n)==h,n
        prior[name]=len(manifest)
    return dict(status='no_sparse_tactic_selected_no_speedup_training_not_started',selection=selection,mean_ms=means,
        sparse_flag_over_original_ratio=means['sparse']/means['original'],masked_dense_sparse_output_values_byteexact=9830400,
        original_accuracy_not_evaluated=True,training_started=False,adopted=False,full_model_built=False,core_files_verified=len(core),prior_frozen_files_verified=prior,
        limitations=['Specific Orin SM87 TensorRT10.16.2.10 B4 model.5 INT8 shapes and tested graph forms; not a claim that hardware or every custom implementation lacks sparsity.','HasSparseWeights describes weights, not proof of sparse execution. Final inspector and builder Chose0 agree.','Builder logs do not establish whether all sparse kernels were unavailable or filtered internally.','Short isolated unprivileged timing, not formal whole-model throughput. No training or accuracy recovery attempted because the hardware benefit prerequisite failed.'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--study',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();q=review(a.study.resolve())
    with a.output.open('x')as f:json.dump(q,f,ensure_ascii=False,indent=2);f.write('\n')
    print(json.dumps(dict(status=q['status'],mean_ms=q['mean_ms'],prior_verified=q['prior_frozen_files_verified'])))
