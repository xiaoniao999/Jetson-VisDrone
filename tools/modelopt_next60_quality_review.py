#!/usr/bin/env python3
"""Review current C192_model19 full export using the existing decoder and precision gates.

Both engines have fresh548 exports. Accepted control scores are reused only after
all548 fresh outputs match the accepted bytes under thirteen runtime libraries.
"""
from pathlib import Path
from copy import deepcopy
import argparse
import hashlib
import json
import shutil
import sys
import cv2
import numpy as np
from evaluate_visdrone import preprocess
from modelopt_capacity_quality import load_export
from modelopt_precision_budget import native_budget, quality


def read(f): return json.loads(Path(f).read_text())
def sha(f): return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def write(f,v):
    f=Path(f);f.parent.mkdir(parents=True,exist_ok=True)
    assert not f.exists(),f
    f.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def review(study):
    study=study.resolve();project=study.parents[1];full=study/'full_model';pull=study/'full_pull'
    old=project/'outputs/modelopt_m19_20261031_v1/full_pull'
    reviewed=old.parent/'full_model'
    frozen=read(old.parent/'FULL_QUALITY_FROZEN.json')['files_sha256']
    for n in ['quality_gate.json','candidate_original_MAC_budget.json','scores/m19_fused_l5/metrics.json','scores/m19_fused_l5/run.json']:
        assert sha(reviewed/n)==frozen['full_model/'+n], 'Reviewed control source changed: '+n
    oldgate=read(reviewed/'quality_gate.json');control=oldgate['models']['m19_fused_l5']['enqueue']
    assert control['engine_sha256']=='6b4a342266d7c2b794640cdf6cf26f9908c94113d60bc05821aa6adca452954d'
    oldrun=read(old/'quality/m19_fused_l5/full_context1/run.json')
    assert oldrun['engine_sha256']==control['engine_sha256'] and len(oldrun['records'])==548
    oldimages={x['image']:x for x in oldrun['records']}
    fresh_control=load_export(pull/'quality/m19_fused_l5/full_context1')
    assert fresh_control['engine_sha256']==control['engine_sha256'] and len(fresh_control['records'])==548
    assert [(v['image'],v['raw_sha256'],v['raw_metadata_sha256'])for v in fresh_control['records']]==[(v['image'],v['raw_sha256'],v['raw_metadata_sha256'])for v in oldrun['records']]

    identity=read(full/'runner_identity.json');assert oldrun['runner_sha256']==identity['sha256']
    assert oldrun['source_sha256']==identity['source_sha256'] and oldrun['new_source_sha256']==identity['new_source_sha256']
    models={};summary=[];budgets={};inspections={}
    extensions=read(full/'build_plan.json')['runtime_extensions']
    assets={x['path']:x['sha256'] for x in extensions.values()}
    control_metrics=control['metrics'];candidate_metrics=read(full/'scores/m8_m2unary_l5/metrics.json')
    full_candidate=load_export(pull/'quality/m8_m2unary_l5/full_context1')
    assert full_candidate['runner_sha256']==identity['sha256']
    references=read(project/'outputs/modelopt_capacity_20261025_v1/quality_gate.json')['models']['fresh_fp16']
    original_rows=read(reviewed/'candidate_original_MAC_budget.json')['compute']
    original_rows=[{k:r[k] for k in ['name','operator','macs']} for r in original_rows]
    source_control=full/'control_reused_evidence'
    for name,source in [('quality_gate.json',reviewed/'quality_gate.json'),('full_run.json',old/'quality/m19_fused_l5/full_context1/run.json'),
                       ('full_manifest.json',old/'quality/m19_fused_l5/full_context1/artifact_sha256.json'),
                       ('metrics.json',reviewed/'scores/m19_fused_l5/metrics.json'),('score_run.json',reviewed/'scores/m19_fused_l5/run.json')]:
        assert source.is_file();(source_control/name).parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,source_control/name)
    # The accepted gate stores a compact metric view; the scored file also has
    # protocol/matrix/AR fields. Compare every stored gate field without dropping
    # any AP/AP50/class value or inventing a new metric representation.
    source_metrics=read(source_control/'metrics.json')
    assert {k:source_metrics[k] for k in control_metrics}==control_metrics
    for label,metrics in [('m19_fused_l5',control_metrics),('m8_m2unary_l5',candidate_metrics)]:
        checks=[];runs={}
        for c in [1,2]:
            export=pull/'quality'/label/f'smoke_context{c}';run=load_export(export);runs[c]=run
            assert run['runner_sha256']==identity['sha256'] and run['engine_sha256']==(control['engine_sha256'] if label=='m19_fused_l5' else full_candidate['engine_sha256'])
            for i,row in enumerate(run['records']):
                image=project.parent/'visdrone-assets/data/DET/VisDrone2019-DET-val/images'/row['image']
                assert sha(image)==row['image_sha256']
                expected,_=preprocess(cv2.imread(str(image)))
                actual=np.fromfile(export/'session'/f'{i:04d}'/'input.bin',dtype='<f4').reshape(1,3,640,640)
                maximum=float(np.max(np.abs(actual-expected)));assert maximum==0
                if label=='m19_fused_l5':
                    previous=oldimages[row['image']]
                    assert row['raw_sha256']==previous['raw_sha256'] and row['raw_metadata_sha256']==previous['raw_metadata_sha256']
                checks.append(dict(image=row['image'],contexts=c,max_abs=maximum))
        assert [(r['raw_sha256'],r['raw_metadata_sha256']) for r in runs[1]['records']]==[(r['raw_sha256'],r['raw_metadata_sha256']) for r in runs[2]['records']]
        comparisons={f'comparison_FP16_batch{n}':quality(metrics,references[str(n)]['metrics']) for n in [1,4]}
        passes=all(v['all_quality_targets_pass'] for v in comparisons.values())
        evidence={}
        for c in [1,2]:
            for n in ['run.json','artifact_sha256.json']:
                rel=f'quality/{label}/smoke_context{c}/{n}';target=full/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(pull/rel,target);evidence[rel]=sha(target)
        if label=='m19_fused_l5':
            for n in ['run.json','artifact_sha256.json']:
                rel=f'quality/{label}/full_context1/{n}';target=full/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(pull/rel,target);evidence[rel]=sha(target)
        if label=='m8_m2unary_l5':
            for n in ['run.json','artifact_sha256.json']:
                rel=f'quality/{label}/full_context1/{n}';target=full/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(pull/rel,target);evidence[rel]=sha(target)
            for n in ['metrics.json','run.json']:evidence[f'scores/{label}/{n}']=sha(full/f'scores/{label}/{n}')
            layers=read(pull/'native_diagnostic/out.bin.layers.json')['Layers']
        else:
            for f in source_control.iterdir():evidence[str(f.relative_to(full))]=sha(f)
            layers=read(study/'CURRENT_FULL_LAYERS.json')['Layers']
        budget=native_budget(layers,original_rows)
        budget['equivalent_graph_accounting']=read(reviewed/'candidate_original_MAC_budget.json')['equivalent_graph_accounting']
        budgets[label]=budget['summary'];inspections[label]=layers
        if label=='m8_m2unary_l5':write(full/'candidate_original_MAC_budget.json',budget)
        models[label]={'enqueue':dict(quality_pass=passes,input_checks_pass=True,
            context_checks={str(c):dict(pass_check=True,raw_bitexact_context1_and_2=True,images=8) for c in [1,2]},
            metrics=metrics,engine_sha256=runs[1]['engine_sha256'],runtime_extension_assets=assets,
            **comparisons,AP_delta_m19_fused_l5_pp=(metrics['AP']-control_metrics['AP'])*100,
            input_checks=checks,evidence_files=evidence,
            control_full548_reused=False,control_scored_metrics_reused=label=='m19_fused_l5')}
        summary.append(dict(label=label,AP_percent=metrics['AP']*100,AP50_percent=metrics['AP50']*100,
                            quality_pass=passes,engine_sha256=runs[1]['engine_sha256']))
    # One true B4 scene, bounded caller output must match the new RAW smoke.
    diag=pull/'native_diagnostic/out.bin';smoke=pull/'quality/m8_m2unary_l5/smoke_context1/session'
    assert diag.read_bytes()==b''.join((smoke/f'{i:04d}'/'raw.bin').read_bytes() for i in range(4))
    input4=b''.join((smoke/f'{i:04d}'/'input.bin').read_bytes() for i in range(4))
    assert hashlib.sha256(input4).hexdigest()=='c964b81914f4cd492d4af3d92d9b549db830b0d484f58d37bb02bdffff976814'
    (full/'input4.bin').write_bytes(input4)
    gate=dict(scope='native_next60_full_val_and_context_smoke',split='val',image_count=548,
        models=models,runtime_extensions=extensions,runtime_extension_assets=assets,
        LD_PRELOAD=':'.join(assets),runner_sha256=identity['sha256'],source_sha256=identity['source_sha256'],
        new_source_sha256=identity['new_source_sha256'],input4_sha256=sha(full/'input4.bin'),
        native_budgets=budgets,performance_accepted=False,video_accepted=False)
    write(full/'quality_gate.json',gate)
    write(full/'quality_summary.json',dict(status='native_next60_full_quality_reviewed',rows=summary,budgets=budgets,
        diagnostic_only_labels=[x['label'] for x in summary if not x['quality_pass']],control_full548_reused=False))
    write(full/'runtime_extensions.json',dict(extensions=extensions,LD_PRELOAD=gate['LD_PRELOAD']))
    (full/'QUALITY_REVIEWED.txt').write_text('Original fullval AP/AP50/class gates applied; independent performance/adoption pending.\n')
    manifest=read(pull/'engine_manifest.json')
    for label,e in manifest.items():
        e['quality_accepted']=models[label]['enqueue']['quality_pass'];e['performance_accepted']=False;e['runtime_extension_assets']=assets
    write(full/'engine_manifest.json',manifest)
    print(json.dumps(summary,ensure_ascii=False),flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--study',type=Path,required=True)
    review(a.parse_args().study)
