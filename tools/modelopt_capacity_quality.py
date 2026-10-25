#!/usr/bin/env python3
"""Score independent native batch exports with the frozen shared decoder/protocol."""
import argparse
import json
from pathlib import Path
import numpy as np
import cv2
import torch
from evaluate_visdrone import decode_prediction,preprocess
from trt_quality import geometry,verify_sources
from score_visdrone_official import parse_predictions,verify_toolkit
from visdrone_contract import sha256,write_json
from visdrone_official_metrics import evaluate,parse_annotations,filter_ignored_regions,PROTOCOL,SOURCE_COMMIT

def require(ok,text):
    if not ok:raise ValueError(text)

def load_export(root):
    require((root/'EXPORT_COMPLETE.txt').is_file(),'Incomplete native export')
    manifest=json.loads((root/'artifact_sha256.json').read_text())
    for name,h in manifest.items():require(sha256(root/name)==h,'Native artifact changed: '+name)
    run=json.loads((root/'run.json').read_text());verify_sources(run['source_sha256'])
    require(run['scope'] in ['native_batch_smoke','native_batch_full'],'Wrong scope')
    expected=8 if run['scope'].endswith('smoke') else 548
    require(len(run['records'])==expected and run['batch'] in [1,2,4] and run['contexts'] in [1,2],'Wrong export size')
    return run

def score(root,assets,output):
    run=load_export(root);output.mkdir(parents=True,exist_ok=False);(output/'predictions').mkdir()
    toolkit=verify_toolkit(assets/'code/VisDrone2018-DET-toolkit');torch.set_num_threads(4)
    items=[];inputs=[];scored=[]
    for i,row in enumerate(run['records']):
        require(row['request_index']==i and row['batch_group']==i//run['batch'] and row['member']==i%run['batch'],'Wrong native member mapping')
        image=assets/'data/DET/VisDrone2019-DET-val/images'/row['image']
        annotation=assets/'data/DET/VisDrone2019-DET-val/annotations'/row['annotation']
        require(sha256(image)==row['image_sha256'] and sha256(annotation)==row['annotation_sha256'],'Dataset changed')
        d=root/'session'/f'{i:04d}';metadata=json.loads((d/'raw.json').read_text())
        g=geometry(row['width'],row['height'])
        require(metadata==dict(g,dtype='float32_le',shape=[1,15,8400],nms_applied=False),'Native output geometry differs')
        raw=np.fromfile(d/'raw.bin',dtype='<f4').reshape(1,15,8400);require(np.isfinite(raw).all(),'Non-finite raw output')
        if run['scope'].endswith('smoke'):
            pixels=cv2.imread(str(image));expected,_=preprocess(pixels)
            tensor=np.fromfile(d/'input.bin',dtype='<f4').reshape(1,3,640,640)
            maximum=float(np.max(abs(tensor-expected)));require(maximum==0,'CUDA input no longer exactly matches frozen host preprocessing')
            inputs.append(dict(image=row['image'],max_abs=maximum))
        params=dict(ratio=(g['scale'],g['scale']),left=g['padding'][0],top=g['padding'][1])
        boxes,truncated=decode_prediction(raw,row['width'],row['height'],params,.001,.7,8400)
        require(not truncated,'Candidate cap reached')
        prediction=output/'predictions'/row['annotation']
        np.savetxt(prediction,np.column_stack((boxes,np.full((len(boxes),2),-1))),delimiter=',',fmt='%.9g')
        gt,dt,ignore=filter_ignored_regions(parse_annotations(annotation),parse_predictions(prediction),row['height'],row['width'])
        items.append((gt,dt));scored.append(dict(image=row['image'],prediction_count=len(boxes),prediction_sha256=sha256(prediction),ignore_filter=ignore))
        if (i+1)%100==0 or i+1==len(run['records']):print('Native batch scored:',run['label'],run['batch'],i+1,'/',len(run['records']),flush=True)
    metrics=evaluate(items);require(load_export(root)==run,'Native export changed during scoring')
    write_json(output/'metrics.json',metrics)
    write_json(output/'run.json',dict(scope=run['scope'],label=run['label'],batch=run['batch'],contexts=run['contexts'],
        engine_sha256=run['engine_sha256'],runner_sha256=run['runner_sha256'],source_sha256=run['source_sha256'],
        export_run_sha256=sha256(root/'run.json'),export_manifest_sha256=sha256(root/'artifact_sha256.json'),
        image_count=len(items),input_checks=inputs,confidence=.001,nms_iou=.7,max_detections=8400,
        evaluation_protocol=PROTOCOL,official_source_commit=SOURCE_COMMIT,matlab_parity_verified=False,toolkit=toolkit,
        predictions=scored,caller_sha256=sha256(Path(__file__)),performance_evidence=False))
    (output/'SCORED.txt').write_text('Native batch score complete; apply explicit quality thresholds separately.\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['export','assets','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();score(a.export.resolve(),a.assets.resolve(),a.output.resolve())
