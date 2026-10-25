#!/usr/bin/env python3
"""Frozen-scale ModelOpt Q/DQ ablations and GPU quality screening.

No recalibration, no accepted model mutation, no host timing as Jetson evidence.
Q/DQ bypasses are explicit interventions; shared consumers are recorded.
"""
import argparse
from collections import Counter
import copy
import gc
import json
from pathlib import Path
import re

from visdrone_contract import check_onnx, sha256, write_json, CLASSES

QDQ_SHA='58a79be844e439b4a9529b4f20cb28f31126a6851b306d9373c7ed3c72a6dcba'
COARSE=['input','backbone','neck','regression','classification']


def require(ok,message):
    if not ok:raise ValueError(message)


def qgroup(source):
    if source=='images_cast_to_fp16':return 'input'
    name=source.lstrip('/')
    found=re.match(r'model\.(\d+)[/.]',name)
    require(found is not None,'Unassigned quantization source: '+source)
    index=int(found[1])
    if index<=10:return 'backbone'
    if index<=22:return 'neck'
    if re.match(r'model\.23[/.]cv2[/.]',name):return 'regression'
    if re.match(r'model\.23[/.]cv3[/.]',name):return 'classification'
    raise ValueError('Unassigned head quantization source: '+source)


def pair_index(model):
    from onnx import numpy_helper
    import numpy as np
    producers={o:n for n in model.graph.node for o in n.output}
    consumers={}
    for n in model.graph.node:
        for x in n.input:consumers.setdefault(x,[]).append(n)
    initializers={n.name:n for n in model.graph.initializer}
    pairs=[]
    for q in model.graph.node:
        if q.op_type!='QuantizeLinear':continue
        dq=consumers.get(q.output[0],[])
        require(len(dq)==1 and dq[0].op_type=='DequantizeLinear','Q output must have one audited DQ consumer')
        dq=dq[0]
        require(len(q.input)==len(dq.input)==3,'Explicit constant Q/DQ parameters required')
        require(all(a in initializers and b in initializers
                    and np.array_equal(numpy_helper.to_array(initializers[a]),numpy_helper.to_array(initializers[b]))
                    and initializers[a].data_type==initializers[b].data_type
                    for a,b in zip(q.input[1:],dq.input[1:])), 'Q and DQ scale/zero-point values differ')
        require(list(q.attribute)==list(dq.attribute),'Q/DQ attributes differ')
        pairs.append(dict(q=q.name,dq=dq.name,source=q.input[0],output=dq.output[0],
            quantized=q.output[0],group=qgroup(q.input[0]),weight=q.input[0] in initializers,
            consumers=[n.name for n in consumers.get(dq.output[0],[])],
            consumer_groups=sorted({qgroup(n.name) for n in consumers.get(dq.output[0],[])
                                    if re.match(r'/?model\.',n.name) and not n.name.startswith('/model.23/Concat')}),
            parameters=list(q.input[1:])+list(dq.input[1:])))
    require(sum(n.op_type=='DequantizeLinear' for n in model.graph.node)==len(pairs),'Unpaired DQ')
    return pairs


def bypass(model,names):
    """Remove selected full Q/DQ pairs; every other initializer is byte-identical."""
    import onnx
    pairs=pair_index(model)
    known={p['q'] for p in pairs}
    require(names<=known,'Unknown Q nodes requested')
    changed=[p for p in pairs if p['q'] in names]
    removed_nodes={p[k] for p in changed for k in ['q','dq']}
    removed_outputs={p[k] for p in changed for k in ['quantized','output']}
    mapping={p['output']:p['source'] for p in changed}
    require(not any(o.name in removed_outputs for o in model.graph.output),'Cannot bypass an externally exposed Q/DQ output')
    result=copy.deepcopy(model)
    nodes=[n for n in result.graph.node if n.name not in removed_nodes]
    rewired=[]
    for n in nodes:
        for index,old in enumerate(n.input):
            new=old
            while new in mapping:new=mapping[new]
            if new!=old:rewired.append(dict(consumer=n.name,input_index=index,before=old,after=new))
            n.input[index]=new
    del result.graph.node[:];result.graph.node.extend(nodes)
    vi=[v for v in result.graph.value_info if v.name not in removed_outputs]
    del result.graph.value_info[:];result.graph.value_info.extend(vi)
    used={i for n in result.graph.node for i in n.input}|{v.name for v in result.graph.output}
    initializers=[i for i in result.graph.initializer if i.name in used]
    del result.graph.initializer[:];result.graph.initializer.extend(initializers)
    before={i.name:i.SerializeToString() for i in model.graph.initializer}
    require(all(before[i.name]==i.SerializeToString() for i in result.graph.initializer),'A retained scale or weight changed')
    onnx.checker.check_model(result)
    return result,dict(removed_pairs=changed,rewired_inputs=rewired,
        retained_initializers_byte_identical=True,recalibrated=False,
        remaining_q_pairs=len(pairs)-len(changed))


def variants(args):
    import onnx
    require(sha256(args.model)==QDQ_SHA,'Frozen ModelOpt first candidate differs')
    model=onnx.load(str(args.model));pairs=pair_index(model)
    args.output.mkdir(parents=True,exist_ok=False)
    write_json(args.output/'pair_index.json',pairs)
    specs={'matched_high_precision':{p['q'] for p in pairs},
           'baseline_qdq':set()}
    specs.update({'restore_'+g:{p['q'] for p in pairs if p['group']==g} for g in COARSE})
    manifest={}
    for label,names in specs.items():
        derived,change=bypass(model,names)
        folder=args.output/label;folder.mkdir()
        onnx.save(derived,str(folder/'model.onnx'))
        identity=check_onnx(folder/'model.onnx')
        record=dict(label=label,parent_qdq_sha256=QDQ_SHA,identity=identity,**change,
                    caller_sha256=sha256(Path(__file__)),scope='Frozen-scale sensitivity intervention; not new calibration')
        write_json(folder/'intervention.json',record)
        manifest[label]=dict(path=str(folder),model_sha256=identity['onnx_sha256'],removed_pairs=len(names))
    require(sha256(args.model)==QDQ_SHA,'Accepted Q/DQ changed')
    write_json(args.output/'manifest.json',manifest)
    print(json.dumps({k:v['removed_pairs'] for k,v in manifest.items()}),flush=True)


def cuda_session(model,folder):
    import onnxruntime as ort
    require(ort.__version__=='1.24.4','ORT version differs')
    ort.preload_dlls(directory='')
    options=ort.SessionOptions()
    options.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.intra_op_num_threads=4;options.inter_op_num_threads=1
    options.enable_profiling=True;options.profile_file_prefix=str(folder/'ort_cuda_profile')
    session=ort.InferenceSession(str(model),sess_options=options,
        providers=['CUDAExecutionProvider','CPUExecutionProvider'])
    require('CUDAExecutionProvider' in session.get_providers(),'No CUDA EP')
    return session


def end_profile(session,output):
    profile=Path(session.end_profiling());ops=Counter()
    for event in json.loads(profile.read_text()):
        a=event.get('args',{})
        if a.get('provider'):ops[(a['provider'],a.get('op_name'))]+=1
    require(ops[('CUDAExecutionProvider','Conv')]>0,'No actual CUDA Conv execution')
    write_json(output/'cuda_execution.json',dict(profile_sha256=sha256(profile),
        operations=[dict(provider=k[0],op=k[1],events=v) for k,v in sorted(ops.items())],
        scope='Execution proof, not host speed or Jetson acceptance'))


def evaluate_model(args):
    import cv2
    import numpy as np
    import torch
    from evaluate_visdrone import preprocess,decode_prediction
    from score_visdrone_official import verify_toolkit,parse_predictions
    from visdrone_official_metrics import evaluate,parse_annotations,filter_ignored_regions
    from trt_quality import verify_sources
    torch.set_num_threads(4)
    project=Path(__file__).resolve().parents[1]
    job=json.loads(args.job.read_text())
    require(job['split']=='val' and job['image_count']==548,'Full frozen val job required')
    verify_sources(job['source_sha256'])
    identity=check_onnx(args.model)
    toolkit=verify_toolkit(args.assets/'code/VisDrone2018-DET-toolkit')
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'predictions').mkdir();(args.output/'raw').mkdir()
    run=dict(scope='full_val_host_sensitivity_screen_not_jetson_acceptance',image_count=548,
        model_sha256=identity['onnx_sha256'],job_sha256=sha256(args.job),toolkit=toolkit,
        source_sha256=job['source_sha256'],confidence=.001,nms_iou=.7,max_detections=8400,
        candidate_cap_hit_images=0,nonpositive_dimensions=0,nonpositive_above_confidence=0,
        caller_sha256=sha256(Path(__file__)),runtime='ORT CUDA EP; graph optimizations disabled',
        native_pt_reference_verified=False,matlab_parity_verified=False)
    write_json(args.output/'run.json',run)
    session=cuda_session(args.model,args.output)
    data=args.assets/'data/DET/VisDrone2019-DET-val';scored=[];rechecks=[]
    with (args.output/'images.jsonl').open('w') as stream:
        for index,record in enumerate(job['records']):
            image=data/'images'/record['image'];annotation=data/'annotations'/record['annotation']
            require(sha256(image)==record['image_sha256'] and sha256(annotation)==record['annotation_sha256'],'Val input changed')
            pixels=cv2.imread(str(image));require(pixels is not None and pixels.shape[:2]==(record['height'],record['width']),'Val decode differs')
            tensor,params=preprocess(pixels)
            raw=session.run(['output0'],{'images':tensor})[0]
            if index==0:end_profile(session,args.output)
            rawpath=args.output/'raw'/f'{index:04d}.npy';np.save(rawpath,raw,allow_pickle=False)
            dt,cap=decode_prediction(raw,record['width'],record['height'],params,.001,.7,8400)
            require(not cap,'Quality candidate cap reached')
            invalid=np.any(raw[:,2:4]<=0,axis=1)
            run['nonpositive_dimensions']+=int(invalid.sum())
            run['nonpositive_above_confidence']+=int((invalid & (raw[:,4:].max(axis=1)>.001)).sum())
            pred=args.output/'predictions'/record['annotation']
            np.savetxt(pred,np.column_stack((dt,np.full((len(dt),2),-1))),delimiter=',',fmt='%.9g')
            gt,dt,stats=filter_ignored_regions(parse_annotations(annotation),parse_predictions(pred),record['height'],record['width'])
            scored.append((gt,dt))
            row=dict(record,request_index=index,input_sha256=__import__('hashlib').sha256(tensor.tobytes()).hexdigest(),
                raw_sha256=sha256(rawpath),prediction_sha256=sha256(pred),ignore_filter=stats)
            stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush()
            rechecks.extend([(rawpath,row['raw_sha256']),(pred,row['prediction_sha256'])])
            if (index+1)%100==0 or index==0:print(f'{index+1}/548 host GPU val predictions',flush=True)
    metrics=evaluate(scored)
    require(all(sha256(p)==h for p,h in rechecks),'Prediction/raw changed during scoring')
    require(sha256(args.model)==identity['onnx_sha256'],'Candidate model changed')
    verify_sources(job['source_sha256'])
    write_json(args.output/'run.json',run);write_json(args.output/'metrics.json',metrics)
    (args.output/'HOST_SCREEN_COMPLETE.txt').write_text('PASS: full val CUDA screening; not Jetson Engine acceptance.\n')
    print(f'HOST_SCREEN_COMPLETE AP={metrics["AP"]*100:.6f}%',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('variants');p.add_argument('--model',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p=sub.add_parser('evaluate')
    for n in ['model','job','assets','output']:p.add_argument('--'+n,type=Path,required=True)
    args=parser.parse_args()
    (variants if args.command=='variants' else evaluate_model)(args)


if __name__=='__main__':main()
