#!/usr/bin/env python3
"""Native Orin build and frozen quality-chain adapter for Q/DQ interventions.

This is a separate profile, not a relabelled accepted FP16 or original INT8 Engine.
Heavy ONNX/NMS packages are needed only for host scoring, not board collection.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess

import trt_quality as tq
import visdrone_contract as contract

PARENT='58a79be844e439b4a9529b4f20cb28f31126a6851b306d9373c7ed3c72a6dcba'
HALF='561dc85a3f279875dcf8751236ed4c09bebba2f6b5d860daa54961e7fc07870b'
CONTROL='modelopt_matched_fp16_control_fp32_io_no_tf32'
INTERVENTION='frozen_modelopt_qdq_intervention_fp16_fp32_io_no_tf32'


def require(value,message):
    if not value:raise ValueError(message)


def capture(command,path):
    with path.open('w') as stream:
        subprocess.run(list(map(str,command)),stdout=stream,stderr=subprocess.STDOUT,check=True)


def compute_formats(path):
    layers=tq.read_json(path)['Layers'];compute=[]
    for layer in layers:
        formats=[x.get('Format/Datatype','') for x in layer.get('Inputs',[])+layer.get('Outputs',[])]
        if re.search('conv|gemm|matmul',str(layer.get('LayerType')),re.I) and any(re.search(r'\bint8\b',f,re.I) for f in formats):
            compute.append(dict(name=layer['Name'],type=layer['LayerType'],formats=formats))
    return compute


def load_engine(path):
    root=path.resolve().parent;record=tq.read_json(path)
    require((root/'ENGINE_COMPLETE.txt').is_file(),'Native intervention build incomplete')
    require(record['build_profile'] in [CONTROL,INTERVENTION] and record['tf32_enabled'] is False,'Wrong intervention profile')
    require(record['builder_caller_sha256']==contract.sha256(Path(__file__)),'Sensitivity builder caller changed')
    require(set(record['evidence_sha256'])=={'command.json','build.log','layers.json','intervention.json'},'Missing intervention evidence')
    for name,digest in record['evidence_sha256'].items():
        require(contract.sha256(root/name)==digest,'Intervention build evidence changed: '+name)
    intervention=tq.read_json(root/'intervention.json')
    require(intervention['parent_qdq_sha256']==PARENT and intervention['recalibrated'] is False
            and intervention['retained_initializers_byte_identical'] is True,'Invalid frozen-scale lineage')
    require(intervention['identity']['onnx_sha256']==record['onnx_sha256'],'Intervention model identity differs')
    require((record['build_profile']==CONTROL)==(intervention['remaining_q_pairs']==0),'Control/candidate precision label differs')
    actual_compute=compute_formats(root/'layers.json')
    require(actual_compute==record['inspector_int8_compute_layers'],'Inspector compute-format evidence differs')
    if record['build_profile']==CONTROL:require(not actual_compute,'Control contains INT8 compute')
    require(record['command']==tq.read_json(root/'command.json'),'Command evidence differs')
    require(all(f in record['command'] for f in ['--stronglyTyped','--noTF32','--skipInference','--memPoolSize=workspace:2048M']),
            'Unexpected native build conditions')
    require(not any(f in record['command'] for f in ['--int8','--fp16','--best']),'Implicit precision flags are not allowed')
    if record['build_profile']==INTERVENTION:
        require(record['inspector_int8_compute_layers'],'No remaining INT8 compute format')
    return root,record


def build(args):
    change=tq.read_json(args.variant/'intervention.json')
    require(change['parent_qdq_sha256']==PARENT and change['recalibrated'] is False,'Not frozen ModelOpt scale ablation')
    require(change['identity']['onnx_sha256']==contract.sha256(args.variant/'model.onnx'),'Intervention ONNX changed')
    sources=tq.read_json(args.sources);tq.verify_sources(sources)
    half=args.project/'outputs/trt_fp16_20261019/engine/model.engine'
    require(contract.sha256(half)==HALF,'Accepted FP16 changed')
    args.output.mkdir(parents=True,exist_ok=False)
    device=json.loads(subprocess.check_output([str(args.project/'build-jetson/cuda_device_info')],text=True))
    require(device['name']=='Orin' and device['cuda_architecture']=='87','Target Orin required')
    command=['/usr/bin/trtexec','--onnx='+str((args.variant/'model.onnx').resolve()),
        '--saveEngine='+str((args.output/'model.engine').resolve()),'--stronglyTyped','--noTF32',
        '--skipInference','--profilingVerbosity=detailed','--exportLayerInfo='+str((args.output/'layers.json').resolve()),
        '--memPoolSize=workspace:2048M']
    contract.write_json(args.output/'command.json',command)
    contract.write_json(args.output/'intervention.json',change)
    capture(command,args.output/'build.log')
    compute=compute_formats(args.output/'layers.json')
    profile=CONTROL if change['remaining_q_pairs']==0 else INTERVENTION
    if profile==CONTROL:require(not compute,'High precision control unexpectedly uses INT8 compute')
    else:require(compute,'Mixed candidate has no INT8 compute format')
    record=dict(status='native_sensitivity_engine_built_quality_performance_pending',engine_file='model.engine',
        build_profile=profile,tf32_enabled=False,engine_sha256=contract.sha256(args.output/'model.engine'),
        onnx_sha256=change['identity']['onnx_sha256'],parent_qdq_sha256=PARENT,
        builder_caller_sha256=contract.sha256(Path(__file__)),source_sha256=sources,device=device,
        command=command,inspector_int8_compute_layers=compute,intervention_label=change['label'],
        reference_fp16_sha256=HALF,quality_accepted=False,performance_measured=False,
        evidence_sha256={n:contract.sha256(args.output/n) for n in ['command.json','build.log','layers.json','intervention.json']})
    tq.verify_sources(sources);require(contract.sha256(half)==HALF,'Accepted FP16 changed during build')
    require(contract.sha256(args.variant/'model.onnx')==change['identity']['onnx_sha256'],'Intervention ONNX changed during build')
    contract.write_json(args.output/'engine.json',record)
    (args.output/'ENGINE_COMPLETE.txt').write_text('PASS: Orin intervention build only; quality and performance not implied.\n')
    load_engine(args.output/'engine.json')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path,default=Path(__file__).resolve().parents[1])
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('build')
    for n in ['variant','sources','output']:p.add_argument('--'+n,type=Path,required=True)
    p=sub.add_parser('job')
    for n in ['reference-job','variant','output']:p.add_argument('--'+n,type=Path,required=True)
    p=sub.add_parser('export')
    for n in ['job','images','engine-record','runner','device-probe','output']:p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--limit',type=int);p.add_argument('--smoke-gate',type=Path)
    p.add_argument('--preprocess',choices=['cuda'],default='cuda')
    p=sub.add_parser('score')
    for n in ['export','assets','output']:p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--threads',type=int,default=4);p.add_argument('--toolkit',type=Path)
    args=parser.parse_args();contract.PROJECT=args.project.resolve();tq.PROJECT=args.project.resolve()
    if args.command=='build':build(args)
    elif args.command=='job':
        change=tq.read_json(args.variant/'intervention.json')
        require(change['parent_qdq_sha256']==PARENT,'Intervention lineage differs')
        require(contract.sha256(args.variant/'model.onnx')==change['identity']['onnx_sha256'],'Intervention model changed')
        job=tq.validate_job(args.reference_job);tq.verify_sources(job['source_sha256'])
        job['model_contract']=change['identity'];job['sensitivity_intervention_sha256']=contract.sha256(args.variant/'intervention.json')
        args.output.mkdir(parents=True,exist_ok=False);contract.write_json(args.output/'job.json',job)
        tq.validate_job(args.output/'job.json')
    elif args.command=='export':
        tq.load_engine_record=load_engine
        output=tq.export(args);run=tq.read_json(output/'run.json')
        run['sensitivity_adapter_sha256']=contract.sha256(Path(__file__))
        contract.write_json(output/'run.json',run)
    else:
        import score_trt_quality as scorer
        scorer.load_engine_record=load_engine;original=scorer.load_export
        def verified_load(path):
            require(tq.read_json(Path(path)/'run.json')['sensitivity_adapter_sha256']==contract.sha256(Path(__file__)),
                    'Sensitivity quality adapter differs')
            return original(path)
        scorer.load_export=verified_load;scorer.score(args)


if __name__=='__main__':main()
