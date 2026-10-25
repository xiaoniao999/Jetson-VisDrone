#!/usr/bin/env python3
"""Reuse the frozen quality export/NMS/metrics with a separately validated Q/DQ profile.

Accepted tools remain unchanged. Only the Engine-record loader is replaced for this
process; it accepts this explicit INT8 profile, never relabels it as FP16, and retains
the existing job, source, input, raw-output, smoke-gate and metric checks.
"""
import argparse
from pathlib import Path
import re

import trt_quality as tq
import visdrone_contract as contract
import modelopt_int8_board as board_caller
from modelopt_int8_board import verify_package


PROFILE = 'explicit_int8_qdq_modelopt_fp16_fp32_io_no_tf32'


def load_qdq_engine(path):
    root = Path(path).resolve().parent
    record = tq.read_json(path)
    tq.require((root/'ENGINE_COMPLETE.txt').is_file() and record['engine_file']=='model.engine',
               'Completed native Q/DQ build required')
    tq.require(record['build_profile']==PROFILE and record['tf32_enabled'] is False,
               'Not the controlled ModelOpt Q/DQ profile')
    tq.require(record['onnx_sha256']==record['qdq_onnx_sha256'], 'Q/DQ source identity differs')
    tq.require(record['builder_caller_sha256']==contract.sha256(Path(board_caller.__file__)),
               'ModelOpt builder caller differs')
    tq.require(set(record['evidence_sha256'])=={'command.json','build.log','layers.json'},
               'Missing Q/DQ build evidence')
    for name,digest in record['evidence_sha256'].items():
        tq.require(contract.sha256(root/name)==digest, 'Build evidence changed: '+name)
    command=record['command']
    tq.require(command==tq.read_json(root/'command.json'), 'Build command changed')
    tq.require(all(x in command for x in ['--stronglyTyped','--noTF32','--profilingVerbosity=detailed']),
               'Q/DQ strong typing or precision flags missing')
    tq.require(not any(x in command for x in ['--fp16','--int8','--best','--bf16','--fp8']),
               'Unexpected implicit precision flags')
    info=tq.layer_summary(root/'layers.json')
    tq.require(any(re.search(r'\bint8\b', fmt, re.I) for fmt in info['tensor_format_occurrences']),
               'No Inspector INT8 evidence')
    tq.require(record['inspector_int8_compute_layers'], 'No INT8 compute-format evidence')
    return root,record


def compare(args):
    from compare_visdrone_quality import load_quality, KEYS
    reference,rr,rs,rm,ri=load_quality(args.reference)
    candidate,cr,cs,cm,ci=load_quality(args.candidate)
    inspection,config=verify_package(args.package)
    tq.require(rr['split']==cr['split'] and ri==ci,'Image/GT identity differs')
    for key in ['head','confidence','nms_iou','max_detections']:
        tq.require(rs[key]==cs[key],'Postprocessing differs: '+key)
    rc,cc=dict(rs['contract']),dict(cs['contract'])
    ref_onnx=rc.pop('onnx_sha256');quant_onnx=cc.pop('onnx_sha256')
    tq.require(rc==cc and config['base_onnx_sha256']==ref_onnx
               and inspection['identity']['onnx_sha256']==quant_onnx,'Q/DQ model lineage or interface differs')
    tq.require(rr['engine']['build_profile']=='fp16_mixed_fp32_io_no_tf32'
               and cr['engine']['build_profile']==PROFILE,'Wrong reference/candidate profile')
    tq.require(rr['source_sha256']==cr['source_sha256'],'Accepted scoring/runtime source differs')
    tq.require(rm['class_occurrence_counts']==cm['class_occurrence_counts']
               and rm['class_weights']==cm['class_weights'],'Official aggregation weights differ')
    delta={k:(cm[k]-rm[k])*100 for k in KEYS}
    per_class={k:dict(name=rm['per_class'][k]['name'],**{metric:
        (cm['per_class'][k][metric]-rm['per_class'][k][metric])*100 for metric in KEYS}) for k in rm['per_class']}
    violations=[]
    for key,limit in [('AP',.5),('AP50',1.)]:
        if delta[key] < -limit:violations.append(dict(metric=key,delta_pp=delta[key],maximum_drop_pp=limit))
    for category,row in per_class.items():
        if row['AP'] < -2.:violations.append(dict(category=category,name=row['name'],metric='AP',
                                                  delta_pp=row['AP'],maximum_drop_pp=2.))
    result=dict(status='review_required' if violations else 'pass',scope='full_split',split=rr['split'],
        image_count=rm['image_count'],protocol=rm['protocol'],matlab_parity_verified=False,
        reference={k:rm[k] for k in KEYS},candidate={k:cm[k] for k in KEYS},
        candidate_minus_reference_pp=delta,per_class_delta_pp=per_class,violations=violations,
        targets=dict(AP_max_drop_pp=.5,AP50_max_drop_pp=1.,per_class_AP_max_drop_pp=2.),
        threshold_origin='Project first-version targets explained before user confirmed this step; not official thresholds',
        engine_sha256=dict(fp16=rr['engine']['engine_sha256'],int8=cr['engine']['engine_sha256']),
        evidence_sha256={label:{n:contract.sha256(p/n) for n in ['run.json','metrics.json','images.jsonl']}
                         for label,p in [('reference',reference),('candidate',candidate)]})
    args.output.mkdir(parents=True,exist_ok=False)
    contract.write_json(args.output/'comparison.json',result)
    lines=[f'ModelOpt INT8 versus FP16: {rr["split"]}',f'Status: {result["status"]}',
           'Changes below are percentage points; quality only, not a speed result.',
           '| Metric | FP16 % | INT8 % | Delta pp |','|---|---:|---:|---:|']
    lines += [f'| {k} | {rm[k]*100:.6f} | {cm[k]*100:.6f} | {delta[k]:+.6f} |' for k in KEYS]
    lines += ['', '| Class | AP delta pp | AP50 delta pp |','|---|---:|---:|']
    lines += [f'| {r["name"]} | {r["AP"]:+.6f} | {r["AP50"]:+.6f} |' for r in per_class.values()]
    (args.output/'report.md').write_text('\n'.join(lines)+'\n')
    print(f'{result["status"]}: {args.output}',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path, default=Path(__file__).resolve().parents[1])
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('job')
    p.add_argument('--reference-job',type=Path,required=True)
    p.add_argument('--package',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p=sub.add_parser('export')
    p.add_argument('--job',type=Path,required=True)
    p.add_argument('--images',type=Path,required=True)
    p.add_argument('--engine-record',type=Path,required=True)
    p.add_argument('--runner',type=Path,required=True)
    p.add_argument('--device-probe',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--limit',type=int)
    p.add_argument('--smoke-gate',type=Path)
    p.add_argument('--preprocess',choices=['cuda'],default='cuda')
    p=sub.add_parser('score')
    p.add_argument('--export',type=Path,required=True)
    p.add_argument('--assets',type=Path,default=contract.default_assets())
    p.add_argument('--toolkit',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--threads',type=int,default=4)
    p=sub.add_parser('compare')
    for name in ['reference','candidate','package','output']:p.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    contract.PROJECT=args.project.resolve()
    tq.PROJECT=args.project.resolve()
    if args.command=='job':
        inspection,_=verify_package(args.package)
        job=tq.validate_job(args.reference_job)
        tq.verify_sources(job['source_sha256'])
        job['reference_fp32_onnx_sha256']=job['model_contract']['onnx_sha256']
        job['model_contract']['onnx_sha256']=inspection['identity']['onnx_sha256']
        job['modelopt_configuration_sha256']=contract.sha256(args.package/'configuration.json')
        args.output.mkdir(parents=True,exist_ok=False)
        contract.write_json(args.output/'job.json',job)
        tq.validate_job(args.output/'job.json')
    elif args.command=='export':
        tq.load_engine_record=load_qdq_engine
        output=tq.export(args)
        run=tq.read_json(output/'run.json')
        run['modelopt_quality_adapter_sha256']=contract.sha256(Path(__file__))
        contract.write_json(output/'run.json',run)
    elif args.command=='score':
        import score_trt_quality as scorer
        scorer.load_engine_record=load_qdq_engine
        original_load=scorer.load_export
        def verified_load(path):
            tq.require(tq.read_json(Path(path)/'run.json').get('modelopt_quality_adapter_sha256')
                       ==contract.sha256(Path(__file__)), 'Export quality adapter differs')
            return original_load(path)
        scorer.load_export=verified_load
        scorer.score(args)
    else:
        compare(args)


if __name__=='__main__':
    main()
