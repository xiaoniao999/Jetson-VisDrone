#!/usr/bin/env python3
"""Intermediate local/cumulative error on frozen ModelOpt Q/DQ boundaries.

Diagnostic val subset only; causal importance comes from separate intervention AP.
Extended graphs are instrumented, never used for deployment or timing acceptance.
"""
import argparse
import copy
import json
import math
from pathlib import Path

from visdrone_contract import sha256,write_json
from modelopt_quantization_analysis import pair_index,bypass,cuda_session,end_profile,QDQ_SHA,require


def selection(job,assets):
    import numpy as np
    from visdrone_official_metrics import parse_annotations
    rows=[]
    for index,r in enumerate(job['records']):
        gt=parse_annotations(assets/'data/DET/VisDrone2019-DET-val/annotations'/r['annotation'])
        ordinary=gt[(gt[:,4]==1)&(gt[:,5]>=1)&(gt[:,5]<=10)]
        rows.append(dict(index=index,count=len(ordinary),aspect=r['width']/r['height'],
                         categories=sorted(set(ordinary[:,5].astype(int).tolist()))))
    ordered=sorted(rows,key=lambda r:(r['count'],r['aspect'],r['index']))
    selected={ordered[int(i)]['index'] for i in np.linspace(0,len(ordered)-1,28).round().astype(int)}
    selected.update([min(rows,key=lambda r:r['aspect'])['index'],max(rows,key=lambda r:r['aspect'])['index']])
    # Cover all ten scored categories without using INT8 errors to choose inputs.
    for category in range(1,11):
        if not any(category in rows[i]['categories'] for i in selected):
            selected.add(next(r['index'] for r in ordered if category in r['categories']))
    for row in ordered:
        if len(selected)>=32:break
        selected.add(row['index'])
    require(len(selected)<=32,'Category/geometry constraints need more than 32 inputs')
    return [rows[i] for i in sorted(selected)]


def extend(model,names):
    import onnx
    result=copy.deepcopy(model)
    known={v.name:v for v in list(model.graph.value_info)+list(model.graph.input)+list(model.graph.output)}
    outputs={v.name for v in result.graph.output}
    for name in names:
        if name in outputs:continue
        require(name in known,'Missing tensor type for '+name)
        result.graph.output.append(copy.deepcopy(known[name]));outputs.add(name)
    onnx.checker.check_model(result)
    return result


def sums(a,b):
    import numpy as np
    a=a.astype(np.float64).ravel();b=b.astype(np.float64).ravel();d=b-a
    return [a.size,float(np.dot(a,a)),float(np.dot(b,b)),float(np.dot(a,b)),
            float(np.dot(d,d)),float(np.abs(d).sum()),float(np.abs(d).max(initial=0))]


def finish(v):
    n,power,other,dot,error,l1,maximum=v
    return dict(elements=int(n),rmse=math.sqrt(error/n),mae=l1/n,max_abs=maximum,
        normalized_rmse=math.sqrt(error/power) if power>0 else None,
        sqnr_db=10*math.log10(power/error) if power>0 and error>0 else None,
        cosine=dot/math.sqrt(power*other) if power>0 and other>0 else None,
        exact_zero_error=error==0)


def add(acc,v):
    for i in range(6):acc[i]+=v[i]
    acc[6]=max(acc[6],v[6])


def run(args):
    import cv2
    import numpy as np
    import onnx
    from onnx import numpy_helper
    from evaluate_visdrone import preprocess
    require(sha256(args.model)==QDQ_SHA,'Frozen Q/DQ identity differs')
    args.output.mkdir(parents=True,exist_ok=False)
    qmodel=onnx.load(str(args.model));allpairs=pair_index(qmodel)
    pairs=[p for p in allpairs if not p['weight']]
    hp,_=bypass(qmodel,{p['q'] for p in allpairs})
    sources=list(dict.fromkeys(p['source'] for p in pairs))
    post=[p['output'] for p in pairs]
    qnames=['output0',*sources,*post];hnames=['output0',*sources]
    qgraph=extend(qmodel,qnames);hgraph=extend(hp,hnames)
    onnx.save(qgraph,str(args.output/'qdq_extended.onnx'));onnx.save(hgraph,str(args.output/'high_precision_extended.onnx'))
    job=json.loads(args.job.read_text());selected=selection(job,args.assets)
    write_json(args.output/'selection.json',dict(rule='28 evenly spaced by GT ordinary-count, aspect extrema, category coverage, deterministic fill to32; no INT8-error-based selection',
        count=len(selected),records=[dict(job['records'][v['index']],selection_features=v) for v in selected]))
    initializers={i.name:numpy_helper.to_array(i) for i in qmodel.graph.initializer}
    (args.output/'qdq').mkdir();(args.output/'high_precision').mkdir()
    qs=cuda_session(args.output/'qdq_extended.onnx',args.output/'qdq')
    hs=cuda_session(args.output/'high_precision_extended.onnx',args.output/'high_precision')
    accum={p['q']:{name:[0.]*7 for name in ['local_quantization','cumulative_before_quantization','cumulative_after_quantization']} for p in pairs}
    outside={p['q']:[0,0] for p in pairs}
    for index,chosen in enumerate(selected):
        r=job['records'][chosen['index']];path=args.assets/'data/DET/VisDrone2019-DET-val/images'/r['image']
        require(sha256(path)==r['image_sha256'],'Diagnostic image changed')
        tensor,_=preprocess(cv2.imread(str(path)))
        qout=dict(zip(qnames,qs.run(qnames,{'images':tensor})))
        hout=dict(zip(hnames,hs.run(hnames,{'images':tensor})))
        if index==0:
            end_profile(qs,args.output/'qdq');end_profile(hs,args.output/'high_precision')
        for p in pairs:
            high=hout[p['source']];before=qout[p['source']];after=qout[p['output']]
            acc=accum[p['q']]
            add(acc['local_quantization'],sums(before,after))
            add(acc['cumulative_before_quantization'],sums(high,before))
            add(acc['cumulative_after_quantization'],sums(high,after))
            scale=initializers[p['parameters'][0]].astype(np.float32)
            require(scale.ndim==0,'Expected per-tensor activation scale')
            values=before.astype(np.float32)
            outside[p['q']][0]+=int(np.count_nonzero((values < -128*scale)|(values > 127*scale)))
            outside[p['q']][1]+=values.size
        del qout,hout
        print(f'{index+1}/{len(selected)} propagation inputs',flush=True)
    rows=[]
    for p in pairs:
        rows.append(dict(p,**{name:finish(v) for name,v in accum[p['q']].items()},
            outside_representable_real_range_fraction=outside[p['q']][0]/outside[p['q']][1]))
    write_json(args.output/'propagation.json',dict(status='diagnostic_trace_completed',input_count=len(selected),
        activation_boundaries=len(rows),rows=rows,caller_sha256=sha256(Path(__file__)),
        base_qdq_sha256=QDQ_SHA,scope='ORT CUDA instrumented graphs; not native TensorRT layer-output equivalence or timings',
        limitations=['Local error does not establish AP sensitivity; separate frozen-scale interventions supply causal comparisons',
            'Cumulative differences combine upstream quantization and FP16 execution effects',
            'Outside representable real range is not the exact rounded-code clipping rate',
            'Only32 diagnostic val images; complete548 val AP is evaluated separately; no test-dev used']))
    (args.output/'PROPAGATION_TRACE_COMPLETE.txt').write_text('Diagnostic trace complete; sensitivity/AP and native acceptance separate.\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['model','job','assets','output']:p.add_argument('--'+n,type=Path,required=True)
    run(p.parse_args())
