#!/usr/bin/env python3
"""Reproduce a published frozen-scale candidate; never recalibrate or infer."""
import argparse
import json
from pathlib import Path
import onnx
from modelopt_quantization_analysis import bypass, pair_index, QDQ_SHA, require
from visdrone_contract import check_onnx, sha256, write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['study','parent','output']: p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--label',required=True); a=p.parse_args()
    study=json.loads(a.study.read_text()); record=study['native_full_val'][a.label]
    require(sha256(a.parent)==study['parent_modelopt_qdq_sha256']==QDQ_SHA,'Parent ModelOpt model differs')
    model=onnx.load(str(a.parent)); pairs=pair_index(model)
    index={(r['source'],r['weight']):r for r in pairs}
    selected=set()
    for r in record['restored_pairs']:
        pair=index[(r['source'],r['weight'])]
        require(pair['consumers']==r['consumers'],'Consumer mapping differs')
        selected.add(pair['q'])
    result,change=bypass(model,selected)
    a.output.mkdir(parents=True,exist_ok=False)
    onnx.save(result,str(a.output/'model.onnx'))
    require(sha256(a.output/'model.onnx')==record['onnx_sha256'],'Published ONNX reproduction differs')
    require(sha256(a.parent)==QDQ_SHA,'Parent changed during replay')
    write_json(a.output/'intervention.json',dict(label=a.label,parent_qdq_sha256=QDQ_SHA,
        identity=check_onnx(a.output/'model.onnx'),**change,caller_sha256=sha256(Path(__file__)),
        replay_source_sha256=sha256(a.study),scope='Exact published precision-position replay; no calibration/inference'))
    print('PASS: published ONNX reproduced byte-for-byte; no inference or acceptance implied.')


if __name__=='__main__':main()
