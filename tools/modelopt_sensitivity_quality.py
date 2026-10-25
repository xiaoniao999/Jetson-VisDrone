#!/usr/bin/env python3
"""Quality-only adapter adding intervention evidence to the frozen export chain.

The native builder stays byte-frozen. Accepted trt_quality/score code is unchanged.
"""
import argparse
from pathlib import Path
import shutil

import trt_quality as tq
import visdrone_contract as contract
from modelopt_sensitivity_board import load_engine,require


def export_engine_loader(source,output):
    source=source.resolve();evidence=(output/'engine_evidence/engine.json').resolve()
    def loader(path):
        target=Path(path).resolve()
        if target==evidence:
            # Only the copy made by this export may receive the additional file.
            # The frozen builder loader checks its hash against engine.json.
            require(target.parent.is_dir(),'Copied Engine evidence directory missing')
            if not (target.parent/'intervention.json').exists():
                shutil.copyfile(source.parent/'intervention.json',target.parent/'intervention.json')
        return load_engine(target)
    return loader


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=Path,default=Path(__file__).resolve().parents[1])
    sub=p.add_subparsers(dest='command',required=True)
    x=sub.add_parser('export')
    for n in ['job','images','engine-record','runner','device-probe','output']:x.add_argument('--'+n,type=Path,required=True)
    x.add_argument('--limit',type=int);x.add_argument('--smoke-gate',type=Path)
    x.add_argument('--preprocess',choices=['cuda'],default='cuda')
    x=sub.add_parser('score')
    for n in ['export','assets','output']:x.add_argument('--'+n,type=Path,required=True)
    x.add_argument('--threads',type=int,default=4);x.add_argument('--toolkit',type=Path)
    a=p.parse_args();tq.PROJECT=a.project.resolve();contract.PROJECT=a.project.resolve()
    if a.command=='export':
        tq.load_engine_record=export_engine_loader(a.engine_record,a.output)
        output=tq.export(a);record=tq.read_json(output/'run.json')
        record['sensitivity_quality_adapter_sha256']=contract.sha256(Path(__file__))
        contract.write_json(output/'run.json',record)
    else:
        import score_trt_quality as scorer
        scorer.load_engine_record=load_engine;original=scorer.load_export
        def loader(path):
            require(tq.read_json(Path(path)/'run.json')['sensitivity_quality_adapter_sha256']==contract.sha256(Path(__file__)),
                    'Sensitivity quality-only adapter changed')
            return original(path)
        scorer.load_export=loader;scorer.score(a)


if __name__=='__main__':main()
