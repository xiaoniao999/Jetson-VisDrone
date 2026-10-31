#!/usr/bin/env python3
"""Bind one fixed-address Plugin version to the already qualified residual graph."""
from pathlib import Path
import argparse
import hashlib
import json
import onnx
from onnx import helper

PARENT_SHA='bd715c4774abd0266eeb045e6662325711448af483bc94ee55c401de1521def0'
PLUGIN='VisDroneResidualQuantize'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def upgrade(model):
    """Change only the selected Plugin ABI selector, never its math or scales."""
    candidates=[n for n in model.graph.node if n.op_type==PLUGIN]
    if len(candidates)!=1:
        raise ValueError('Expected exactly one residual Plugin')
    plugin=candidates[0]
    attrs={a.name:a for a in plugin.attribute}
    if attrs['plugin_namespace'].s!=b'JetsonVisDrone' or attrs['plugin_version'].s!=b'2':
        raise ValueError('Unexpected Plugin namespace/version')
    attrs['plugin_version'].CopyFrom(helper.make_attribute('plugin_version','3'))
    onnx.checker.check_model(model)
    return model


def derive(parent,output):
    if sha(parent)!=PARENT_SHA:
        raise ValueError('Wrong qualified parent graph')
    if output.exists():
        raise FileExistsError(output)
    model=upgrade(onnx.load(str(parent)))
    output.parent.mkdir(parents=True,exist_ok=True)
    onnx.save(model,str(output))
    return dict(parent_sha256=sha(parent),candidate_sha256=sha(output),
        sole_graph_change='Plugin version2 ->3 selects fixed-address code; scales/weights/topology/I/O unchanged.',
        supported_local_shape='N1..4,C48,H160,W160,CHW32 physicalC64',
        effective_MACs_unchanged=True,added_zero_MACs=0)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parent',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--fixture-parent',type=Path,required=True)
    p.add_argument('--fixture-output',type=Path,required=True)
    a=p.parse_args()
    result=derive(a.parent,a.output)
    if a.fixture_output.exists(): raise FileExistsError(a.fixture_output)
    onnx.save(upgrade(onnx.load(str(a.fixture_parent))),str(a.fixture_output))
    (a.output.parent/'derivation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
