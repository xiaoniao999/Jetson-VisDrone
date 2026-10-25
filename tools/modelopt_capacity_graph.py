#!/usr/bin/env python3
"""Fixed-batch copies of the accepted graph; no recalibration or precision edits."""
import argparse
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path

PARENTS = {
    'fresh_fp16': ('models/visdrone-yolo26x.onnx', '0fa60b36521d04ca65b6647dcb12c760f0eb0656dd8f891f41ef9cc458122847'),
    'A': ('outputs/modelopt_conditional_20261023_v1/variants/noncompute_neck_19/model.onnx', '00d7b8d91dc9a79642120d6155adb53492167b617c6127601a5f255a493e561f'),
    'B': ('outputs/modelopt_conditional_20261023_v1/variants/noncompute_neck_19_outer_weight_closure/model.onnx', '0e31ccaa8132c345feed3a4379f174d8c3e9aa990541437873b9c1a67c3bb2e0'),
}

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        while block := f.read(1024*1024): h.update(block)
    return h.hexdigest()

def require(condition, message):
    if not condition: raise ValueError(message)

def derive_batch(model, batch):
    """Change only dedicated Reshape shape constants and IO batch annotations.

    Refuse shared constants, shape arithmetic or ambiguous reshapes. This is a
    deliberately narrow adapter, not an arbitrary ONNX batch converter.
    """
    import numpy as np
    import onnx
    from onnx import numpy_helper as nh
    require(batch in [1,2,4], 'Supported fixed batches: 1,2,4')
    require(len(model.graph.input)==len(model.graph.output)==1, 'One input/output required')
    require(model.graph.input[0].name=='images' and model.graph.output[0].name=='output0', 'IO names changed')
    require([d.dim_value for d in model.graph.input[0].type.tensor_type.shape.dim]==[1,3,640,640], 'Parent input differs')
    require([d.dim_value for d in model.graph.output[0].type.tensor_type.shape.dim]==[1,15,8400], 'Parent output differs')
    result=copy.deepcopy(model)
    if batch==1: return result, dict(batch=1, changed_constants=[], intermediate_annotations_reinferred=False)
    producers={o:n for n in result.graph.node for o in n.output}
    users={}
    for n in result.graph.node:
        for x in n.input: users.setdefault(x,[]).append(n)
    inferred=onnx.shape_inference.infer_shapes(model)
    shapes={v.name:[d.dim_value for d in v.type.tensor_type.shape.dim]
            for v in [*inferred.graph.input,*inferred.graph.value_info,*inferred.graph.output]}
    changed=[]
    for node in result.graph.node:
        if node.op_type!='Reshape': continue
        source=producers.get(node.input[1])
        require(source is not None and source.op_type=='Constant', 'Nonconstant reshape requires explicit review: '+node.name)
        attrs=[a for a in source.attribute if a.name=='value']
        require(len(attrs)==1 and len(users[node.input[1]])==1, 'Shared/ambiguous shape constant: '+node.name)
        shape=nh.to_array(attrs[0].t)
        require(shape.ndim==1 and shape.dtype==np.int64 and len(shape)>=3 and shape[0]==1,
                'Unsupported reshape target: '+node.name)
        require(shapes.get(node.input[0], [0])[0]==1 and shapes.get(node.output[0], [0])[0]==1,
                'Reshape does not preserve leading batch: '+node.name)
        before=shape.copy(); after=shape.copy();after[0]=batch
        attrs[0].t.CopyFrom(nh.from_array(after, attrs[0].t.name))
        changed.append(dict(reshape=node.name,constant=source.name,before=before.tolist(),after=after.tolist()))
    require(len(changed)==15, 'Expected the fifteen audited batch-preserving reshapes')
    for v in [*result.graph.input,*result.graph.output]: v.type.tensor_type.shape.dim[0].dim_value=batch
    del result.graph.value_info[:]
    result=onnx.shape_inference.infer_shapes(result)
    onnx.checker.check_model(result)
    initial_before={i.name:i.SerializeToString() for i in model.graph.initializer}
    require(initial_before=={i.name:i.SerializeToString() for i in result.graph.initializer}, 'Weight/scale initializer changed')
    allowed={r['constant'] for r in changed}
    require(len({n.name for n in model.graph.node})==len(model.graph.node), 'Duplicate node names')
    before_nodes={n.name:n.SerializeToString() for n in model.graph.node}
    require(len(result.graph.node)==len(model.graph.node), 'Node count changed')
    for n in result.graph.node:
        require(n.name in allowed or n.SerializeToString()==before_nodes[n.name], 'Unexpected computation change: '+n.name)
    require([d.dim_value for d in result.graph.output[0].type.tensor_type.shape.dim]==[batch,15,8400], 'Derived output shape differs')
    return result, dict(batch=batch, changed_constants=changed, intermediate_annotations_reinferred=True,
        initializers_byte_identical=True, unchanged_computation_nodes=len(model.graph.node)-len(allowed),
        qdq_nodes_byte_identical=True, precision_positions_changed=False, recalibrated=False)

def prepare(project, output):
    import onnx
    output.mkdir(parents=True,exist_ok=False)
    manifest={}
    for label,(name,digest) in PARENTS.items():
        parent=project/name;require(sha(parent)==digest, 'Accepted parent changed: '+label)
        model=onnx.load(str(parent)); manifest[label]={}
        for batch in [1,2,4]:
            directory=output/label/f'batch{batch}';directory.mkdir(parents=True)
            changed,record=derive_batch(model,batch)
            target=directory/'model.onnx'
            if batch==1: target.write_bytes(parent.read_bytes())
            else: onnx.save(changed,str(target))
            record.update(label=label,parent_path=str(parent),parent_sha256=digest,onnx_sha256=sha(target),
                node_types=dict(Counter(n.op_type for n in changed.graph.node)),
                input_shape=[batch,3,640,640],output_shape=[batch,15,8400],
                caller_sha256=sha(Path(__file__)),quality_accepted=False,performance_measured=False)
            (directory/'batch_derivation.json').write_text(json.dumps(record,indent=2)+'\n')
            manifest[label][str(batch)]=dict(path=str(target),sha256=record['onnx_sha256'],derivation_sha256=sha(directory/'batch_derivation.json'))
        require(sha(parent)==digest, 'Parent modified during batch preparation')
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Nine graph copies prepared; weights/scales/QDQ unchanged; no quality or performance acceptance.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();prepare(a.project.resolve(),a.output.resolve())
