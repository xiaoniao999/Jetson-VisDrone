#!/usr/bin/env python3
"""One bit-copy graph rule applied at four already qualified C48 boundaries.

Reuse the unchanged copy library. No quantizer, native arithmetic or learned
value is replaced. This is a four-site graph candidate, not four new kernels.
"""
from copy import deepcopy
from collections import Counter
import onnx
from onnx import helper, TensorProto

SITES = tuple(f'/model.2/m.{a}/m/m.{b}/cv2/conv/Conv_output_0'
              for a, b in [(0, 0), (0, 1), (1, 0), (1, 1)])
PLUGIN = 'VisDroneFP16LayoutCopy'


def rewrite(parent):
    model = deepcopy(parent)
    before = {n.name: n.SerializeToString() for n in parent.graph.node}
    if len(before) != len(parent.graph.node):
        raise ValueError('Duplicate original node names')
    infos = {v.name: v for v in [*parent.graph.input, *parent.graph.output,
                                *parent.graph.value_info]}
    inserts, changes = {}, {}
    for site in SITES:
        tt = infos[site].type.tensor_type
        if tt.elem_type != TensorProto.FLOAT16 or [d.dim_value for d in tt.shape.dim] != [4, 48, 160, 160]:
            raise ValueError('Wrong FP16 C48 shape: ' + site)
        producer = [n for n in model.graph.node if site in n.output]
        if len(producer) != 1 or producer[0].op_type != 'Conv' or producer[0].name != site.removesuffix('_output_0'):
            raise ValueError('Wrong producer: ' + site)
        stem = site.split('/conv/')[0]
        consumers = [n for n in model.graph.node if site in n.input]
        expected = [stem + '/act/Sigmoid', stem + '/act/Mul']
        if [n.name for n in consumers] != expected or any(list(n.input).count(site) != 1 for n in consumers):
            raise ValueError('Wrong consumer edges: ' + site)
        tag = site.split('/')[2].replace('.', '') + site.split('/')[4].replace('.', '')
        output, name = 'fp16_layout_' + tag + '_cv2_hwc8', 'FP16Layout' + tag.upper() + 'CopyPlugin'
        if name in before or output in infos:
            raise ValueError('Candidate name collision')
        inserts[producer[0].name] = helper.make_node(
            PLUGIN, [site], [output], name=name, domain='jetson_visdrone',
            plugin_version='1', plugin_namespace='JetsonVisDrone', tile=32)
        for node in consumers:
            for i, value in enumerate(node.input):
                if value == site:
                    node.input[i] = output
            changes[node.name] = (site, output)
        model.graph.value_info.append(helper.make_tensor_value_info(output, TensorProto.FLOAT16, [4, 48, 160, 160]))
    nodes = []
    for node in model.graph.node:
        nodes.append(node)
        if node.name in inserts:
            nodes.append(inserts[node.name])
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    if not any(x.domain == 'jetson_visdrone' for x in model.opset_import):
        model.opset_import.append(helper.make_opsetid('jetson_visdrone', 1))
    # Reconstruct each changed original node by undoing only its intended edge.
    for node in model.graph.node:
        if node.name not in before:
            if node.name not in {x.name for x in inserts.values()}:
                raise ValueError('Unexpected added node')
            continue
        restored = deepcopy(node)
        if node.name in changes:
            original, output = changes[node.name]
            for i, value in enumerate(restored.input):
                if value == output:
                    restored.input[i] = original
        if restored.SerializeToString() != before[node.name]:
            raise ValueError('Unexpected original-node change: ' + node.name)
    for attr in ['initializer', 'input', 'output']:
        if [v.SerializeToString() for v in getattr(parent.graph, attr)] != [v.SerializeToString() for v in getattr(model.graph, attr)]:
            raise ValueError('Original ' + attr + ' changed')
    counts = Counter(n.op_type for n in model.graph.node)
    old_counts = Counter(n.op_type for n in parent.graph.node)
    if counts != old_counts + Counter({PLUGIN: 4}) or len(changes) != 8:
        raise ValueError('Wrong graph delta')
    onnx.checker.check_model(model)
    return model


def read_single_batch_mapping(path):
    """Map kernels through their launch API and innermost same-thread NVTX.

    GPU execution can be asynchronous with the host NVTX range. Match the
    launch API, not GPU timestamps; reject ambiguous correlations or domains.
    """
    import sqlite3
    from pathlib import Path
    db = sqlite3.connect('file:' + str(Path(path).resolve()) + '?mode=ro', uri=True)
    db.row_factory = sqlite3.Row
    try:
        strings = {x['id']: x['value'] for x in db.execute('SELECT * FROM StringIds')}
        ranges = [dict(x) for x in db.execute('SELECT * FROM NVTX_EVENTS') if x['end'] is not None]
        for x in ranges:
            x['name'] = x['text'] if x['text'] is not None else strings.get(x['textId'], '')
        formal = [x for x in ranges if x['name'] == 'ConcatDiagnostic']
        if len(formal) != 1:
            raise ValueError('Expected exactly one formal batch NVTX range')
        formal = formal[0]
        api = [dict(x) for x in db.execute('SELECT * FROM CUPTI_ACTIVITY_KIND_RUNTIME')]
        records = []
        for kernel in db.execute('SELECT * FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start'):
            launches = [x for x in api if x['correlationId'] == kernel['correlationId']]
            if len(launches) != 1:
                raise ValueError('Ambiguous kernel launch correlation')
            launch = launches[0]
            if not (formal['start'] <= launch['start'] and launch['end'] <= formal['end'] and formal['globalTid'] == launch['globalTid']):
                raise ValueError('Kernel outside the sole formal batch')
            layers = [x for x in ranges if x['globalTid'] == launch['globalTid'] and x['start'] <= launch['start'] and launch['end'] <= x['end'] and x['name'] != 'ConcatDiagnostic']
            if not layers:
                raise ValueError('Missing launch layer NVTX')
            layer = min(layers, key=lambda x: x['end'] - x['start'])
            records.append(dict(layer=layer['name'], kernel_name=strings[kernel['demangledName']],
                                correlation_id=kernel['correlationId'],
                                grid=[kernel['gridX'], kernel['gridY'], kernel['gridZ']],
                                block=[kernel['blockX'], kernel['blockY'], kernel['blockZ']],
                                registers_per_thread=kernel['registersPerThread'],
                                static_shared_bytes=kernel['staticSharedMemory'],
                                dynamic_shared_bytes=kernel['dynamicSharedMemory'],
                                local_bytes_per_thread=kernel['localMemoryPerThread']))
        if not records:
            raise ValueError('Empty kernel mapping')
        return records
    finally:
        db.close()
