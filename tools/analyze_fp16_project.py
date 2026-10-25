#!/usr/bin/env python3
"""Offline model analysis and measured FP16 baseline reconstruction; never builds an engine."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_SHA = '0292dfafe94d08ba9db9cecbef482f1c0dc156e1575284cd2ba6f28547723936'
EXPERIMENT = ROOT / 'outputs/pipeline_20261019_abcd'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def write_csv(path, rows):
    require(bool(rows), f'No rows for {path}')
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
                             for k, v in row.items()})


def verify_manifest(root):
    manifest = read_json(root / 'artifact_sha256.json')
    require(bool(manifest), 'Empty measured artifact manifest')
    for relative, expected in manifest.items():
        path = (root / relative).resolve()
        require(path.is_relative_to(root.resolve()), 'Manifest path escapes experiment')
        require(sha256(path) == expected, f'Historical artifact changed: {relative}')
    return dict(path=str(root / 'artifact_sha256.json'), sha256=sha256(root / 'artifact_sha256.json'),
                verified_files=len(manifest))


def shape_tree(value):
    if hasattr(value, 'shape'):
        return list(value.shape)
    if isinstance(value, dict):
        return {k: shape_tree(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [shape_tree(v) for v in value]
    return str(type(value).__name__)


def tensors_in(value):
    if hasattr(value, 'numel'):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from tensors_in(v)
    elif isinstance(value, (tuple, list)):
        for v in value:
            yield from tensors_in(v)


def count_model(model, x):
    import torch
    from torch.utils.flop_counter import FlopCounterMode
    traced = {}
    handles = []
    # Top-level module tensors and Attention tensors; no tensors retained by hooks.
    def hook(name):
        def record(module, args, output):
            unique = {id(t): t for t in tensors_in(output)}
            traced[name] = dict(input=shape_tree(args), output=shape_tree(output),
                output_unique_tensor_bytes=sum(t.numel() * t.element_size() for t in unique.values()))
        return record
    with torch.no_grad():
        model(x)  # materialize Detect shape caches before the counted forward
        for name, module in model.named_modules():
            if re.fullmatch(r'model\.\d+', name) or type(module).__name__ == 'Attention':
                handles.append(module.register_forward_hook(hook(name)))
        try:
            with FlopCounterMode(display=False) as counter:
                result = model(x)
        finally:
            for handle in handles:
                handle.remove()
    counts = counter.get_flop_counts()
    prefix = type(model).__name__
    modules = []
    for name, module in model.named_modules():
        key = prefix + ('.' + name if name else '')
        values = counts.get(key, {})
        modules.append(dict(name=name or '(model)', type=type(module).__name__,
            parameters=sum(p.numel() for p in module.parameters()),
            own_parameters=sum(p.numel() for p in module.parameters(recurse=False)),
            flops=sum(values.values()), counted_operations={str(k): v for k, v in values.items()},
            **traced.get(name, {})))
    head = model.model[-1]
    return dict(parameters=sum(p.numel() for p in model.parameters()),
        batch_norm_modules=sum(isinstance(m, torch.nn.BatchNorm2d) for m in model.modules()),
        flops=counter.get_total_flops(), global_operations={str(k): v for k, v in counts['Global'].items()},
        head=dict(type=type(head).__name__, nc=head.nc, reg_max=head.reg_max,
                  dfl=type(head.dfl).__name__, end2end=bool(head.end2end),
                  one2one_present=getattr(head, 'one2one_cv2', None) is not None),
        modules=modules), result[0].detach().clone()


def onnx_analysis(path):
    import onnx
    model = onnx.load(path)
    onnx.checker.check_model(model)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    shapes = {}
    for value in [*model.graph.input, *model.graph.value_info, *model.graph.output]:
        dims = value.type.tensor_type.shape.dim
        if all(d.HasField('dim_value') and d.dim_value > 0 for d in dims):
            shapes[value.name] = [d.dim_value for d in dims]
    shapes.update({v.name: list(v.dims) for v in model.graph.initializer})
    rows = []
    for index, node in enumerate(model.graph.node):
        flops = None
        if node.op_type in ('Conv', 'MatMul'):
            output = shapes.get(node.output[0])
            require(output is not None, f'Missing ONNX shape: {node.name}')
            if node.op_type == 'Conv':
                weight = shapes[node.input[1]]
                flops = 2 * math.prod(output) * math.prod(weight[1:])
            else:
                flops = 2 * math.prod(output) * shapes[node.input[0]][-1]
        rows.append(dict(index=index, name=node.name, operator=node.op_type,
            inputs=[shapes.get(n) for n in node.input], outputs=[shapes.get(n) for n in node.output],
            conv_matmul_flops=flops))
    return dict(checker='pass', nodes=len(rows), operator_counts=dict(Counter(n.op_type for n in model.graph.node)),
        initializer_elements=sum(math.prod(v.dims) for v in model.graph.initializer),
        initializer_bytes=sum(math.prod(v.dims) * onnx.helper.tensor_dtype_to_np_dtype(v.data_type).itemsize
                              for v in model.graph.initializer),
        one2one_node_names=sum('one2one' in n.name for n in model.graph.node),
        input={v.name: shapes.get(v.name) for v in model.graph.input},
        output={v.name: shapes.get(v.name) for v in model.graph.output},
        conv_matmul_flops=sum(v['conv_matmul_flops'] or 0 for v in rows), nodes_detail=rows)


def structure(args, out):
    contract = read_json(ROOT / 'models/visdrone-yolo26x.json')
    require(sha256(args.weights) == WEIGHTS_SHA == contract['weights_sha256'], 'Untrusted checkpoint SHA256')
    require(sha256(args.onnx) == contract['onnx_sha256'], 'ONNX SHA256 differs from export contract')
    require(importlib.metadata.version('ultralytics') == contract['ultralytics'], 'Ultralytics version differs')
    config = out / 'ultralytics-config'
    config.mkdir()
    os.environ['YOLO_CONFIG_DIR'] = str(config)
    os.environ['YOLO_AUTOINSTALL'] = 'false'
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(4)
    torch.manual_seed(0)
    model = YOLO(str(args.weights)).model.float().eval()
    x = torch.zeros(1, 3, 640, 640)
    original, reference = count_model(model, x)
    old_head = model.model[-1]
    branch_parameters = {n: sum(p.numel() for p in getattr(old_head, n).parameters())
                         for n in ('cv2', 'cv3', 'one2one_cv2', 'one2one_cv3')}
    routes = [dict(index=i, from_layers=m.f, type=type(m).__name__) for i, m in enumerate(model.model)]
    model.fuse(verbose=False)
    deployed, decoded = count_model(model, x)
    delta = (reference - decoded).abs()
    require(torch.allclose(reference, decoded, atol=1e-3, rtol=1e-4), 'Fusion changed zeros-input decoded outputs')
    lookup_orig = {m['name']: m for m in original['modules']}
    lookup_deploy = {m['name']: m for m in deployed['modules']}
    layers = []
    for route in routes:
        name = f'model.{route["index"]}'
        a, b = lookup_orig[name], lookup_deploy[name]
        layers.append(dict(**route, group='backbone' if route['index'] <= 10 else
            ('neck' if route['index'] <= 22 else 'detect'), checkpoint_parameters=a['parameters'],
            inference_parameters=b['parameters'], checkpoint_flops=a['flops'], inference_flops=b['flops'],
            input=b['input'], output=b['output'],
            output_unique_tensor_bytes_fp32=b['output_unique_tensor_bytes']))
    require(sum(v['inference_flops'] for v in layers) == deployed['flops'], 'Top-level FLOP attribution incomplete')
    previous_check = 'not supplied; checkpoint is sufficient'
    if args.previous.is_file():
        previous = read_json(args.previous)
        require(previous['parameters'] == original['parameters'], 'Previous parameter count differs')
        require(len(previous['layers']) == len(layers), 'Previous model layer count differs')
        for old, new in zip(previous['layers'], layers):
            actual = lookup_orig[f'model.{new["index"]}']
            require(old['index'] == new['index'] and old['from_layers'] == new['from_layers']
                    and old['parameters'] == new['checkpoint_parameters'] and old['type'] == new['type']
                    and old['input'] == actual['input'] and old['output'] == actual['output'],
                    f'Previous structure differs at module {new["index"]}')
        previous_check = 'all 24 routes, types, parameter counts and tensor shapes matched'
    onnx_result = onnx_analysis(args.onnx)
    require(onnx_result['initializer_elements'] == deployed['parameters'], 'ONNX parameter count differs')
    require(onnx_result['conv_matmul_flops'] == deployed['flops'], 'ONNX and PyTorch Conv/MatMul FLOPs differ')
    engine = read_json(args.engine_evidence / 'engine.json')
    require(engine['onnx_sha256'] == contract['onnx_sha256'], 'Engine source ONNX differs')
    inspector = read_json(args.engine_evidence / 'layers.json')
    require(sha256(args.engine_evidence / 'layers.json') == engine['evidence_sha256']['layers.json'],
            'Engine Inspector evidence changed')
    engine_layers = inspector['Layers']
    types = dict(Counter(v['LayerType'] for v in engine_layers))
    require(len(engine_layers) == engine['inspection']['layer_count'], 'Engine layer count differs')
    group_totals = {g: {k: sum(v[k] for v in layers if v['group'] == g)
                       for k in ('checkpoint_parameters', 'inference_parameters', 'inference_flops')}
                    for g in ('backbone', 'neck', 'detect')}
    source_paths = [Path(__file__), ROOT / 'tools/export_visdrone.py',
                    Path(sys.modules[type(model).__module__].__file__),
                    ROOT / '.venv/lib/python3.12/site-packages/ultralytics/nn/modules/head.py',
                    ROOT / '.venv/lib/python3.12/site-packages/ultralytics/nn/modules/block.py',
                    ROOT / '.venv/lib/python3.12/site-packages/ultralytics/nn/backends/pytorch.py',
                    Path(torch.__file__).parent / 'utils/flop_counter.py']
    result = dict(status='complete_offline_structure_analysis', analysis_date='2026-10-21',
        environment=dict(python=platform.python_version(), machine=platform.machine(), torch=torch.__version__,
                         ultralytics=contract['ultralytics'], onnx=importlib.metadata.version('onnx'),
                         device='CPU', threads=4, input=[1, 3, 640, 640]),
        assets=dict(weights=dict(path=str(args.weights), sha256=WEIGHTS_SHA),
                    onnx=dict(path=str(args.onnx), sha256=contract['onnx_sha256']),
                    engine=dict(binary_local=False, evidence_path=str(args.engine_evidence),
                                metadata_sha256=sha256(args.engine_evidence / 'engine.json'),
                                inspector_sha256=sha256(args.engine_evidence / 'layers.json'),
                                sha256=engine['engine_sha256'], build_profile=engine['build_profile'],
                                measured_device=engine['device'])),
        source_sha256={str(p): sha256(p) for p in source_paths},
        flop_scope='Counted Conv and bmm/MatMul dispatch formulas, 2 FLOPs/MAC, bias excluded. '
                   'Not full all-operator arithmetic: activations, BN, softmax, pooling, resize, concat, '
                   'elementwise decode and copies are not included. CPU runs establish structure, not performance.',
        memory_scope='Logical outputs of distinct tensor objects, FP32 trace; not liveness peak, '
                     'unique storage, TensorRT workspace or measured device allocation.',
        checkpoint=original, fused_inference=deployed, checkpoint_branch_parameters=branch_parameters,
        original_yaml=model.yaml, class_names=contract['class_names'], previous_structure_check=previous_check,
        fusion_zero_input_check=dict(status='pass', atol=1e-3, rtol=1e-4,
            max_absolute_difference=delta.max().item(),
            mean_absolute_difference=delta.mean().item(), scope='one zeros tensor; not detection quality acceptance'),
        groups=group_totals, layers=layers, onnx=onnx_result,
        engine_inspector=dict(layers=len(engine_layers), layer_types=types,
            tensor_formats=engine['inspection']['tensor_format_occurrences'],
            runtime_layer_timings_available=False, detail_file='engine_layers.json'))
    write_json(out / 'analysis.json', result)
    write_json(out / 'engine_layers.json', inspector)
    write_csv(out / 'modules.csv', layers)
    write_csv(out / 'onnx_nodes.csv', onnx_result['nodes_detail'])
    write_csv(out / 'engine_layers.csv', [dict(index=i, name=v['Name'], type=v['LayerType'],
        inputs=v.get('Inputs', []), outputs=v.get('Outputs', []), tactic=v.get('TacticName', ''),
        source_modules=sorted(set(re.findall(r'/model\.(\d+)(?:/|\b)', v['Name'])), key=int))
        for i, v in enumerate(engine_layers)])
    lines = ['# YOLO26x 实际模型结构分析（2026-10-21）', '',
        '读取可信 best.pt，运行 PyTorch CPU 形状追踪与官方 FLOP Counter；独立检查 ONNX 并核对已有 TensorRT Inspector。未构建 Engine。', '',
        f'- 权重参数：{original["parameters"]:,}；融合推理参数：{deployed["parameters"]:,}。',
        f'- BatchNorm2d：原始 {original["batch_norm_modules"]} 个、融合后 {deployed["batch_norm_modules"]} 个。',
        f'- 原始/融合路径 Conv+MatMul：{original["flops"]/1e9:.6f} / {deployed["flops"]/1e9:.6f} GFLOPs（2 FLOPs/MAC）。',
        '- FLOP 口径不含激活、BN、Softmax、池化、Resize、Concat、decode 和复制，零计数不表示零开销；不以 CPU 前向耗时推断 GPU 速度。',
        f'- 旧结构交叉核对：{previous_check}。JSON 不存在时仍可直接分析权重。',
        f'- 输入 [1,3,640,640]；11 类；三个尺度 80²+40²+20²=8400；输出 [1,15,8400]。', '',
        '## 推理路径与融合', '',
        '配置 yaml.end2end=True，但实际 checkpoint Detect.end2end=False，以实际对象和导出图为准。reg_max=1、DFL=Identity。',
        '原始 Detect.forward 在 one2one 层存在时会执行两套 head，但只用 one2many 解码；fuse() 移除未使用的 one2one 分支并折叠 Conv-BN。',
        'Ultralytics PyTorchBackend 默认也执行 fuse，因此不能据此声称旧 Python 测速浪费了一套检测头。',
        f'实际 ONNX：{onnx_result["nodes"]} 个节点、{onnx_result["initializer_elements"]:,} 个初始化参数，与融合模型相同；'
        f'BatchNormalization={onnx_result["operator_counts"].get("BatchNormalization",0)}，one2one 节点名={onnx_result["one2one_node_names"]}，'
        f'NonMaxSuppression={onnx_result["operator_counts"].get("NonMaxSuppression",0)}。Conv-BN 已在导出前融合，不能全部归功于 TensorRT。',
        'Engine 使用原始 One-to-Many 输出并在 C++ 执行 class-aware NMS；FP32 I/O，内部 mixed FP16/FP32。',
        f'Inspector：{len(engine_layers)} 层，Reformat={types.get("Reformat",0)}；Conv+SiLU、残差等可见合并名称。算子变少与 Reformat 数量均不等于实测性能收益或瓶颈。',
        '## 计算流程', '',
        'Backbone 0–10：逐级 Conv 下采样，C3k2 提取特征，SPPF 串联三次池化，C2PSA 在低分辨率特征中加入注意力。',
        'Neck 11–22：两次 Upsample+Concat 做自顶向下融合，再两次 stride-2 Conv+Concat 做自底向上融合；模块 16/19/22 向 Detect 提供三个尺度。',
        'C3k2 以分支、内部块和 Concat 融合特征；本模型模块 22 的内部还包含 PSA 注意力。',
        'Attention 位于 10 和 22：Q/K/V 投影 → 矩阵乘 → Softmax → 矩阵乘 → 投影，并结合位置编码和残差。', '',
        '三个注意力块的输入均为 [1,384,20,20]，空间 token 数 400。其六次 MatMul 合计 0.552960 GFLOPs；'
        'QKV/投影卷积另外计入 Conv，不能只用这六次矩阵乘代表整个注意力模块成本。', '',
        '## 主要分组', '', '| 分组 | 原始参数 | 推理参数 | Conv+MatMul GFLOPs |', '|---|---:|---:|---:|']
    for group, values in group_totals.items():
        lines.append(f'| {group} | {values["checkpoint_parameters"]:,} | {values["inference_parameters"]:,} | {values["inference_flops"]/1e9:.6f} |')
    lines += ['', '## 逐层参数、计算量和形状', '',
        '| 层 | 类型 | 来自 | 推理参数 | Conv+MatMul GFLOPs | 输出形状 |', '|---:|---|---|---:|---:|---|']
    for v in layers:
        shape = v['output'] if v['type'] != 'Detect' else '[1,15,8400] + head feature dictionaries'
        lines.append(f'| {v["index"]} | {v["type"]} | {v["from_layers"]} | {v["inference_parameters"]:,} | {v["inference_flops"]/1e9:.6f} | {shape} |')
    lines += ['', '## 静态候选：尚未证明为逐层运行瓶颈', '']
    for title, key in [('高计算量', 'inference_flops'), ('高参数量', 'inference_parameters'),
                       ('大逻辑输出', 'output_unique_tensor_bytes_fp32')]:
        top = sorted(layers, key=lambda v: v[key], reverse=True)[:5]
        lines.append(f'- {title}：' + '；'.join(f'{v["index"]} {v["type"]} ({v[key]:,})' for v in top) + '。')
    lines += ['- 激活字节来自 FP32 形状追踪，不能直接当作 FP16 Engine 的峰值共享内存；Concat/Resize 和 Reformat 需要板端 profile 才能判断代价。',
        '- 已保存所有嵌套模块参数与 FLOP 归属；父模块包含子模块，禁止把层级表各行再次全部相加。', '',
        '## 验证与复现', '',
        'PyTorch 与 ONNX 独立 Conv/MatMul FLOPs 完全一致；ONNX checker 通过。'
        f'融合前后单个零输入 decoded 输出通过 allclose(atol=1e-3, rtol=1e-4)，最大绝对差 {delta.max().item():.8f}，'
        '并非逐位相等，此项不替代精度评估。',
        '详见同目录 analysis.json、modules.csv、onnx_nodes.csv、engine_layers.csv 和 engine_layers.json，包含资产和分析源码 SHA256。', '',
        '```bash', '.venv/bin/python tools/analyze_fp16_project.py structure --output outputs/model_fp16_analysis_new/structure', '```', '',
        '[PyTorch 官方 FLOP Counter](https://docs.pytorch.org/docs/stable/generated/torch.utils.flop_counter.FlopCounterMode.html)；'
        '[NVIDIA TensorRT 性能与融合说明](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/benchmarking.html)。', '']
    (out / 'report.md').write_text('\n'.join(lines))
    print(f'PASS: checkpoint, fused inference, ONNX and existing Engine Inspector analyzed: {out}')


def extended_telemetry(line):
    """System-wide counters; CPU normalized across all listed cores (off=0)."""
    ram = re.search(r'\bRAM\s+(\d+)/(\d+)MB', line)
    gpu = re.search(r'\bGR3D_FREQ\s+([\d.]+)%', line)
    cpu = re.search(r'\bCPU\s+\[([^\]]+)\]', line)
    emc = re.search(r'\bEMC_FREQ\s+([\d.]+)%', line)
    require(all((ram, gpu, cpu, emc)), 'Missing utilization or RAM telemetry')
    loads = []
    for entry in cpu[1].split(','):
        match = re.fullmatch(r'\s*([\d.]+)%@([\d.]+)\s*', entry)
        require(entry.strip() == 'off' or match is not None, f'Unknown CPU telemetry: {entry}')
        loads.append(float(match[1]) if match else 0.)
    values = dict(ram_used_mb=float(ram[1]), ram_total_mb=float(ram[2]),
        cpu_util_percent=math.fsum(loads) / len(loads), gpu_util_percent=float(gpu[1]),
        emc_util_percent=float(emc[1]), cpu_listed_cores=len(loads))
    require(0 <= values['ram_used_mb'] <= values['ram_total_mb'], 'Invalid RAM counters')
    require(all(0 <= v <= 100 for v in loads + [values['gpu_util_percent'], values['emc_util_percent']]),
            'Invalid utilization percentage')
    return values


def correlation(xs, ys):
    mx, my = math.fsum(xs)/len(xs), math.fsum(ys)/len(ys)
    variance = math.fsum((x-mx)**2 for x in xs) * math.fsum((y-my)**2 for y in ys)
    return math.fsum((x-mx)*(y-my) for x, y in zip(xs, ys)) / math.sqrt(variance) if variance else None


def baseline(args, out):
    from analyze_cuda_benchmark import (analyze_telemetry, numeric_stats, parse_telemetry_line,
        parse_timezone, read_power_mode, stats)
    root = args.experiment
    audit = verify_manifest(root)
    plan = read_json(root / 'plan.json')
    saved = read_json(root / 'optimization_summary.json')
    require(plan['stages'] == ['python', 'cpp', 'cuda', 'fp16'], 'Expected completed four-stage experiment')
    all_rows, all_samples, rounds, per_image = [], [], [], []
    for entry in plan['rounds']:
        if entry['stage'] != 'fp16':
            continue
        directory = root / entry['path']
        summary = read_json(directory / 'session/summary.json')
        require(summary['warmup_iterations'] == plan['warmup'] and summary['measured_requests'] == 400
                and summary['preprocess_backend'] == 'cuda' and summary['host_memory'] == 'pinned',
                'FP16 baseline conditions differ')
        with (directory / 'session/timings.csv').open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        with (directory / 'session/cuda_timings.csv').open(newline='') as stream:
            cuda = list(csv.DictReader(stream))
        require(len(rows) == len(cuda) == summary['measured_requests'], 'Incomplete request timing CSV')
        combined = []
        for index, (row, gpu) in enumerate(zip(rows, cuda)):
            require(int(row['request_index']) == int(gpu['request_index']) == index, 'Request index mismatch')
            require(Path(row['image_path']).name == plan['image_filenames'][index % 16], 'Workload order differs')
            values = {k: float(v) for k, v in {**row, **gpu}.items() if k.endswith('_ms')}
            require(all(math.isfinite(v) and v >= 0 for v in values.values()), 'Invalid request timing')
            combined.append(dict(round=entry['id'], request_index=index, image=Path(row['image_path']).name, **values))
        for key, expected in {**summary['metrics'], **summary['cuda_metrics']}.items():
            actual = stats([row[key] for row in combined])
            require(all(math.isclose(actual[k], expected[k], rel_tol=1e-8, abs_tol=1e-7)
                        for k in ('mean_ms', 'p50_ms', 'p95_ms')), f'Summary differs: {key}')
        start, end = summary['measured_loop_start_unix_ns'], summary['measured_loop_end_unix_ns']
        offset = (directory / 'telemetry_timezone.txt').read_text()
        telemetry = analyze_telemetry(directory / 'tegrastats.txt', start, end, offset, plan['tegrastats_interval_ms'])
        samples = []
        for line in (directory / 'tegrastats.txt').read_text().splitlines():
            parsed = parse_telemetry_line(line, parse_timezone(offset))
            if parsed and parsed['epoch_second'] < end / 1e9 and parsed['epoch_second'] + 1 > start / 1e9:
                samples.append(dict(round=entry['id'], epoch_second=parsed['epoch_second'],
                                    **parsed['values'], **extended_telemetry(line)))
        require(len(samples) == telemetry['selected_samples'], 'Telemetry window mismatch')
        telemetry['metrics'].update({k: numeric_stats([s[k] for s in samples]) for k in extended_telemetry(
            next(line for line in (directory / 'tegrastats.txt').read_text().splitlines() if parse_telemetry_line(line, parse_timezone(offset))))})
        before, after = read_power_mode(directory / 'power_before.txt'), read_power_mode(directory / 'power_after.txt')
        require(before == after, 'Power mode changed')
        rounds.append(dict(id=entry['id'], requests=len(rows), loop_ms=summary['measured_loop_ms'],
                           power_mode=before, telemetry=telemetry,
                           metrics={k: stats([r[k] for r in combined]) for k in values}))
        all_rows.extend(combined)
        all_samples.extend(samples)
    require(len(rounds) == 2 and len(all_rows) == 800, 'Expected two completed FP16 rounds')
    require(rounds[0]['power_mode'] == rounds[1]['power_mode'], 'Round power modes differ')
    metrics = {k: stats([r[k] for r in all_rows]) for k in all_rows[0] if k.endswith('_ms')}
    resources = {k: numeric_stats([s[k] for s in all_samples]) for k in all_samples[0] if k not in ('round', 'epoch_second')}
    throughput = len(all_rows) * 1000 / math.fsum(r['loop_ms'] for r in rounds)
    require(math.isclose(metrics['request_ms']['mean_ms'], saved['stages']['fp16']['request']['mean_ms'], rel_tol=1e-12),
            'Published baseline mean differs')
    require(math.isclose(throughput, saved['stages']['fp16']['throughput_requests_per_second'], rel_tol=1e-12),
            'Published throughput differs')
    for name in plan['image_filenames']:
        selected = [r for r in all_rows if r['image'] == name]
        require(len(selected) == 50, 'Per-image repeat count differs')
        per_image.append(dict(image=name, requests=len(selected),
            **{f'{k}_mean': stats([r[k] for r in selected])['mean_ms']
               for k in ('decode_ms', 'inference_ms', 'request_ms')}))
    correlation_value = correlation([r['decode_ms'] for r in all_rows], [r['request_ms'] for r in all_rows])
    result = dict(status='historical_baseline_reconstructed_new_board_runs_pending',
        analysis_date='2026-10-21', measurement_date='2026-10-19', experiment=str(root),
        analyzer_sha256=sha256(__file__), audit=audit, plan=plan,
        runtime=read_json(root / 'preflight.json'), engine=read_json(root / 'engines/fp16/engine.json'),
        requests=800, rounds=rounds, metrics=metrics, throughput_requests_per_second=throughput,
        resource_metrics=resources, power_mode=rounds[0]['power_mode'],
        telemetry=dict(samples=len(all_samples), interval_ms=100, timestamp_resolution_seconds=1,
            window='timestamp second overlaps measured loop; <=1 second boundary uncertainty',
            aggregation='sample-count weighted; same fixed sampling interval',
            cpu='system-wide busy percentage averaged across all listed cores; offline cores contribute zero',
            ram='system RAM used/total; shared CPU/GPU memory, not process RSS or isolated GPU allocation'),
        per_image=per_image, decode_request_pearson=correlation_value,
        limitations=['No fresh Jetson compatibility probe or trtexec-only run; board disconnected.',
            'CUDA-event inference bracket in existing application is available; standalone trtexec baseline is pending.',
            'No actual per-layer timings or Nsight trace: Inspector has graph metadata only.',
            'System-wide load/RAM do not isolate the inference process; RSS and engine GPU allocations not recorded.',
            'Only two rounds, 16 fixed JPEG images; not video FPS, full dataset throughput, or long-run stability.',
            'GPU event child timers overlap host transfer_inference_ms; do not add them again.',
            'Python full-split AP against best.pt remains pending; existing full FP16 quality reference is TRT FP32.'])
    write_json(out / 'baseline.json', result)
    write_csv(out / 'requests.csv', all_rows)
    write_csv(out / 'telemetry.csv', all_samples)
    write_csv(out / 'per_image.csv', per_image)
    lines = ['# 现有 FP16 基线及资源数据补全（2026-10-21）', '',
        '**测量日期为 2026-10-19，本次仅重算原始证据；Jetson 尚未连接，没有新增板端测试。**', '',
        f'核对历史清单 {audit["verified_files"]} 个文件 SHA256，并从两轮逐请求 CSV 独立重算 800 请求。'
        '继续使用已有 mixed FP16 Engine，无重建。', '',
        '## 条件与计时口径', '',
        'Orin CC8.7、TensorRT 10.16.2.10、CUDA runtime 13020；25W 模式，观察频率，未声称锁频。',
        'batch=1，640×640，16 张固定真实 JPEG；每轮预热 50 次、正式 400 次，两轮合计 800 次。'
        '模型/引擎每轮只加载一次；固定 4 线程环境，pinned 内存，CUDA 预处理；conf=.25、IoU=.7、max_det=300，class-aware NMS。',
        '端到端从读图解码到 CPU 检测结果，排除初始化、预热及最终保存；吞吐按正式循环墙钟计算。', '',
        '## 延迟和吞吐', '', '| 范围 | 平均 ms | P50 ms | P95 ms |', '|---|---:|---:|---:|']
    labels = dict(decode_ms='读图/解码', prepare_ms='主机输入准备', preprocess_ms='主机预处理调度',
        upload_ms='H2D 图像上传（CUDA event）', kernel_ms='CUDA 预处理 kernel（event）',
        input_stage_ms='GPU 输入阶段（含上传/kernel）', inference_ms='TensorRT enqueue 推理（CUDA event）',
        d2h_ms='D2H 输出（CUDA event）', transfer_inference_ms='主机传输/执行/同步合计',
        postprocess_ms='CPU 后处理（含 NMS）', request_ms='完整请求')
    for key, label in labels.items():
        m = metrics[key]
        lines.append(f'| {label} | {m["mean_ms"]:.6f} | {m["p50_ms"]:.6f} | {m["p95_ms"]:.6f} |')
    lines += ['', f'正式循环吞吐 **{throughput:.6f} 请求/秒**；不是视频 FPS。'
        'GPU event 细项在主机执行合计之内，表中各行不可全部相加；inference_ms 排除预处理和显式 H2D/D2H，'
        '仍是应用中的 enqueue 事件区间，独立 trtexec 纯推理基线待补。', '',
        '## 温度、实际板级功耗、频率、利用率和内存', '',
        f'按正式循环窗口提取 {len(all_samples)} 个样本，100 ms 采样，日志时间戳精度 1 秒；边界有 ≤1 秒不确定性。'
        '均值按样本数量加权，以下均为实际观测值。', '',
        '| 指标 | 最小 | 均值 | 最大 |', '|---|---:|---:|---:|']
    for key, label in [('cpu_temperature_c', 'CPU °C'), ('gpu_temperature_c', 'GPU °C'),
        ('board_power_w', '板级输入 W'), ('cpu_util_percent', '系统 CPU %（全部核心平均）'),
        ('gpu_util_percent', 'GPU %'), ('emc_util_percent', 'EMC %'),
        ('ram_used_mb', '系统共享 RAM 已用 MB'), ('ram_total_mb', '系统 RAM 总量 MB')]:
        v = resources[key]
        lines.append(f'| {label} | {v["minimum"]:.3f} | {v["mean"]:.3f} | {v["maximum"]:.3f} |')
    lines += ['', f'频率范围：活跃 CPU {resources["cpu_mhz_min"]["minimum"]:.0f}–{resources["cpu_mhz_max"]["maximum"]:.0f} MHz；'
        f'GPU {resources["gpu_mhz_min"]["minimum"]:.0f}–{resources["gpu_mhz_max"]["maximum"]:.0f} MHz；'
        f'EMC {resources["emc_mhz"]["minimum"]:.0f}–{resources["emc_mhz"]["maximum"]:.0f} MHz。功耗模式 25W（id 1），不等于实际耗电 25W。',
        'CPU 为各列出核心忙碌率的平均；不等于推理进程 CPU。RAM 是全系统 CPU/GPU 共享内存已用量，不能当作独立显存或模型占用；进程 RSS 和 Engine 分配量未采集。', '',
        '## 已有证据支持的定位与后续优先级', '']
    mean = metrics['request_ms']['mean_ms']
    for key, label in [('inference_ms', 'TensorRT 计算'), ('decode_ms', 'JPEG 读图/解码')]:
        lines.append(f'- {label}平均 {metrics[key]["mean_ms"]:.6f} ms，约占端到端 {100*metrics[key]["mean_ms"]/mean:.2f}%。')
    lines += [f'- 解码与请求延迟的 Pearson r={correlation_value:.6f}；同请求计时存在包含关系，相关性不能单独证明因果，但逐图片数据可定位大图解码对应的长尾。',
        '- 下一项板端工作优先为：同 Engine 的独立 trtexec 测速、分开的逐层 profile，再用 Nsight 核对 kernel、同步和 Reformat 代价。',
        '- 其次对解码做同输入、单因素实验（保持精度路径），证明收益后再实施。当前不改模型，不进入 INT8，不把计算量排序当作层耗时排序。',
        '- 待补：当前运行环境兼容探测、进程 RSS/Engine 分配量、逐层 GPU 时间、原始 best.pt 全量 AP。两轮不能证明长期稳定性或无降频。', '',
        '## 复现', '', '```bash',
        '.venv/bin/python tools/analyze_fp16_project.py baseline --output outputs/model_fp16_analysis_new/baseline', '```', '',
        'baseline.json 保存条件、来源哈希、逐轮资源统计及限制；requests.csv、telemetry.csv、per_image.csv 保存原始派生数据。', '',
        '[NVIDIA tegrastats 指标定义](https://docs.nvidia.com/jetson/archives/r34.1/DeveloperGuide/text/AT/JetsonLinuxDevelopmentTools/TegrastatsUtility.html)；'
        '[NVIDIA TensorRT 性能测试方法](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/benchmarking.html)。', '']
    (out / 'report.md').write_text('\n'.join(lines))
    print(f'PASS: 800 measured requests and {len(all_samples)} telemetry samples reconstructed: {out}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['structure', 'baseline'])
    parser.add_argument('--output', type=Path, required=True, help='New directory; existing evidence is never overwritten')
    parser.add_argument('--weights', type=Path, default=ROOT.parent / 'visdrone-assets/models/yolo26x-visdrone/best.pt')
    parser.add_argument('--onnx', type=Path, default=ROOT / 'models/visdrone-yolo26x.onnx')
    parser.add_argument('--previous', type=Path, default=ROOT / 'outputs/model_structure_20261019/model_structure.json')
    parser.add_argument('--engine-evidence', type=Path, default=EXPERIMENT / 'engines/fp16')
    parser.add_argument('--experiment', type=Path, default=EXPERIMENT)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        globals()[args.phase](args, args.output)
    except Exception:
        (args.output / 'INCOMPLETE.txt').write_text('Analysis failed; no completion or acceptance is implied.\n')
        raise
    (args.output / 'ANALYSIS_COMPLETE.txt').write_text(f'PASS: {args.phase}; offline analysis, no new board measurement.\n')


if __name__ == '__main__':
    main()
