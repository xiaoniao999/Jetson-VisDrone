#!/usr/bin/env python3
"""Rescore exported DET predictions with a Python port of the pinned official toolkit."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys
import tempfile
import time

import numpy as np
from PIL import Image, __version__ as PIL_VERSION

from visdrone_contract import PROJECT, default_assets, sha256, write_json
from visdrone_official_metrics import (SOURCE_COMMIT, evaluate,
                                       filter_ignored_regions, parse_annotations)


SPLIT_COUNTS = {'val': 548, 'test-dev': 1610}
# Hash the exact downloaded source, including original line endings. The assets
# remain read-only; changing a MATLAB rule requires a separately named port.
TOOLKIT_FILES = {
    'evalDET.m': '10e88f1a8b45002bf5ca3e27cdc7fc870c59aef83ba806d74b60738cfecb2d61',
    'utils/saveAnnoRes.m': '3210fb8fd98aed19cab61c996e0daf1dbfdb23fd5eb2fafff29afc71bb45876d',
    'utils/calcAccuracy.m': '285508f54903acd75eeda346c11c8e53267e72facd648f2e22bce121d4f55d7f',
    'utils/evalRes.m': '610f0d078f1af8d7987e360e6e88665c0290587191d5542b469a9792402f539b',
    'utils/compOas.m': '3e5c2d473c07bf2ddbe0d902284af98ef7104c609e867b2ed59083d31f3ed2af',
    'utils/dropObjectsInIgr.m': '30dee2713d76a537f5c98ec5d0804e17cfd3993d83d8a80a70b90ef9461fa4de',
    'utils/createIntImg.m': '7ce3de4fc105be4f088cae5d1fcfc8f4383f3d7ffd4a551bf1afe711eff09f72',
    'utils/VOCap.m': '95dd1e02c956124e777caf6f44b50b0986a2a37785bd11982ef775e696c17945',
    'utils/findImageList.m': '42af8763b4a271e32de9a2509a3103bc839d752cf86c7ac42a4be2c67e5abb68',
}


def verify_toolkit(path):
    path = Path(path).resolve()
    for relative, expected in TOOLKIT_FILES.items():
        if sha256(path / relative) != expected:
            raise ValueError(f'Pinned official toolkit source differs: {relative}')
    return dict(path=str(path), commit=SOURCE_COMMIT, source_sha256=dict(TOOLKIT_FILES))


def parse_predictions(path):
    """Read eight-column VisDrone TXT, preserving every detection's file order."""
    path = Path(path)
    rows = []
    for number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split(',')
        if len(fields) != 8 or any(not field.strip() for field in fields):
            raise ValueError(f'{path}:{number}: expected eight prediction fields')
        try:
            rows.append([float(field) for field in fields])
        except ValueError as error:
            raise ValueError(f'{path}:{number}: invalid number') from error
    values = np.asarray(rows, dtype=np.float64).reshape(-1, 8)
    if (not np.isfinite(values).all() or np.any(values[:, 2:4] <= 0)
            or np.any((values[:, 4] < 0) | (values[:, 4] > 1))
            or not np.isin(values[:, 5], tuple(range(1, 12))).all()
            or np.any(values[:, 6:] != -1)):
        raise ValueError(f'{path}: invalid prediction dimensions, confidence, category or trailing fields')
    return values[:, :6].copy()


def _filename(value, extension):
    if (not isinstance(value, str) or Path(value).name != value
            or Path(value).suffix != extension or '\\' in value):
        raise ValueError('Manifest filenames must be plain names with the expected extension')
    return value


def load_source_run(source, assets=None):
    source = Path(source).resolve()
    settings = json.loads((source / 'run.json').read_text())
    split = settings.get('split')
    if split not in SPLIT_COUNTS or settings.get('scope') != 'full_split':
        raise ValueError('Source must be a completed full_split val or test-dev export')
    if not (source / 'COMPLETE.txt').read_text().startswith('PASS: full_split'):
        raise ValueError('Source full_split COMPLETE marker is missing or invalid')
    count = SPLIT_COUNTS[split]
    if (settings.get('image_count') != count or settings.get('available_images') != count
            or settings.get('candidate_cap_hit_images') != 0):
        raise ValueError('Source image counts differ or saved candidates were truncated')
    records = [json.loads(line) for line in (source / 'images.jsonl').read_text().splitlines() if line.strip()]
    if len(records) != count:
        raise ValueError('Source image manifest count differs')
    for record in records:
        image = _filename(record.get('image'), '.jpg')
        annotation = _filename(record.get('annotation'), '.txt')
        if Path(image).stem != Path(annotation).stem:
            raise ValueError('Image and GT stems differ')
        if any(type(record.get(key)) is not int or record[key] <= 0 for key in ('width', 'height')):
            raise ValueError('Manifest image dimensions must be positive integers')
        if type(record.get('prediction_count')) is not int or record['prediction_count'] < 0:
            raise ValueError('Manifest prediction count must be a nonnegative integer')
        if record.get('candidate_cap_hit', False) is not False:
            raise ValueError('Source contains a truncated per-image prediction export')
        for key in ('image_sha256', 'annotation_sha256'):
            digest = record.get(key)
            if not isinstance(digest, str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
                raise ValueError(f'Missing or invalid {key}')
    image_names = {record['image'] for record in records}
    gt_names = {record['annotation'] for record in records}
    if len(image_names) != count or len(gt_names) != count:
        raise ValueError('Duplicate images or annotations in source manifest')
    dataset = (Path(assets) / f'data/DET/VisDrone2019-DET-{split}' if assets is not None
               else Path(settings['dataset'])).resolve()
    actual_images = {p.name for p in (dataset / 'images').glob('*.jpg')}
    actual_gt = {p.name for p in (dataset / 'annotations').iterdir() if p.is_file()}
    actual_predictions = {p.name for p in (source / 'predictions').iterdir() if p.is_file()}
    if actual_images != image_names or actual_gt != gt_names or actual_predictions != gt_names:
        raise ValueError('Image/GT/prediction file sets must match the source manifest exactly')
    # findImageList.m uses dir(gtPath). The numeric ASCII filenames in these
    # splits sort identically; this order also controls cross-image score ties.
    records.sort(key=lambda record: record['annotation'])
    return dict(source_run=source, settings=settings, dataset=dataset, records=records)


def _percent(value):
    return 'N/A' if value is None else f'{value * 100:.3f}'


def make_report(metrics, run):
    lines = [
        '# VisDrone DET 官方源码 Python 移植重计分', '',
        f"划分：**{run['split']}**；图片：**{run['image_count']}**；协议：`{metrics['protocol']}`。", '',
        f"固定官方源码：`{SOURCE_COMMIT}`，九个入口/辅助文件的 SHA256 均已校验。",
        '**验证范围：按固定官方源码移植，尚未实际运行 MATLAB 原程序进行数值对照。**',
        '独立 Python 逐行参考与边界测试用于交叉检查，不等于 MATLAB 运行时验证或官方平台成绩。', '',
        '| 指标 | 百分比 |', '|---|---:|',
    ]
    for key in ('AP', 'AP50', 'AP75', 'AR1', 'AR10', 'AR100', 'AR500'):
        lines.append(f'| {key} | {_percent(metrics[key])} |')
    lines += ['', '| 类别 | AP (%) | AP50 (%) | AP75 (%) | 出现图片数 | 汇总权重 (%) |',
              '|---|---:|---:|---:|---:|---:|']
    for category in range(1, 11):
        row = metrics['per_class'][str(category)]
        lines.append(f'| {row["name"]} | {_percent(row["AP"])} | {_percent(row["AP50"])} | '
                     f'{_percent(row["AP75"])} | {row["image_occurrence_count"]} | '
                     f'{row["aggregation_weight"] * 100:.3f} |')
    lines += [
        '', '计分保持官方行为：重复 evalClass 权重；score=0 GT 纳入召回分母；'
        '按原文件行序截取每图 1/10/100/500 框后再按类排序匹配；others 占预算但不计十类指标。',
        '复用原始预测，未重跑推理、重做 NMS、重排或改写预测文件。原图与 GT 哈希和尺寸均已核对。',
        f"来源：`{run['source_run']}`。原推理 head/候选参数在 `run.json` 的 source_export_settings 中保留。",
        '旧导出清单没有逐预测文件的历史哈希；本次记录其当前 SHA256 并在结束时复核，'
        '不声称据此证明文件从原推理结束以来从未被改动。',
        'metrics.json 包含完整 10×10 AP 和 10×10×4 AR 数组，便于独立复核。', '',
    ]
    return '\n'.join(lines)


def run(args):
    source = load_source_run(args.source_run, args.assets)
    toolkit = verify_toolkit(args.toolkit or default_assets() / 'code/VisDrone2018-DET-toolkit')
    if args.output is None:
        parent = PROJECT / 'outputs'
        parent.mkdir(exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix=f'official_quality_{source["settings"]["split"]}_', dir=parent))
    else:
        output = args.output.resolve()
        output.mkdir(parents=True, exist_ok=False)
    source_paths = [Path(__file__), PROJECT / 'tools/visdrone_official_metrics.py',
                    PROJECT / 'tools/visdrone_metrics.py', PROJECT / 'tools/visdrone_contract.py']
    hashes = {str(p.relative_to(PROJECT)): sha256(p) for p in source_paths}
    metadata = dict(created_utc=datetime.now(timezone.utc).isoformat(),
                    source_run=str(source['source_run']), source_export_settings=source['settings'],
                    source_run_json_sha256=sha256(source['source_run'] / 'run.json'),
                    source_image_manifest_sha256=sha256(source['source_run'] / 'images.jsonl'),
                    split=source['settings']['split'], image_count=len(source['records']),
                    toolkit=toolkit, source_sha256=hashes, prediction_order='unchanged_file_row_order',
                    matlab_parity_verified=False, inference_repeated=False,
                    versions={'python': platform.python_version(), 'numpy': np.__version__, 'pillow': PIL_VERSION},
                    prediction_hash_history='established_at_rescore_start; original export did not hash predictions')
    write_json(output / 'run.json', metadata)
    print(f'Output: {output}', flush=True)
    evaluated, recheck = [], []
    started = time.monotonic()
    with (output / 'images.jsonl').open('w') as manifest:
        for index, record in enumerate(source['records'], 1):
            image = source['dataset'] / 'images' / record['image']
            annotation = source['dataset'] / 'annotations' / record['annotation']
            prediction = source['source_run'] / 'predictions' / record['annotation']
            expected = {image: record['image_sha256'], annotation: record['annotation_sha256'],
                        prediction: sha256(prediction)}
            for path, digest in expected.items():
                if sha256(path) != digest:
                    raise ValueError(f'Input hash differs from source manifest: {path}')
            with Image.open(image) as pixels:
                if pixels.size != (record['width'], record['height']):
                    raise ValueError(f'Image dimensions differ from source manifest: {image}')
            gt, det = parse_annotations(annotation), parse_predictions(prediction)
            if len(det) != record['prediction_count']:
                raise ValueError(f'Prediction row count differs from export: {prediction}')
            gt, det, stats = filter_ignored_regions(gt, det, record['height'], record['width'])
            evaluated.append((gt, det))
            recheck.extend(expected.items())
            saved = dict(record, prediction_sha256=expected[prediction], ignore_filter=stats)
            manifest.write(json.dumps(saved, allow_nan=False) + '\n')
            manifest.flush()
            if index == 1 or index % 100 == 0 or index == len(source['records']):
                print(f'{index}/{len(source["records"])} prediction files loaded; '
                      f'elapsed {time.monotonic() - started:.1f}s', flush=True)
    metrics = evaluate(evaluated)
    # Do not certify a run whose predictions, GT, model manifest, source or
    # official rule files changed while the result was being computed.
    recheck += [(source['source_run'] / 'run.json', metadata['source_run_json_sha256']),
                (source['source_run'] / 'images.jsonl', metadata['source_image_manifest_sha256'])]
    for path, digest in recheck:
        if sha256(path) != digest:
            raise ValueError(f'Input changed during rescoring: {path}')
    if any(sha256(p) != hashes[str(p.relative_to(PROJECT))] for p in source_paths):
        raise ValueError('Evaluator source changed during rescoring')
    if verify_toolkit(args.toolkit or default_assets() / 'code/VisDrone2018-DET-toolkit') != toolkit:
        raise ValueError('Official toolkit changed during rescoring')
    metadata['elapsed_seconds'] = time.monotonic() - started
    write_json(output / 'run.json', metadata)
    write_json(output / 'metrics.json', metrics)
    (output / 'report.md').write_text(make_report(metrics, metadata))
    (output / 'COMPLETE.txt').write_text('PASS: pinned official-source Python-port rescoring; '
                                       'no inference repeated; MATLAB runtime parity not verified.\n')
    print(f'PASS: AP={_percent(metrics["AP"])}%; AP50={_percent(metrics["AP50"])}%')
    print(f'Report: {output / "report.md"}')
    return output


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument('--source-run', type=Path, required=True,
                        help='Completed export directory containing run.json/images.jsonl/predictions/')
    result.add_argument('--output', type=Path, help='New directory; existing records are never overwritten')
    result.add_argument('--assets', type=Path, help='Optional relocated dataset asset root; original hashes must match')
    result.add_argument('--toolkit', type=Path, help='Pinned official toolkit checkout; source hashes must match')
    return result


def main():
    args = parser().parse_args()
    try:
        run(args)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        print(f'FAIL: {error}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
