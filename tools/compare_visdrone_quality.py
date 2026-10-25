#!/usr/bin/env python3
"""Compare full-split official-source quality scores with matching input/model/candidate contracts."""
import argparse
import json
from pathlib import Path
import sys

from trt_quality import COUNTS, new_output, read_json, require
from visdrone_contract import sha256, write_json
from visdrone_official_metrics import PROTOCOL, SOURCE_COMMIT

KEYS = ('AP', 'AP50', 'AP75', 'AR1', 'AR10', 'AR100', 'AR500')


def runtime_label(run):
    if not run.get('engine'):
        return 'ONNX CPU'
    profile = run.get('engine', {}).get('build_profile')
    return {'fp32_io_no_tf32': 'TensorRT FP32',
            'fp16_mixed_fp32_io_no_tf32': 'TensorRT mixed FP16'}.get(profile, 'TensorRT')


def load_quality(path):
    root = Path(path).resolve()
    require((root / 'COMPLETE.txt').is_file(), 'A completed full-split score is required; smoke scores are excluded')
    run, metrics = read_json(root / 'run.json'), read_json(root / 'metrics.json')
    settings = run.get('source_export_settings', run)
    count = COUNTS.get(run.get('split'))
    require(count is not None and settings.get('scope') == 'full_split'
            and metrics['image_count'] == run['image_count'] == count
            and settings.get('candidate_cap_hit_images') == 0, 'Incomplete split or truncated candidate export')
    require(metrics['protocol'] == PROTOCOL and metrics['source_commit'] == SOURCE_COMMIT
            and metrics['matlab_parity_verified'] is False, 'Different or unrecognized metric protocol')
    records = [json.loads(line) for line in (root / 'images.jsonl').read_text().splitlines()]
    require(len(records) == count and len({r['image'] for r in records}) == count, 'Manifest is incomplete or duplicated')
    fingerprints = {r['image']: {k: r[k] for k in ('annotation', 'image_sha256', 'annotation_sha256', 'width', 'height')}
                    for r in records}
    return root, run, settings, metrics, fingerprints


def compare(args):
    ref, rr, rs, rm, ri = load_quality(args.reference)
    candidate, cr, cs, cm, ci = load_quality(args.candidate)
    require(rr['split'] == cr['split'] and ri == ci, 'Image/GT set, dimensions or hashes differ')
    for key in ('head', 'confidence', 'nms_iou', 'max_detections'):
        require(rs[key] == cs[key], f'Candidate/postprocess setting differs: {key}')
    require(rs['contract'] == cs['contract'], 'Source ONNX hash, shape or class order differs')
    require(rm['class_occurrence_counts'] == cm['class_occurrence_counts']
            and rm['class_weights'] == cm['class_weights'], 'Official aggregation weights differ')
    delta = {key: (cm[key] - rm[key]) * 100 for key in KEYS}
    per_class = {category: dict(name=rm['per_class'][category]['name'], **{
        key: (cm['per_class'][category][key] - rm['per_class'][category][key]) * 100
        for key in KEYS}) for category in rm['per_class']}
    within = None if args.max_ap_delta_pp is None else abs(delta['AP']) <= args.max_ap_delta_pp
    reference_label, candidate_label = runtime_label(rr), runtime_label(cr)
    summary = dict(split=rr['split'], image_count=len(ri), protocol=PROTOCOL,
                   matlab_parity_verified=False, metric_units='fraction', delta_units='percentage_points',
                   reference={k: rm[k] for k in KEYS}, candidate={k: cm[k] for k in KEYS},
                   candidate_minus_reference_pp=delta, per_class_delta_pp=per_class,
                   max_abs_ap_delta_pp=args.max_ap_delta_pp, within_requested_ap_tolerance=within,
                   acceptance='comparison_only_no_accuracy_threshold' if within is None else ('pass' if within else 'review_required'),
                   reference_label=reference_label, candidate_label=candidate_label,
                   reference_engine=rr.get('engine'), candidate_engine=cr.get('engine'),
                   evidence_sha256={label: {name: sha256(root / name) for name in ('run.json', 'metrics.json', 'images.jsonl')}
                                    for label, root in (('reference', ref), ('candidate', candidate))})
    output = new_output(args.output)
    write_json(output / 'summary.json', summary)
    lines = [f'# {reference_label} / {candidate_label} quality comparison', '',
             f'Split: **{rr["split"]}**; identical {len(ri)} image/GT hashes, source ONNX and candidate settings.',
             f'Protocol: `{PROTOCOL}`; MATLAB runtime parity has not been verified.',
             'Deltas are candidate minus reference, in percentage points. This is not a performance benchmark.', '',
             f'| Metric | {reference_label} (%) | {candidate_label} (%) | Delta (pp) |', '|---|---:|---:|---:|']
    for key in KEYS:
        lines.append(f'| {key} | {rm[key]*100:.6f} | {cm[key]*100:.6f} | {delta[key]:+.6f} |')
    lines += ['', '| Class | AP delta (pp) | AP50 delta (pp) |', '|---|---:|---:|']
    for row in per_class.values():
        lines.append(f'| {row["name"]} | {row["AP"]:+.6f} | {row["AP50"]:+.6f} |')
    lines += ['', f'Acceptance: `{summary["acceptance"]}`. No accuracy acceptance is inferred when no tolerance was requested.']
    (output / 'report.md').write_text('\n'.join(lines) + '\n')
    marker = 'REVIEW_REQUIRED.txt' if within is False else 'COMPARISON_COMPLETE.txt'
    (output / marker).write_text(summary['acceptance'] + '\n')
    print(f'{summary["acceptance"]}: {output / "report.md"}')
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-ap-delta-pp', type=float, help='Optional explicit absolute AP tolerance in percentage points')
    args = parser.parse_args()
    if args.max_ap_delta_pp is not None and not (0 <= args.max_ap_delta_pp < float('inf')):
        parser.error('--max-ap-delta-pp must be finite and nonnegative')
    try:
        output = compare(args)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        print(f'FAIL: {error}', file=sys.stderr)
        return 1
    return 2 if (output / 'REVIEW_REQUIRED.txt').is_file() else 0


if __name__ == '__main__':
    sys.exit(main())
