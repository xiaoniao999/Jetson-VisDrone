#!/usr/bin/env python3
"""Plot V020's measured latency decomposition and two real Systems excerpts.

The waterfall uses unprofiled frame means. The timeline is diagnostic evidence
from separate captures, never a same-frame pair or a throughput measurement.
"""

import argparse
import collections
import json
from pathlib import Path
import sqlite3

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from review_video_nvmm_trace import contains_api, review
from trace_intervals import duration, overlap


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / 'outputs/video_nvmm_20261113_v1'
STAGES = [
    ('source_to_decoded', 'Source to\ndecoded'),
    ('decoded_to_sample', 'Decoded to\nsampling'),
    ('sample_to_batch', 'Sampling to\nbatch'),
    ('batch_preparation', 'Batch\npreparation'),
    ('prepared_wait', 'Prepared\nwait'),
    ('inference', 'Inference\ncall'),
    ('result_delivery', 'Result\ndelivery'),
]
COLORS = dict(gain='#18856d', cost='#c46b31', total='#245b88',
              model='#28669c', input='#db822b', output='#b65159',
              preparation='#53a793', pack='#8958b1', host='#d5dfeb')


def save(figure, prefix, suffix, title, provenance):
    """Embed exact input paths and selected batch IDs in both standalone files."""
    stem = prefix.parent / f'{prefix.name}-{suffix}'
    stem.parent.mkdir(parents=True, exist_ok=True)
    metadata = dict(Title=title, Description=json.dumps(provenance, sort_keys=True))
    for extension in ('png', 'svg'):
        figure.savefig(stem.with_suffix('.' + extension), dpi=240, metadata=metadata)
    plt.close(figure)
    return [str(stem.with_suffix('.' + extension)) for extension in ('png', 'svg')]


def waterfall(analysis_path, prefix):
    analysis = json.loads(analysis_path.read_text())
    groups = analysis['groups']
    cpu, nvmm = (groups[key]['latency_stage_mean_ms'] for key in ('cpu', 'nvmm'))
    means = {key: groups[key]['age_ms']['mean'] for key in ('cpu', 'nvmm')}

    # Additive attribution only makes sense when the continuous stages describe
    # the very same frame population as the total. Do not normalize mismatches.
    for name, stages in [('cpu', cpu), ('nvmm', nvmm)]:
        if abs(sum(stages[key] for key, _ in STAGES) - means[name]) > 1e-6:
            raise ValueError(f'{name}: latency stages do not sum to the reported mean')

    changes = [nvmm[key] - cpu[key] for key, _ in STAGES]
    net = means['nvmm'] - means['cpu']
    figure, axis = plt.subplots(figsize=(14.2, 8.0))
    figure.subplots_adjust(left=.08, right=.97, top=.82, bottom=.27)
    figure.suptitle('Where the mean latency reduction comes from',
                   x=.08, y=.965, ha='left', fontsize=20, fontweight='bold')
    figure.text(.08, .916,
                f"CPU {means['cpu']:.3f} ms  →  NVMM {means['nvmm']:.3f} ms"
                f'     |     Net {net:+.3f} ms ({100 * net / means["cpu"]:+.2f}%)',
                fontsize=14, color=COLORS['total'])
    figure.text(.08, .875,
                'Unprofiled ABBA runs: two 120 s runs per path, four cameras at 15 Hz detection',
                fontsize=11, color='#515c67')

    axis.axhline(0, color='#6e7882', linewidth=.9)
    axis.plot(0, 0, 'o', color=COLORS['total'], markersize=7)
    axis.text(0, .7, 'CPU baseline', ha='center', fontsize=10, fontweight='bold')
    running = 0.0
    for index, change in enumerate(changes, start=1):
        next_value = running + change
        color = COLORS['gain'] if change < 0 else COLORS['cost']
        axis.plot([index - 1 + .32, index - .32], [running, running],
                  color='#a9b0b7', linewidth=.9, linestyle=':')
        axis.bar(index, abs(change), bottom=min(running, next_value), width=.64,
                 color=color, zorder=3)
        # Tiny contributions remain numeric labels, rather than inflated bars.
        label_y = max(running, next_value) + .65
        axis.text(index, label_y, f'{change:+.3f}', ha='center', va='bottom',
                  color=color, fontsize=11, fontweight='bold')
        running = next_value

    last = len(STAGES) + 1
    axis.plot([last - 1 + .32, last - .32], [net, net],
              color='#a9b0b7', linewidth=.9, linestyle=':')
    axis.bar(last, abs(net), bottom=net, width=.64, color=COLORS['total'])
    axis.text(last, net / 2, f'{net:+.3f}\nms', ha='center', va='center',
              color='white', fontsize=12, fontweight='bold')
    axis.text(last, .7, 'NVMM total', ha='center', fontsize=10, fontweight='bold')
    axis.set_xticks(range(last + 1), ['CPU'] + [label for _, label in STAGES] + ['NVMM'])
    axis.set_ylabel('Mean latency change from CPU baseline (ms)', labelpad=10)
    axis.set_ylim(min(0, min(sum(changes[:i]) for i in range(1, len(changes) + 1))) - 2.8, 3)
    axis.set_xlim(-.55, last + .55)
    axis.grid(axis='y', alpha=.17, zorder=0)
    axis.spines[['top', 'right']].set_visible(False)
    axis.legend(handles=[Patch(color=COLORS['gain'], label='Reduces latency'),
                         Patch(color=COLORS['cost'], label='Adds latency')],
                loc='upper center', bbox_to_anchor=(.53, .99), frameon=False, ncol=2)

    # Absolute per-stage values make the change accounting directly reviewable.
    table = axis.table(cellText=[['CPU'] + [f'{cpu[key]:.3f}' for key, _ in STAGES],
                                ['NVMM'] + [f'{nvmm[key]:.3f}' for key, _ in STAGES]],
                       colLabels=['Stage mean (ms)'] + [label.replace('\n', ' ') for _, label in STAGES],
                       cellLoc='center', bbox=[0, -.34, 1, .20])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for (row, _), cell in table.get_celld().items():
        cell.set_edgecolor('#dce1e6')
        cell.set_facecolor('#edf2f7' if row == 0 else 'white')
    figure.text(.08, .055,
                'Continuous timestamp segments sum to each total. Source-to-decoded includes capture and decode; '
                'batch preparation includes host/device waits.', fontsize=9.5, color='#515c67')
    figure.text(.08, .029,
                'This is a measured mean decomposition, not an isolated causal experiment. '
                'Source: outputs/video_nvmm_20261113_v1/analysis.json → groups.',
                fontsize=9.5, color='#515c67')
    provenance = dict(analysis=str(analysis_path), groups=['cpu', 'nvmm'],
                      mean_ms=means, nvmm_minus_cpu_ms=dict(zip([k for k, _ in STAGES], changes)),
                      net_change_ms=net, profiled=False)
    return save(figure, prefix, 'latency-waterfall', 'V020 mean latency decomposition', provenance)


def trace_excerpt(run):
    audit = review(run)
    batches = sorted(audit['graph_batches'], key=lambda row: row['scope_start_ns'])
    # Deterministic middle pair: selection never searches for a favorable gap.
    middle = len(batches) // 2
    selected = batches[middle - 1:middle + 1]
    if (len(selected) != 2 or selected[1]['batch_id'] != selected[0]['batch_id'] + 1 or
            not all(row['expected_kernel_count_matches'] and row['kernels_enclosed_in_scope']
                    for row in selected)):
        raise ValueError(f'{run}: middle pair is not two complete adjacent Graph batches')

    with sqlite3.connect(f'file:{run / "execution.sqlite"}?mode=ro', uri=True) as db:
        db.row_factory = sqlite3.Row
        strings = dict(db.execute('SELECT id,value FROM StringIds'))
        kernels = [dict(row) for row in db.execute('SELECT * FROM CUPTI_ACTIVITY_KIND_KERNEL')]
        apis = [dict(row) for row in db.execute('SELECT * FROM CUPTI_ACTIVITY_KIND_RUNTIME')]
        scopes = [dict(row) for row in db.execute('SELECT * FROM NVTX_EVENTS WHERE end > start')]
    for row in scopes:
        row['label'] = row.get('text') or strings.get(row.get('textId'), '')
    preparations = [row for row in scopes if row['label'] == 'Video/PrepareBatch']
    apis_by_correlation = collections.defaultdict(list)
    for api in apis:
        apis_by_correlation[api['correlationId']].append(api)

    # A CUDA call on the preparation thread is not attributed to inference just
    # because their wall-time scopes overlap. Match the launch thread as well.
    packs = []
    for kernel in kernels:
        if 'packRgba' not in strings[kernel['demangledName']]:
            continue
        candidates = apis_by_correlation[kernel['correlationId']]
        owners = [scope for scope in preparations if len(candidates) == 1 and
                  contains_api(scope, candidates[0])]
        if len(owners) == 1:
            packs.append(dict(kernel, batch_id=owners[0]['uint64Value']))

    correlations = {batch['correlation_id'] for batch in selected}
    model = [row for row in kernels if row['correlationId'] in correlations]
    batch_ids = {batch['batch_id'] for batch in selected}
    copies = [dict(row, start=row['start_ns'], end=row['end_ns'])
              for row in audit['cuda_memcpy_activities'] if row.get('batch_id') in batch_ids]
    origin, end = selected[0]['scope_start_ns'], selected[-1]['scope_end_ns']
    visible_prep = [row for row in preparations if row['start'] < end and row['end'] > origin]
    visible_pack = [row for row in packs if row['start'] < end and row['end'] > origin]
    pair_overlap = overlap([(row['start'], row['end']) for row in visible_pack],
                           [(row['start'], row['end']) for row in model]) / 1e6
    return dict(run=str(run), origin=origin, end=end, batches=selected, model=model,
                preparation=visible_prep, pack=visible_pack, copies=copies,
                actual_pack_model_overlap_ms=pair_overlap,
                collection_limitations=audit['collection_limitations'])


def segments(axis, rows, origin, end, lane, color, height=.56, rasterized=False):
    intervals = [((max(origin, row['start']) - origin) / 1e6,
                  (min(end, row['end']) - max(origin, row['start'])) / 1e6)
                 for row in rows if row['end'] > origin and row['start'] < end]
    # Every rectangle is an actual exported activity interval. Do not fill the
    # envelope between first and last kernels: real device gaps must remain gaps.
    axis.broken_barh(intervals, (lane - height / 2, height), facecolors=color,
                     edgecolors='none', linewidth=0, rasterized=rasterized)


def timeline(cpu_run, nvmm_run, prefix):
    excerpts = [('CPU', trace_excerpt(cpu_run)), ('NVMM', trace_excerpt(nvmm_run))]
    figure, axes = plt.subplots(2, 1, figsize=(14.2, 9.9), sharex=True)
    figure.subplots_adjust(left=.16, right=.975, top=.83, bottom=.18, hspace=.55)
    figure.suptitle('What actually overlaps: two adjacent batches per path',
                   x=.05, y=.965, ha='left', fontsize=19, fontweight='bold')
    figure.text(.05, .919,
                'Separate Nsight Systems captures; each panel starts at its own first InferenceCall (t = 0).',
                fontsize=12, color='#364653')
    figure.text(.05, .885,
                'Middle batches chosen by position, not by speed. These are not paired frames or an unprofiled speed comparison.',
                fontsize=11, color='#515c67')
    max_ms = max((item['end'] - item['origin']) / 1e6 for _, item in excerpts)
    evidence = []
    for axis, (name, item) in zip(axes, excerpts):
        origin, end = item['origin'], item['end']
        batches = item['batches']
        host = [dict(start=row['scope_start_ns'], end=row['scope_end_ns']) for row in batches]
        input_copy = [row for row in item['copies'] if row['direction'] in ('Host-to-Device', 'Device-to-Device')]
        output_copy = [row for row in item['copies'] if row['direction'] == 'Device-to-Host']
        lanes = [('Host InferenceCall', host, COLORS['host']),
                 ('GPU model kernels', item['model'], COLORS['model']),
                 (f'GPU input {"H2D" if name == "CPU" else "D2D"}', input_copy, COLORS['input']),
                 ('GPU output D2H', output_copy, COLORS['output']),
                 ('Host PrepareBatch', item['preparation'], COLORS['preparation']),
                 ('GPU RGBA pack', item['pack'], COLORS['pack'])]
        for index, (_, rows, color) in enumerate(lanes):
            axis.axhspan(index - .4, index + .4, color='#f3f5f7', zorder=0)
            segments(axis, rows, origin, end, index, color,
                     rasterized=index in (1, 5))
        for batch in batches:
            left = (batch['scope_start_ns'] - origin) / 1e6
            right = (batch['scope_end_ns'] - origin) / 1e6
            axis.axvline(left, color='#8794a1', linewidth=.8, linestyle=':')
            axis.text((left + right) / 2, 0, f'Batch {batch["batch_id"]}',
                      ha='center', va='center', fontsize=9.5, color='#23394c')
        for scope in item['preparation']:
            left = max(0, (scope['start'] - origin) / 1e6)
            right = min((end - origin) / 1e6, (scope['end'] - origin) / 1e6)
            axis.text((left + right) / 2, 4, str(scope['uint64Value']),
                      ha='center', va='center', fontsize=8.5, color='#113f35')
        if not item['pack']:
            axis.text(1.2, 5, 'No GPU pack on CPU path', va='center', color='#6f7881', fontsize=9)

        model_union = duration([(row['start'], row['end']) for row in item['model']]) / 1e6
        gaps = sum(row['internal_kernel_gaps_ms'] for row in batches)
        input_ms = sum(row['duration_ms'] for row in input_copy)
        output_ms = sum(row['duration_ms'] for row in output_copy)
        pack_ms = duration([(row['start'], row['end']) for row in item['pack']], (origin, end)) / 1e6
        axis.set_title(f'{name}: batches {batches[0]["batch_id"]}–{batches[1]["batch_id"]}'
                       f'    |    337 model kernels per batch; {model_union:.3f} ms actual kernel union',
                       loc='left', fontsize=11.5, fontweight='bold', pad=11)
        axis.text(0, -.16,
                  f'Two-batch sums: input {input_ms:.3f} ms; D2H {output_ms:.3f} ms; '
                  f'internal model gaps {gaps:.3f} ms'
                  + (f'; pack/model overlap {item["actual_pack_model_overlap_ms"]:.3f} of {pack_ms:.3f} ms pack'
                     if name == 'NVMM' else ''),
                  transform=axis.transAxes, fontsize=9.2, color='#515c67')
        axis.set_yticks(range(len(lanes)), [label for label, _, _ in lanes], fontsize=10)
        axis.set_ylim(len(lanes) - .45, -.55)
        axis.set_xlim(-1, max_ms + 1)
        axis.grid(axis='x', alpha=.18)
        axis.set_axisbelow(True)
        axis.spines[['top', 'right', 'left']].set_visible(False)
        axis.tick_params(axis='y', length=0)
        evidence.append({key: item[key] for key in ('run', 'origin', 'end', 'batches',
                          'actual_pack_model_overlap_ms', 'collection_limitations')})
    axes[-1].set_xlabel('Elapsed wall time from this panel\'s first InferenceCall (ms)', labelpad=26)
    figure.text(.05, .093,
                'Host scopes include waiting and are not CPU busy time. Kernel rectangles use actual start/end timestamps; '
                'narrow gaps may be subpixel.', fontsize=10, color='#515c67')
    figure.text(.05, .064,
                'JPEG hardware and VIC execution are not CUDA activities. Copies shown are the selected batches\' input/output; '
                'GPU pack belongs to overlapping preparation.', fontsize=10, color='#515c67')
    figure.text(.05, .035,
                'Nsight reports collection warnings; the selected Graph batches each have all 337 expected nodes. '
                'Exact coverage does not negate those warnings.', fontsize=10, color='#515c67')
    paths = save(figure, prefix, 'timeline', 'V020 independent Nsight Systems excerpts',
                 dict(diagnostic_only=True, independent_relative_clocks=True,
                      selection='middle adjacent complete Graph batches', excerpts=evidence))
    return paths, evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis', type=Path, default=EXPERIMENT / 'analysis.json')
    parser.add_argument('--cpu-trace', type=Path, default=EXPERIMENT / 'board/cpu_trace_causes')
    parser.add_argument('--nvmm-trace', type=Path, default=EXPERIMENT / 'board/nvmm_trace_causes')
    parser.add_argument('--output-prefix', type=Path,
                        default=ROOT / 'docs/results/video-nvmm-causes-2026-11-13')
    args = parser.parse_args()
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'svg.fonttype': 'none',
                         'font.size': 10, 'axes.labelcolor': '#364653',
                         'xtick.color': '#364653', 'ytick.color': '#364653'})
    files = waterfall(args.analysis.resolve(), args.output_prefix)
    timeline_files, excerpts = timeline(args.cpu_trace.resolve(), args.nvmm_trace.resolve(),
                                       args.output_prefix)
    print(json.dumps(dict(files=files + timeline_files, timeline_excerpts=excerpts), indent=2))


if __name__ == '__main__':
    main()
