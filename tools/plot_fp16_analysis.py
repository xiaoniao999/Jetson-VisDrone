#!/usr/bin/env python3
"""Plot saved structure counts and actual historical request data, without running inference."""
import argparse
import csv
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    root = args.directory
    structure = json.loads((root / 'structure/analysis.json').read_text())
    baseline = json.loads((root / 'baseline/baseline.json').read_text())
    target = root / 'figures'
    target.mkdir(exist_ok=False)
    os.environ.setdefault('MPLCONFIGDIR', str(target / '.matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    layers = structure['layers']
    labels = [f'{v["index"]} {v["type"]}' for v in layers]
    fig, axes = plt.subplots(1, 2, figsize=(14, 9), layout='constrained', sharey=True)
    axes[0].barh(labels, [v['inference_flops']/1e9 for v in layers], color='#2878a0')
    axes[1].barh(labels, [v['inference_parameters']/1e6 for v in layers], color='#cb723b')
    axes[0].invert_yaxis()
    axes[0].set_xlabel('Conv + MatMul GFLOPs (2 FLOPs / MAC)')
    axes[1].set_xlabel('Parameters (millions)')
    axes[0].set_title('Counted operations by deployed module')
    axes[1].set_title('Fused inference parameter count')
    for ax in axes:
        ax.grid(axis='x', alpha=.2)
        ax.set_axisbelow(True)
    fig.suptitle('YOLO26x / VisDrone | batch 1, 640 x 640\n'
                 'Static analysis: excludes activation, softmax, pooling, resize, copies and decode; not GPU latency')
    for suffix in ('png', 'svg'):
        fig.savefig(target / f'model_modules.{suffix}', dpi=160)
    plt.close(fig)
    with (root / 'baseline/requests.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    metrics = baseline['metrics']
    means = [metrics['inference_ms']['mean_ms'], metrics['decode_ms']['mean_ms']]
    means.append(metrics['request_ms']['mean_ms'] - sum(means))
    axes[0].bar(['TRT inference', 'Read/decode JPEG', 'Other pipeline work'], means,
                color=['#2878a0', '#cb723b', '#77a67b'])
    axes[0].set_ylabel('Mean milliseconds per request')
    axes[0].set_title('Non-overlapping broad scopes')
    for i, value in enumerate(means):
        axes[0].text(i, value + .4, f'{value:.3f}', ha='center')
    for key, label in [('request_ms', 'End to end'), ('inference_ms', 'TRT event bracket')]:
        axes[1].hist([float(r[key]) for r in rows], bins=40, alpha=.6, label=label)
    axes[1].set_xlabel('Latency (ms)')
    axes[1].set_ylabel('Requests')
    axes[1].set_title('800 actual requests; two rounds')
    axes[1].legend()
    for ax in axes:
        ax.grid(axis='y', alpha=.2)
        ax.set_axisbelow(True)
    resources = baseline['resource_metrics']
    def triple(key):
        m = resources[key]
        return f'{m["minimum"]:.3f}/{m["mean"]:.3f}/{m["maximum"]:.3f}'
    fig.suptitle(f'Existing mixed FP16 engine | measured {baseline["measurement_date"]}, reanalyzed {baseline["analysis_date"]}\n'
                 'Orin, batch 1, 640 x 640, 16 JPEGs, 50 warmups/round; 25W mode; not video FPS')
    fig.text(.5, .02, 'Measured min/mean/max: CPU C ' + triple('cpu_temperature_c') +
        '; GPU C ' + triple('gpu_temperature_c') + '; board W ' + triple('board_power_w') + '\n'
        f'Observed MHz: CPU {resources["cpu_mhz_min"]["minimum"]:.0f}-{resources["cpu_mhz_max"]["maximum"]:.0f}, '
        f'GPU {resources["gpu_mhz_min"]["minimum"]:.0f}-{resources["gpu_mhz_max"]["maximum"]:.0f}, '
        f'EMC {resources["emc_mhz"]["minimum"]:.0f}-{resources["emc_mhz"]["maximum"]:.0f}; '
        'telemetry 100 ms, timestamps 1 s; no frequency-lock claim',
        ha='center', fontsize=9)
    fig.tight_layout(rect=[0, .09, 1, .89])
    for suffix in ('png', 'svg'):
        fig.savefig(target / f'fp16_baseline.{suffix}', dpi=160)
    plt.close(fig)
    print(f'PASS: structure and measured-baseline plots saved: {target}')


if __name__ == '__main__':
    main()
