#!/usr/bin/env python3
"""Create a static trend figure from the completed stability report and RSS samples."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    rows = list(csv.DictReader((args.run / 'resources.csv').open()))
    windows = report['full_minute_windows']
    minutes = [window['window'] + 1 for window in windows]
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), constrained_layout=True)
    for slot in range(4):
        axes[0, 0].plot(minutes, [w['streams'][slot]['fresh_fps'] for w in windows],
                        marker='.', linewidth=1, label=f'Stream {slot}')
        axes[0, 1].plot(minutes, [w['streams'][slot]['all_completed_age']['p99_ms_upper'] for w in windows],
                        marker='.', linewidth=1, label=f'Stream {slot}')
    axes[0, 0].set(title='Fresh results per complete 60s window', ylabel='FPS / stream')
    axes[0, 0].axhline(12, color='black', linestyle=':', linewidth=.8)
    axes[0, 1].set(title='Source-to-result P99 (1ms histogram upper bound)', ylabel='ms')
    t0 = report['input_t0_raw_ns']
    for axis, process in zip(axes[1], ('detector', 'sender')):
        samples = [row for row in rows if row['process'] == process and int(row['raw_ns']) >= t0]
        axis.plot([(int(row['raw_ns']) - t0) / 60e9 for row in samples],
                  [int(row['rss_kib']) / 1024 for row in samples], linewidth=.7)
        axis.axvspan(0, 2, color='gray', alpha=.12, label='Excluded from drift estimate')
        axis.set(title=f'{process.capitalize()} process resident memory', ylabel='MiB RSS')
    for axis in axes.flat:
        axis.set_xlabel('Minutes from t0')
        axis.grid(alpha=.2)
    axes[0, 0].legend(fontsize=8, ncol=2)
    axes[1, 0].legend(fontsize=8)
    fig.suptitle('Four virtual V4L2 MJPEG streams: 24 Hz source, 12 Hz detection, unchanged model')
    fig.savefig(args.output, dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    main()
