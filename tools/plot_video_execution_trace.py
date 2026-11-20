#!/usr/bin/env python3
"""Small wall-time excerpt of the recorded trace, with no profiling rerun."""
import argparse
from pathlib import Path
import sqlite3
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sqlite', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    connection = sqlite3.connect(args.sqlite)
    connection.row_factory = sqlite3.Row
    rows = [dict(r) for r in connection.execute('SELECT * FROM NVTX_EVENTS WHERE end>start')]
    origin = next(r['start'] for r in rows if r['text'] == 'Video/TraceWindow')
    left, right = origin + 3_000_000_000, origin + 3_240_000_000
    lanes = []
    jpeg_tids = sorted({r['globalTid'] for r in rows if r['text'] == 'Video/JpegDecode'})
    for i, tid in enumerate(jpeg_tids):
        lanes.append((f'JPEG worker {i}', [r for r in rows if r['text'] == 'Video/JpegDecode' and r['globalTid'] == tid], '#f1a340'))
    for name, label, color in [('Video/PrepareBatch','Input preparation','#4c9f70'),
        ('Video/InferenceCall','Host inference call (mostly waiting)','#b3cde3'),
        ('Video/ResultBatch','Result processing','#9370b5')]:
        lanes.append((label, [r for r in rows if r['text'] == name], color))
    kernels = [dict(r) for r in connection.execute('SELECT start,end FROM CUPTI_ACTIVITY_KIND_KERNEL')]
    copies = [dict(r) for r in connection.execute('SELECT start,end FROM CUPTI_ACTIVITY_KIND_MEMCPY')]
    lanes.append(('GPU kernels',kernels,'#2166ac'))
    lanes.append(('GPU copies',copies,'#c51b7d'))
    figure, axis = plt.subplots(figsize=(13, 6.4))
    for index,(label, records, color) in enumerate(lanes):
        pieces=[((max(left,r['start'])-left)/1e6,(min(right,r['end'])-max(left,r['start']))/1e6)
                for r in records if r['end']>left and r['start']<right]
        axis.broken_barh(pieces,(index-.34,.68),facecolors=color)
    axis.set_yticks(range(len(lanes)),[lane[0] for lane in lanes])
    axis.invert_yaxis()
    axis.set_xlim(0,(right-left)/1e6)
    axis.set_xlabel('Wall time within excerpt (ms)')
    axis.set_title('Four-camera 15 Hz Graph trace: GPU execution overlaps CPU video work\n'
                   '240 ms excerpt, starting 3 s into capture; host ranges are wall time, not CPU busy time')
    axis.grid(axis='x',alpha=.2)
    figure.tight_layout()
    figure.savefig(args.output,dpi=160)
    plt.close(figure)


if __name__ == '__main__':
    main()
