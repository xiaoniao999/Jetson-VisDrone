#!/usr/bin/env python3
"""Align existing worker timestamps to show real overlap; no new device run."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from review_video_uvc_stability import csv_records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--comparison', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--near-frame', type=int, default=1440)
    args = parser.parse_args()
    plt.rcParams['font.family'] = ['Noto Sans CJK JP', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    runs = {}
    for mode in ('enqueue', 'graph'):
        result = args.comparison / f'hz15_{mode}' / 'result'
        frames = csv_records(result / 'frames.csv')
        captures = [csv_records(result / f'capture{slot}.csv') for slot in range(4)]
        # Detection frame_id is the capture counter (it includes the primer).
        # Join capture_id to the source tag instead of assuming the two IDs match.
        source_ids = {int(r['capture_id']): int(r['source_frame_id']) for r in captures[0]
                      if r['status'] == 'published'}
        runs[mode] = dict(result=result, frames=frames, captures=captures,
                          targets={source_ids[int(r['frame_id'])]: r for r in frames
                                   if r['stream_id'] == '0' and r['late_result'] == '0'})
    common = set(runs['enqueue']['targets']) & set(runs['graph']['targets'])
    frame = min(common, key=lambda value: abs(value - args.near_frame))
    fig, axes = plt.subplots(2, 1, figsize=(14, 10.4), sharex=True)
    colors = dict(decode='#73a9bd', prepare='#60a77b', infer='#7760a8', result='#d8a052',
                  selected='#f0bf85', prepared='#efb1a6')
    lane_names = ['解码线程 0', '解码线程 1', '解码线程 2', '解码线程 3',
                  '候选等待入批', 'CPU 输入准备', '准备完成后等待', '推理调用（B4）', '主线程结果处理']
    evidence = dict(source_frame_id=frame, stream_id=0, window_ms=[0, 300], modes={},
                    note='One common source frame near 60 seconds; queues are waits, not CPU work. Inference row is synchronous call span, not kernel-only GPU trace.')

    for axis, (mode, run) in zip(axes, runs.items()):
        target = run['targets'][frame]
        origin = int(target['scheduled_release_ns'])
        target_batch = int(target['batch_id'])
        def ms(value):
            return (int(value) - origin) / 1e6
        def bar(lane, begin, end, color, text='', highlight=False, wait=False):
            start, finish = ms(begin), ms(end)
            if finish <= 0 or start >= 300 or finish <= start:
                return
            left, right = max(0, start), min(300, finish)
            axis.barh(lane, right-left, left=left, height=.55, color=color,
                      edgecolor='#202938' if highlight else 'white',
                      linewidth=1.7 if highlight else .6, hatch='///' if wait else None,
                      alpha=1 if highlight else .7, zorder=3)
            if text and right-left > 11:
                axis.text((left+right)/2, lane, text, ha='center', va='center', fontsize=8, zorder=4)
        for slot in range(4):
            packets = run['captures'][slot]
            for packet in packets:
                if packet['status'] != 'published':
                    continue
                highlight = slot == 0 and int(packet['source_frame_id']) == frame
                bar(slot, packet['decode_begin_ns'], packet['decode_end_ns'], colors['decode'],
                    f"帧{packet['source_frame_id']}", highlight)
        selected = int(target['sampled_ns'])
        batch_start = int(target['batch_selected_ns'])
        bar(4, selected, batch_start, colors['selected'],
            f'目标帧等入批 {(batch_start-selected)/1e6:.1f} ms', True, True)
        for batch in csv_records(run['result'] / 'batches.csv'):
            if int(batch['submitted_mask']) == 0:
                continue
            identifier = int(batch['batch_id'])
            highlight = identifier == target_batch
            bar(5, batch['batch_selected_ns'], batch['cpu_prepare_end_ns'], colors['prepare'],
                f'B{identifier}', highlight)
            ready = int(batch['cpu_prepare_end_ns'])
            submit = int(batch['inference_submit_ns'])
            bar(6, ready, submit, colors['prepared'],
                f'B{identifier} 等 {(submit-ready)/1e6:.1f} ms', highlight, True)
            duration = (int(batch['inference_complete_ns']) - submit) / 1e6
            bar(7, submit, batch['inference_complete_ns'], colors['infer'],
                f'B{identifier} · {duration:.1f} ms', highlight)
            # The CSV measures delivery, not the final CSV flush/lease release.
            # Keep this narrow boundary explicit rather than inventing an end time.
            bar(8, batch['result_begin_ns'], batch['last_delivery_ns'], colors['result'],
                highlight=highlight)
        for field in ('batch_selected_ns', 'inference_submit_ns', 'inference_complete_ns'):
            axis.axvline(ms(target[field]), color='#374151', alpha=.25, linestyle=':', linewidth=.8)
        # Connect the target batch through readiness -> wait -> execution -> delivery.
        for x, a, b in [(ms(target['batch_selected_ns']), 4, 5),
                         (ms(target['cpu_prepare_end_ns']), 5, 6),
                         (ms(target['inference_submit_ns']), 6, 7),
                         (ms(target['inference_complete_ns']), 7, 8)]:
            axis.annotate('', xy=(x,b-.28), xytext=(x,a+.28),
                          arrowprops=dict(arrowstyle='->',color='#202938',lw=1),zorder=5)
        delivered = ms(target['result_available_ns'])
        axis.set_title(f'{"原 enqueue" if mode == "enqueue" else "CUDA Graph"}：同一源帧 {frame} → 批 B{target_batch}；该帧交付 {delivered:.2f} ms',
                       loc='left', fontsize=12, pad=10)
        axis.set_yticks(range(9),lane_names)
        axis.set_ylim(8.6,-.7)
        axis.set_xlim(0,300)
        axis.grid(axis='x',alpha=.2,zorder=0)
        axis.tick_params(axis='x',labelbottom=True)
        axis.set_xlabel('相对目标源帧计划释放时刻（ms）；同一竖线表示同一时刻')
        for side in ('top','right','left'):
            axis.spines[side].set_visible(False)
        evidence['modes'][mode] = dict(batch_id=target_batch, capture_frame_id=int(target['frame_id']), source_to_delivery_ms=delivered,
            sampling_tick=int(target['sampling_tick']),
            sampling_at_ms=ms(target['sampled_ns']), prepare_begin_ms=ms(target['batch_selected_ns']),
            prepare_end_ms=ms(target['cpu_prepare_end_ns']), inference_begin_ms=ms(target['inference_submit_ns']),
            inference_end_ms=ms(target['inference_complete_ns']))
    fig.suptitle('真实并行时间线：四路解码 / 输入准备 / 推理 / 结果处理',fontsize=16,fontweight='bold',y=.99)
    handles=[Patch(facecolor=colors[k],label=label) for k,label in
             [('decode','JPEG 解码'),('prepare','CPU 准备'),('infer','推理调用'),('result','结果交付')]]
    handles.append(Patch(facecolor=colors['prepared'],hatch='///',label='斜线：排队等待'))
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.55,.015),ncol=5,frameon=False)
    fig.text(.5,.003,'黑框标出目标帧/批；其他块为相邻任务。单帧差异不代表整轮收益。',ha='center',fontsize=10,color='#4b5563')
    fig.subplots_adjust(left=.145,right=.98,bottom=.10,top=.93,hspace=.37)
    fig.savefig(args.output,dpi=160,facecolor='white',bbox_inches='tight',pad_inches=.2)
    args.output.with_suffix('.json').write_text(json.dumps(evidence,indent=2)+'\n')
    plt.close(fig)
    print(json.dumps(evidence,indent=2))


if __name__ == '__main__':
    main()
