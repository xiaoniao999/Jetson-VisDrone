#!/usr/bin/env python3
"""Summarize already-reviewed four-stream preparation observations; no GPU work."""
import argparse
import json
from pathlib import Path
import re


def compare(root, history):
    modes = {m:json.loads((root / f'{m}_review.json').read_text()) for m in ['baseline','reuse','overlap']}
    b, r, o = [modes[m] for m in ['baseline','reuse','overlap']]
    for d in modes.values():
        if (d['planned_real_frames'],d['fps_offered'],d['input_window_seconds']) != (876,60,14.6):
            raise ValueError('Comparison requires the declared common 4x219/15FPS workload')
        if d['diagnostic_first']:
            raise ValueError('Do not compare diagnostic exports as performance runs')
    def gain(new, old): return 100*(new/old-1)
    resources = {}
    for mode in modes:
        run=root/'board'/f'four_{mode}'
        launch=json.loads((run/'launch.json').read_text())
        lines=(run/'tegrastats.log').read_text().splitlines()
        samples={}
        for name, pattern in {'gpu_temperature_c':r'gpu@([\d.]+)C',
                              'system_ram_mb':r'RAM (\d+)/', 'board_input_power_mw':r'VDD_IN (\d+)mW'}.items():
            values=[float(m[1]) for line in lines if (m:=re.search(pattern,line))]
            if values:
                samples[name]=dict(min=min(values),max=max(values),sample_mean=sum(values)/len(values))
        resources[mode]=dict(process=launch['child_resource_observation'],tegrastats_samples=len(lines),sampled_values=samples)
    result=dict(scope='one sequential observation per mode; not controlled or repeated formal benchmark',
                offered_fps=60,frames_per_stream=219,model_changed=False,accuracy_retested=False,
                modes=modes,resources=resources,
                improvement=dict(fps_percent_overlap_vs_baseline=gain(o['completion_fps_including_drain'],b['completion_fps_including_drain']),
                                 fps_percent_reuse_vs_baseline=gain(r['completion_fps_including_drain'],b['completion_fps_including_drain']),
                                 fps_percent_overlap_vs_reuse=gain(o['completion_fps_including_drain'],r['completion_fps_including_drain']),
                                 e2e_p95_reduction_percent=-gain(o['stage_ms']['e2e']['p95'],b['stage_ms']['e2e']['p95']),
                                 e2e_p99_reduction_percent=-gain(o['stage_ms']['e2e']['p99'],b['stage_ms']['e2e']['p99']),
                                 cpu_prepare_reuse_reduction_percent=-gain(r['batch_stage_ms']['cpu_prepare']['mean'],b['batch_stage_ms']['cpu_prepare']['mean']),
                                 backlog_reduction_frames=b['backlog_at_input_window_end']-o['backlog_at_input_window_end']),
                resource_scope='whole child lifetime including load/warmup/drain; no power/clock controls; GPU MHz and EMC not present',
                conclusion='Adopt overlap: faster completion and lower E2E, all real frames delivered, still overload at 60 offered FPS')
    if history:
        h=json.loads(history.read_text())
        result['historical_v003_comparison']=dict(fps=h['completion_fps_including_drain'],
            overlap_fps_gain_percent=gain(o['completion_fps_including_drain'],h['completion_fps_including_drain']),
            note='Earlier session, contextual only; primary comparison is same-session baseline')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--history',type=Path)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    result=compare(args.root,args.history)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result['improvement'],indent=2))

if __name__=='__main__':
    main()
