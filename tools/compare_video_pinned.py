#!/usr/bin/env python3
"""Compare reviewed pinned-input/result-overlap runs; never launches inference."""
import argparse
import json
from pathlib import Path
import re


def compare(root, history=None):
    modes={m:json.loads((root/f'{m}_review.json').read_text()) for m in ['copy_inline','direct_inline','direct_overlap']}
    expected={'copy_inline':('copy','inline'),'direct_inline':('direct','inline'),'direct_overlap':('direct','overlap')}
    resources={}
    for name,d in modes.items():
        if (d['planned_real_frames'],d['fps_offered'],d['input_window_seconds']) != (876,60,14.6):
            raise ValueError('Expected fixed common four-stream workload')
        if (d['input_mode'],d['result_mode']) != expected[name] or d['diagnostic_first']:
            raise ValueError('Wrong mode or diagnostic exports in performance run')
        run=root/'board'/name
        launch=json.loads((run/'launch.json').read_text())
        lines=(run/'tegrastats.log').read_text().splitlines()
        values={}
        for key,pattern in {'gpu_temperature_c':r'gpu@([\d.]+)C','board_input_power_mw':r'VDD_IN (\d+)mW'}.items():
            samples=[float(m[1]) for line in lines if (m:=re.search(pattern,line))]
            if samples:values[key]=dict(min=min(samples),max=max(samples),sample_mean=sum(samples)/len(samples))
        resources[name]=dict(process=launch['child_resource_observation'],tegrastats_samples=len(lines),sampled_values=values)
    b,d,o=[modes[m] for m in expected]
    def change(new,old):return 100*(new/old-1)
    result=dict(scope='one sequential run per mode, no controlled/repeated formal benchmark',modes=modes,resources=resources,
        model_changed=False,model_accuracy_retested=False,
        improvement=dict(direct_input_fps_percent=change(d['completion_fps_including_drain'],b['completion_fps_including_drain']),
                         result_overlap_fps_percent=change(o['completion_fps_including_drain'],d['completion_fps_including_drain']),
                         total_fps_percent=change(o['completion_fps_including_drain'],b['completion_fps_including_drain']),
                         e2e_p95_reduction_percent=-change(o['stage_ms']['e2e']['p95'],b['stage_ms']['e2e']['p95']),
                         e2e_p99_reduction_percent=-change(o['stage_ms']['e2e']['p99'],b['stage_ms']['e2e']['p99']),
                         backlog_reduction_frames=b['backlog_at_input_window_end']-o['backlog_at_input_window_end']),
        resource_scope='Whole child lifetime including load/warmup/drain; one-second samples; clocks and power policy unchanged')
    if history:
        h=json.loads(history.read_text())
        result['historical_v004_comparison']=dict(fps=h['completion_fps_including_drain'],
            fps_gain_percent=change(o['completion_fps_including_drain'],h['completion_fps_including_drain']),
            note='Context only; use same-session copy_inline as primary baseline')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--history',type=Path)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();result=compare(a.root,a.history)
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result['improvement'],indent=2))

if __name__=='__main__':main()
