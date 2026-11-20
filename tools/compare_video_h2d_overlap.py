#!/usr/bin/env python3
"""Compare original and matched dual-slot serial controls against H2D prefetch."""
import argparse
import json
from pathlib import Path

from review_video_uvc_capacity import review
from review_video_uvc_stability import csv_records, require


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--overlap-run', default='overlap')
    args = parser.parse_args()
    correctness = json.loads((args.run_dir/'input_contract.json').read_text())
    proof = json.loads((args.run_dir/'overlap_proof.json').read_text())
    require(correctness['passed'] and proof['passed'], 'Correctness/overlap proof missing')
    rows, identities = [], []
    for name in ('serial','overlap','slots_serial'):
        run = args.run_dir/(args.overlap_run if name == 'overlap' else name)
        row = review(run)
        launch = json.loads((run/'launch.json').read_text())
        summary = json.loads((run/'result/summary.json').read_text())
        require(launch['trace_seconds'] == 0 and summary['detection_fps'] == 15,
                'Performance run is profiled or at the wrong sampling rate')
        require(summary['h2d_mode'] == launch['h2d_mode'], 'H2D mode mismatch')
        batches = csv_records(run/'result/batches.csv')
        row.update(name=name, h2d_mode=summary['h2d_mode'], contexts=summary['contexts'],
                   max_inflight_inference=summary['max_inflight_inference'],
                   repaired_batches=sum(int(r['upload_repaired']) for r in batches))
        rows.append(row)
        keys=('engine','engine_sha256_reference','libraries','detector_sha256','sender_sha256',
              'inputs_sha256','source_fps','clip_frames','seconds','execution')
        identities.append({k:launch[k] for k in keys})
    require(all(i == identities[0] for i in identities), 'Comparison changed model/build/input conditions')
    candidate = next(r for r in rows if r['name']=='overlap')
    comparisons=[]
    for reference in rows:
        if reference is candidate:
            continue
        comparisons.append(dict(reference=reference['name'],
            fps_delta=candidate['fresh_input_window_fps']-reference['fresh_input_window_fps'],
            fps_change_percent=100*(candidate['fresh_input_window_fps']/reference['fresh_input_window_fps']-1),
            p99_ms_delta=candidate['age_ms']['p99']-reference['age_ms']['p99'],
            candidate_loss_delta=candidate['candidate_loss_or_late']-reference['candidate_loss_or_late'],
            inference_call_ms_delta=candidate['stage_timing']['inference_call']['mean_ms']-
                                    reference['stage_timing']['inference_call']['mean_ms'],
            gpu_inference_event_ms_delta=candidate['stage_timing']['gpu_inference_event']['mean_ms']-
                                         reference['stage_timing']['gpu_inference_event']['mean_ms']))
    result=dict(experiment='V013',model_changed=False,jpeg_sampling_changed=False,
        correctness=correctness, overlap_proof=proof, steps=rows, comparisons=comparisons,
        common_identity=identities[0], limitation='One 120s run per mode; dual-slot serial isolates resource/layout cost, not thermal order effects')
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    for row in rows:
        print(json.dumps({k:row[k] for k in ('name','contexts','fresh_input_window_fps','age_ms',
            'candidate_loss_or_late','candidate_loss_or_late_percent','repaired_batches')}))
    print(json.dumps(comparisons))


if __name__=='__main__':
    main()
