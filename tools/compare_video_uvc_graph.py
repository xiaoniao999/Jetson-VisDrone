#!/usr/bin/env python3
"""Compare matched same-engine Graph/enqueue runs without mixing V010 history."""
import argparse
import json
from pathlib import Path

from review_video_uvc_capacity import review
from review_video_uvc_stability import require


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads((args.run_dir / 'plan.json').read_text())
    contract = json.loads((args.run_dir / 'graph_contract.json').read_text())
    require(contract['passed'] and contract['graph_enabled'], 'Graph equivalence did not pass')
    rows, identities = [], []
    for hz, execution in plan['order']:
        run = args.run_dir / f'hz{hz}_{execution}'
        row = review(run)
        require(row['execution'] == execution and row['detection_hz_per_stream'] == hz,
                'Requested/actual condition mismatch')
        rows.append(row)
        launch = json.loads((run / 'launch.json').read_text())
        # Reuse launch metadata; do not hash or reevaluate the frozen model again.
        keys = ('engine', 'engine_sha256_reference', 'libraries', 'detector_sha256',
                'sender_sha256', 'inputs_sha256', 'source_fps', 'clip_frames', 'seconds')
        identities.append({key: launch[key] for key in keys})
    require(all(identity == identities[0] for identity in identities),
            'Execution comparison changed another workload/build condition')
    comparisons = []
    for hz in (14, 15):
        enqueue = next(r for r in rows if r['detection_hz_per_stream'] == hz and r['execution'] == 'enqueue')
        graph = next(r for r in rows if r['detection_hz_per_stream'] == hz and r['execution'] == 'graph')
        before, after = enqueue['fresh_input_window_fps'], graph['fresh_input_window_fps']
        comparisons.append(dict(detection_hz_per_stream=hz,
            fresh_fps_delta=after - before, fresh_fps_change_percent=100 * (after / before - 1),
            p95_ms_delta=graph['age_ms']['p95'] - enqueue['age_ms']['p95'],
            p99_ms_delta=graph['age_ms']['p99'] - enqueue['age_ms']['p99'],
            candidate_loss_or_late_delta=graph['candidate_loss_or_late'] - enqueue['candidate_loss_or_late'],
            inference_call_mean_ms_delta=graph['stage_timing']['inference_call']['mean_ms'] -
                                         enqueue['stage_timing']['inference_call']['mean_ms']))
    result = dict(experiment='V011', model_changed=False, model_accuracy_retested=False,
                  plan=plan, equivalence=contract, common_identity=identities[0],
                  steps=rows, comparisons=comparisons,
                  limitation='One 120-second run per condition with reversed order across rates; no long-run or significance claim')
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    for row in rows:
        print(json.dumps({key: row[key] for key in ('execution', 'detection_hz_per_stream',
            'fresh_input_window_fps', 'age_ms', 'candidate_loss_or_late', 'candidate_loss_or_late_percent')}))
    print(json.dumps(dict(comparisons=comparisons)))


if __name__ == '__main__':
    main()
