#!/usr/bin/env python3
"""Same-engine execution comparison with alternating order at 14 and 15 Hz."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('build', 'delivery', 'inputs', 'identity-reference', 'run-dir'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--seconds', type=int, default=120)
    args = parser.parse_args()
    if not 60 <= args.seconds <= 86400:
        parser.error('Duration must be 60..86400 seconds')
    run = args.run_dir.resolve()
    run.mkdir(parents=True, exist_ok=False)
    order = [(14, 'enqueue'), (14, 'graph'), (15, 'graph'), (15, 'enqueue')]
    (run / 'plan.json').write_text(json.dumps(dict(
        seconds=args.seconds, order=order, source_fps=24, model_changed=False,
        repetitions_per_condition=1, warmup_enqueue_batches=5,
        warmup_selected_mode_batches=2), indent=2) + '\n')

    # A small execution-path equivalence check, not a dataset/AP evaluation.
    # Failure aborts the comparison, so a broken graph cannot yield a speed claim.
    delivery = json.loads(args.delivery.read_text())
    env = os.environ.copy()
    env['LD_PRELOAD'] = delivery['original_verified_board_LD_PRELOAD']
    with (run / 'graph_contract.log').open('w') as log:
        subprocess.run([str(args.build.resolve() / 'trt_graph_contract_test'),
                        delivery['board_engine_already_present'], str(args.inputs.resolve()),
                        str(run / 'graph_contract.json')], env=env, stdout=log,
                       stderr=subprocess.STDOUT, check=True)
    print('Alternating-input Graph equivalence passed', flush=True)

    for hz, execution in order:
        command = [sys.executable, str(Path(__file__).with_name('run_video_uvc_stability.py'))]
        for key in ('build', 'delivery', 'inputs', 'identity_reference'):
            command += ['--' + key.replace('_', '-'), str(getattr(args, key).resolve())]
        command += ['--run-dir', str(run / f'hz{hz}_{execution}'), '--seconds', str(args.seconds),
                    '--detection-hz', str(hz), '--execution', execution, '--stage-timing']
        print(f'Starting four x {hz} Hz / {execution}, {args.seconds} seconds', flush=True)
        subprocess.run(command, check=True)


if __name__ == '__main__':
    main()
