#!/usr/bin/env python3
"""One correctness check, one short overlap trace, then unprofiled 15 Hz controls."""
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
    run = args.run_dir.resolve()
    run.mkdir(parents=True, exist_ok=False)
    delivery = json.loads(args.delivery.read_text())
    env = os.environ.copy()
    env['LD_PRELOAD'] = delivery['original_verified_board_LD_PRELOAD']
    with (run / 'input_contract.log').open('w') as log:
        subprocess.run([str(args.build.resolve() / 'trt_h2d_contract_test'),
                        delivery['board_engine_already_present'], str(args.inputs.resolve()),
                        str(run / 'input_contract.json')], env=env, stdout=log,
                       stderr=subprocess.STDOUT, check=True)
    print('Input-slot correctness passed', flush=True)
    plan = [('overlap_trace', 'overlap', 20, True),
            ('serial', 'serial', args.seconds, False),
            ('overlap', 'overlap', args.seconds, False),
            ('slots_serial', 'slots-serial', args.seconds, False)]
    (run / 'plan.json').write_text(json.dumps(dict(order=plan, detection_hz=15,
        model_changed=False, jpeg_sampling_changed=False), indent=2)+'\n')
    for name, mode, seconds, trace in plan:
        command = [sys.executable, str(Path(__file__).with_name('run_video_uvc_stability.py'))]
        for key in ('build', 'delivery', 'inputs', 'identity_reference'):
            command += ['--' + key.replace('_', '-'), str(getattr(args,key).resolve())]
        command += ['--run-dir', str(run/name), '--seconds', str(seconds),
                    '--detection-hz', '15', '--execution', 'graph', '--h2d-mode', mode, '--stage-timing']
        if trace:
            command += ['--trace-seconds', '3', '--trace-delay-seconds', '5']
        print(f'Starting {name}: {seconds}s', flush=True)
        subprocess.run(command, check=True)
        if trace:
            subprocess.run([sys.executable, str(Path(__file__).with_name('review_h2d_transfer_trace.py')),
                            '--run-dir', str(run/name), '--output', str(run/'overlap_proof.json')], check=True)


if __name__ == '__main__':
    main()
