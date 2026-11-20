#!/usr/bin/env python3
"""Sequential capacity ladder; identical 24 Hz sources and TTLs at every step."""
import argparse
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('build', 'delivery', 'inputs', 'identity-reference', 'run-dir'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--seconds', type=int, default=120)
    parser.add_argument('--rates', type=int, nargs='+', default=[12, 14, 15])
    args = parser.parse_args()
    if not 60 <= args.seconds <= 86400 or any(not 1 <= hz <= 24 for hz in args.rates):
        parser.error('Requires 60..86400 seconds and 1..24 Hz rates')
    args.run_dir.mkdir(parents=True, exist_ok=True)
    for hz in args.rates:
        # Each launcher waits for both processes to exit before reopening devices.
        command = [sys.executable, str(Path(__file__).with_name('run_video_uvc_stability.py'))]
        for key in ('build', 'delivery', 'inputs', 'identity_reference'):
            command += ['--' + key.replace('_', '-'), str(getattr(args, key).resolve())]
        command += ['--run-dir', str((args.run_dir / f'hz{hz}').resolve()),
                    '--seconds', str(args.seconds), '--detection-hz', str(hz), '--stage-timing']
        print(f'Starting four x {hz} Hz, {args.seconds} seconds', flush=True)
        subprocess.run(command, check=True)


if __name__ == '__main__':
    main()
