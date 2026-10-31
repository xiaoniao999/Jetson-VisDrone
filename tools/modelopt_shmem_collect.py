#!/usr/bin/env python3
"""Paired default/64KiB capacity using the qualified RAW collector."""
import argparse
from pathlib import Path
import modelopt_shmem_study as spec
from modelopt_tactic_collect import collect

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--preflight-only', action='store_true', help='Read and validate actual collection inputs; no inference, sudo or measurement creation')
    args = parser.parse_args()
    spec.validate_staged_inputs(args.study.resolve())
    collect(args, study_spec=spec)
