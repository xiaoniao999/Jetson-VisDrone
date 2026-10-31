#!/usr/bin/env python3
"""Separate bounded shared-memory candidate diagnostics after formal RAW audit."""
import argparse
from pathlib import Path
from modelopt_counter_retry import collect, audit

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path)
    parser.add_argument('--study', type=Path)
    parser.add_argument('--retry', type=Path)
    parser.add_argument('--audit', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.audit:
        audit(args.audit.resolve(), args.output.resolve())
    else:
        collect(args.project.resolve(), args.study.resolve(), args.retry.resolve(),
                scope='native_shmem_paired_counters_no_formal_rerun')
