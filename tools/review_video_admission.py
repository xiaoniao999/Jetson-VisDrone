#!/usr/bin/env python3
"""Find near-sample admission opportunities; this is not a policy simulation."""

import argparse
from bisect import bisect_right
from collections import defaultdict
import json
import math
from pathlib import Path

from review_video_latency import distribution
from review_video_uvc_stability import csv_records


def analyze(run, window_ms):
    result = run / "result"
    batches = csv_records(result / "batches.csv")
    batches.sort(key=lambda row: int(row["batch_id"]))
    frames = csv_records(result / "frames.csv")
    samples = [row for row in csv_records(result / "sampling.csv")
               if int(row["selected_mask"]) and not int(row["missed_tick"])]
    samples.sort(key=lambda row: int(row["actual_ns"]))
    sample_times = [int(row["actual_ns"]) for row in samples]

    by_batch = defaultdict(list)
    for frame in frames:
        by_batch[int(frame["batch_id"])].append(frame)
    selected = {(int(row["sampling_tick"]), int(row["slot"])): row
                for row in csv_records(result / "source_frames.csv")
                if int(row["selected"])}

    opportunities = []
    readiness = []
    for previous, batch in zip(batches, batches[1:]):
        admitted = int(batch["batch_selected_ns"])
        ready = int(batch["cpu_prepare_end_ns"])
        previous_end = int(previous["inference_complete_ns"])
        readiness.append((ready - previous_end) / 1e6)
        index = bisect_right(sample_times, admitted)
        if index == len(samples):
            continue
        delta_ms = (sample_times[index] - admitted) / 1e6
        if delta_ms > window_ms:
            continue

        tick = int(samples[index]["tick"])
        batch_id = int(batch["batch_id"])
        advances = []
        for frame in by_batch[batch_id]:
            newer = selected.get((tick, int(frame["slot"])))
            advances.append(None if newer is None else
                            (int(newer["scheduled_release_ns"]) -
                             int(frame["scheduled_release_ns"])) / 1e6)
        slack_ms = (previous_end - ready) / 1e6
        opportunities.append({
            "batch": batch_id,
            "next_sample_ms": delta_ms,
            "actual_ready_slack_ms": slack_ms,
            "prep_ms": (ready - admitted) / 1e6,
            "new_source_advance_ms": advances,
            "retrospective_fits": delta_ms <= slack_ms,
        })

    # A single tail cohort avoids incorrectly adding unrelated stage P99s.
    frames.sort(key=lambda row: int(row["result_available_ns"]) -
                int(row["scheduled_release_ns"]))
    tail = frames[-max(1, math.ceil(len(frames) * .01)):]
    opportunity_ids = {row["batch"] for row in opportunities}
    return {
        "run": str(run),
        "scope": "Retrospective opportunity analysis, not a speedup prediction. "
                 "A changed policy changes future frame choices and timings.",
        "window_ms": window_ms,
        "batches": len(batches),
        "frames": len(frames),
        "within_window_count": len(opportunities),
        "within_window_and_retrospective_slack": sum(
            row["retrospective_fits"] for row in opportunities),
        "slowest_one_percent_frames": len(tail),
        "tail_frames_in_opportunity_batches": sum(
            int(row["batch_id"]) in opportunity_ids for row in tail),
        "ready_relative_to_previous_inference_end_ms": distribution(readiness),
        "rows": opportunities,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--window-ms", type=float, default=6)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.run, args.window_ms)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "rows"}))


if __name__ == "__main__":
    main()
