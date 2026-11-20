#!/usr/bin/env python3
"""Explain end-to-end age with contiguous per-frame stages, not summed P99s."""

import argparse
import json
import math
from pathlib import Path
import statistics

from review_video_uvc_capacity import review
from review_video_uvc_stability import csv_records


STAGES = (
    ("source_to_decoded", "scheduled_release_ns", "read_end_ns"),
    ("decoded_to_sample", "read_end_ns", "sampled_ns"),
    ("sample_to_batch", "sampled_ns", "batch_selected_ns"),
    ("batch_preparation", "batch_selected_ns", "cpu_prepare_end_ns"),
    ("prepared_wait", "cpu_prepare_end_ns", "inference_submit_ns"),
    ("inference", "inference_submit_ns", "inference_complete_ns"),
    ("result_delivery", "inference_complete_ns", "result_available_ns"),
)


def distribution(values):
    values = sorted(values)
    if not values:
        return None
    return {
        "count": len(values),
        "mean": statistics.mean(values),
        "p50": statistics.median(values),
        "p95": values[math.ceil(len(values) * 0.95) - 1],
        "p99": values[math.ceil(len(values) * 0.99) - 1],
        "max": values[-1],
    }


def analyze(run):
    result = review(run)
    launch = json.loads((run / "launch.json").read_text())
    summary = json.loads((run / "result/summary.json").read_text())
    frames = csv_records(run / "result/frames.csv")
    frames.sort(key=lambda row: int(row["result_available_ns"]) - int(row["scheduled_release_ns"]))
    tail = frames[-max(1, math.ceil(len(frames) * 0.01)):]

    result["name"] = run.name
    result["prepare_policy"] = summary.get("prepare_policy", "eager")
    result["prepare_margin_ms"] = summary.get("prepare_margin_ms")
    result["normalize_mode"] = summary.get("normalize_mode", "divide")
    result["prepare_workers"] = summary.get("prepare_workers", 1)
    result["h2d_mode"] = summary["h2d_mode"]
    result["detector_sha256"] = launch["detector_sha256"]
    result["latency_stages_ms"] = {}
    for name, begin, end in STAGES:
        ages = [(int(row[end]) - int(row[begin])) / 1e6 for row in frames]
        result["latency_stages_ms"][name] = distribution(ages)

    # The same tail cohort is used for every stage, so these MEANS can be
    # added. Independent per-stage percentiles describe different frames.
    result["slowest_one_percent_stage_means_ms"] = {
        name: statistics.mean((int(row[end]) - int(row[begin])) / 1e6 for row in tail)
        for name, begin, end in STAGES
    }
    result["slowest_one_percent_count"] = len(tail)

    batches = csv_records(run / "result/batches.csv")
    batches = [row for row in batches if int(row["inference_submit_ns"]) > 0]
    gaps = []
    readiness = []
    for previous, current in zip(batches, batches[1:]):
        finished = int(previous["inference_complete_ns"])
        gaps.append((int(current["inference_submit_ns"]) - finished) / 1e6)
        readiness.append((int(current["cpu_prepare_end_ns"]) - finished) / 1e6)
    result["inference_gap_ms"] = distribution(gaps)
    result["ready_relative_to_previous_inference_end_ms"] = distribution(readiness)
    result["ready_after_previous_inference_count"] = sum(value > 0 for value in readiness)
    result["measurement"] = "unprofiled; full retained CSV; same source age and JSONL delivery boundary"
    if launch["trace_seconds"]:
        raise ValueError("Do not mix a profiled diagnostic into latency comparison")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--experiment", default="V014")
    args = parser.parse_args()
    rows = [analyze(run) for run in args.runs]
    args.output.write_text(json.dumps({"experiment": args.experiment, "runs": rows}, indent=2) + "\n")
    for row in rows:
        print(json.dumps({key: row[key] for key in (
            "name", "fresh_input_window_fps", "age_ms", "candidate_loss_or_late",
            "inference_gap_ms", "ready_after_previous_inference_count",
        )}))


if __name__ == "__main__":
    main()
