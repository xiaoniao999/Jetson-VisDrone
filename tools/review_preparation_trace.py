#!/usr/bin/env python3
"""Join preparation and GPU work by NVTX batch ID; visualize admission timing."""

import argparse
import collections
import json
from pathlib import Path
import sqlite3

from review_video_latency import distribution
from trace_intervals import duration, overlap


def analyze(run):
    connection = sqlite3.connect(f"file:{run / 'execution.sqlite'}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    strings = dict(connection.execute("SELECT id,value FROM StringIds"))
    ranges = [dict(row) for row in connection.execute("SELECT * FROM NVTX_EVENTS WHERE end>start")]
    for row in ranges:
        row["label"] = row["text"] or strings.get(row["textId"], "")
    window = next(row for row in ranges if row["label"] == "Video/TraceWindow")
    bounds = window["start"], window["end"]
    inference = sorted(
        (row for row in ranges if row["label"] == "Video/InferenceCall"
         and bounds[0] <= row["start"] and row["end"] <= bounds[1]),
        key=lambda row: row["start"],
    )
    preparation = {row["uint64Value"]: row for row in ranges if row["label"] == "Video/PrepareBatch"}
    pacing = {row["uint64Value"]: row for row in ranges if row["label"] == "Video/PreparationPace"}
    slots = collections.defaultdict(list)
    for row in ranges:
        if (row["label"] == "Video/PreprocessSlot" and bounds[0] <= row["start"]
                and row["end"] <= bounds[1]):
            slots[row["uint64Value"] // 4].append(row)
    apis = [dict(row) for row in connection.execute("SELECT * FROM CUPTI_ACTIVITY_KIND_RUNTIME")
            if "cudaGraphLaunch" in strings[row["nameId"]]]
    kernels = collections.defaultdict(list)
    for row in connection.execute("SELECT * FROM CUPTI_ACTIVITY_KIND_KERNEL"):
        kernels[row["correlationId"]].append((row["start"], row["end"]))

    batches = []
    for current in inference:
        calls = [api for api in apis if api["globalTid"] == current["globalTid"]
                 and current["start"] <= api["start"] and api["end"] <= current["end"]]
        if len(calls) != 1 or not kernels[calls[0]["correlationId"]]:
            raise ValueError("A complete inference scope lacks an unambiguous Graph/kernel mapping")
        batch_id = current["uint64Value"]
        prep = preparation.get(batch_id)
        pace = pacing.get(batch_id)
        batches.append({
            "batch": batch_id,
            "inference": [current["start"], current["end"]],
            "preparation": [prep["start"], prep["end"]] if prep else None,
            "pacing": [pace["start"], pace["end"]] if pace else None,
            "kernels": kernels[calls[0]["correlationId"]],
        })

    matched = []
    for previous, current in zip(batches, batches[1:]):
        prep = current["preparation"]
        if prep is None or current["batch"] != previous["batch"] + 1:
            continue
        if not bounds[0] <= prep[0] <= prep[1] <= bounds[1]:
            continue
        matched.append({
            "batch": current["batch"],
            "preparation_start_after_previous_inference_start_ms":
                (prep[0] - previous["inference"][0]) / 1e6,
            "prepared_wait_ms": (current["inference"][0] - prep[1]) / 1e6,
            "preparation_ms": (prep[1] - prep[0]) / 1e6,
            "preparation_overlapping_previous_kernels_ms": overlap([prep], previous["kernels"]) / 1e6,
            "kernel_gap_ms": (min(start for start, end in current["kernels"])
                              - max(end for start, end in previous["kernels"])) / 1e6,
        })
    if not matched:
        raise ValueError("No consecutive batches with preparation scopes in capture window")
    intervals = [interval for row in batches for interval in row["kernels"]]
    parallelism = []
    worker_threads = set()
    peak_parallel = 0
    for batch_slots in slots.values():
        if len(batch_slots) != 4:
            continue
        spans = [(row["start"], row["end"]) for row in batch_slots]
        worker_threads.update(row["globalTid"] for row in batch_slots)
        parallelism.append(sum(end - start for start, end in spans) / duration(spans))
        active = 0
        for at, delta in sorted([(start, 1) for start, end in spans]
                                + [(end, -1) for start, end in spans]):
            active += delta
            peak_parallel = max(peak_parallel, active)
    result = {
        "run": str(run), "diagnostic_only": True,
        "trace_seconds": (bounds[1] - bounds[0]) / 1e9,
        "complete_inference_ranges": len(batches),
        "matched_preparation_batches": len(matched),
        "kernel_union_ms": duration(intervals) / 1e6,
        "kernel_coverage_percent": 100 * duration(intervals) / (bounds[1] - bounds[0]),
        "metrics": {key: distribution([row[key] for row in matched])
                    for key in matched[0] if key != "batch"},
        "matched": matched,
        "batches": batches,
        "slot_parallelism": {
            "complete_four_slot_batches": len(parallelism),
            "wall_sum_divided_by_union": distribution(parallelism),
            "peak_overlapping_slot_scopes": peak_parallel,
            "worker_thread_ids": sorted(worker_threads),
        },
        "thread_cpu": json.loads((run / "result/trace_cpu.json").read_text()),
        "diagnostics": [dict(row) for row in connection.execute(
            "SELECT severity,text FROM DIAGNOSTIC_EVENT")],
        "scope": "Complete mapped ranges only. Trace warnings retained; not a throughput benchmark.",
    }
    connection.close()
    return result


def plot(rows, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(rows), 1, figsize=(12, 3 * len(rows)), squeeze=False)
    for axis, (label, row) in zip(axes.flat, rows):
        # A fixed early interior window avoids choosing the prettiest interval.
        batches = row["batches"]
        origin = batches[3]["inference"][0]
        limit_ms = 280
        for batch in batches:
            for key, y, color in (("kernels", 0, "#326ca8"),
                                   ("preparation", 1, "#24957c"),
                                   ("pacing", 2, "#d69c35")):
                spans = batch[key] if key == "kernels" else [batch[key]]
                for span in spans:
                    if span is None:
                        continue
                    start, end = (span[0] - origin) / 1e6, (span[1] - origin) / 1e6
                    if end <= 0 or start >= limit_ms:
                        continue
                    axis.broken_barh([(max(0, start), min(limit_ms, end) - max(0, start))],
                                     (y - 0.28, 0.56), facecolors=color)
            prep = batch["preparation"]
            if prep and 0 < (prep[0] - origin) / 1e6 < limit_ms:
                axis.text((prep[0] - origin) / 1e6, 1.35, str(batch["batch"]), fontsize=8)
            gpu_midpoint = (min(start for start, end in batch["kernels"])
                            + max(end for start, end in batch["kernels"])) / 2
            label_x = (gpu_midpoint - origin) / 1e6
            if 0 < label_x < limit_ms:
                axis.text(label_x, 0, str(batch["batch"]), ha="center", va="center",
                          color="white", fontsize=8)
        axis.set_xlim(0, limit_ms)
        axis.set_yticks([0, 1, 2], ["GPU kernels", "CPU prepare", "Admission wait"])
        axis.set_ylim(-0.6, 2.7)
        axis.set_xlabel("Milliseconds relative to selected inference start")
        axis.set_title(label + " (diagnostic trace; labels are batch IDs)", loc="left")
        axis.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(destination, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--labels", nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    rows = [analyze(run.resolve()) for run in args.runs]
    args.output.write_text(json.dumps({"experiment": "V014", "runs": rows}, indent=2) + "\n")
    if args.plot:
        labels = args.labels or [run.name for run in args.runs]
        if len(labels) != len(rows):
            parser.error("One label is required per run")
        plot(list(zip(labels, rows)), args.plot)
    for row in rows:
        print(json.dumps({key: row[key] for key in (
            "run", "complete_inference_ranges", "matched_preparation_batches", "metrics",
        )}))


if __name__ == "__main__":
    main()
