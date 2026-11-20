#!/usr/bin/env python3
"""Verify mapped-input requests have Graph kernels and D2H, but no H2D."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sqlite3


def analyze(run):
    database = sqlite3.connect(f"file:{run / 'execution.sqlite'}?mode=ro", uri=True)
    database.row_factory = sqlite3.Row
    strings = dict(database.execute("SELECT id,value FROM StringIds"))
    ranges = [dict(row) for row in database.execute("SELECT * FROM NVTX_EVENTS WHERE end>start")]
    for row in ranges:
        row["label"] = row["text"] or strings.get(row["textId"], "")
    window, = [row for row in ranges if row["label"] == "Video/TraceWindow"]
    begin, end = window["start"], window["end"]
    ranges = [row for row in ranges if begin <= row["start"] and row["end"] <= end]
    apis = [dict(row) for row in database.execute("SELECT * FROM CUPTI_ACTIVITY_KIND_RUNTIME")]
    kernels = defaultdict(list)
    for row in database.execute("SELECT * FROM CUPTI_ACTIVITY_KIND_KERNEL"):
        kernels[row["correlationId"]].append(dict(row))
    copies = [dict(row) for row in database.execute("SELECT * FROM CUPTI_ACTIVITY_KIND_MEMCPY")]
    # Include boundary-crossing transfers when proving the absence of H2D.
    window_copies = [row for row in copies if row["end"] > begin and row["start"] < end]
    h2d = [row for row in window_copies if row["copyKind"] == 1]
    if h2d:
        raise ValueError("H2D activity exists in the mapped-input trace window")

    batches = []
    for scope in ranges:
        if scope["label"] not in ("Video/InferenceCall", "Video/InputUpload"):
            continue
        calls = [row for row in apis if row["globalTid"] == scope["globalTid"]
                 and scope["start"] <= row["start"] and row["end"] <= scope["end"]]
        memcpy = [row for row in calls if "cudaMemcpy" in strings[row["nameId"]]]
        if scope["label"] == "Video/InputUpload":
            if memcpy:
                raise ValueError("Mapped slot publication issued a copy")
            continue

        launches = [row for row in calls if "cudaGraphLaunch" in strings[row["nameId"]]]
        if len(launches) != 1 or not kernels[launches[0]["correlationId"]]:
            raise ValueError("Complete inference scope lacks correlated Graph kernels")
        # The ordinary result path must still execute. Missing all CUDA events
        # would otherwise trivially appear to prove 'no input copy'.
        if len(memcpy) != 1:
            raise ValueError("Expected exactly one result D2H API per complete request")
        output_copies = [row for row in copies if row["correlationId"] == memcpy[0]["correlationId"]]
        if len(output_copies) != 1 or output_copies[0]["copyKind"] != 2:
            raise ValueError("Result memcpy has no correlated D2H event")
        if output_copies[0]["bytes"] != 4 * 15 * 8400 * 4:
            raise ValueError("Unexpected result size for frozen B4 Engine")
        batches.append({"batch": scope["uint64Value"],
                        "kernel_count": len(kernels[launches[0]["correlationId"]]),
                        "d2h_bytes": output_copies[0]["bytes"]})
    if not batches:
        raise ValueError("No complete requests in trace window")
    return {"experiment": "V016", "run": str(run),
            "scope": "Nsight Systems diagnostic; not an unprofiled performance measurement",
            "window_seconds": (end - begin) / 1e9,
            "h2d_events_overlapping_window": len(h2d),
            "copy_kind_counts": dict(Counter(row["copyKind"] for row in window_copies)),
            "complete_requests_with_graph_and_result_d2h": len(batches),
            "mapped_publications_without_memcpy": sum(
                row["label"] == "Video/InputUpload" for row in ranges),
            "expected_input_bytes_avoided_per_request": 4 * 3 * 640 * 640 * 4,
            "batches": batches}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.run)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "batches"}))


if __name__ == "__main__":
    main()
