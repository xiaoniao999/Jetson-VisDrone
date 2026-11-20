#!/usr/bin/env python3
"""Export a learning figure: contiguous mean-age components and actual P99/FPS."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = json.loads(args.input.read_text())["runs"]
    stages = [
        ("source_to_decoded", "Source to decoded", "#547ba8"),
        ("decoded_to_sample", "Wait for sample", "#77a7c8"),
        ("sample_to_batch", "Candidate wait", "#dfa747"),
        ("batch_preparation", "CPU preparation", "#328b6e"),
        ("prepared_wait", "Prepared wait", "#bd645b"),
        ("inference", "Inference call", "#60578c"),
        ("result_delivery", "Result delivery", "#8f9398"),
    ]
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, max(5.2, len(rows) * 0.8 + 1.2)),
                                     gridspec_kw={"width_ratios": [2.1, 1]})
    positions = list(range(len(rows)))
    offsets = [0.0] * len(rows)
    for key, label, color in stages:
        values = [row["latency_stages_ms"][key]["mean"] for row in rows]
        left.barh(positions, values, left=offsets, label=label, color=color)
        offsets = [offset + value for offset, value in zip(offsets, values)]
    for i, total in enumerate(offsets):
        left.text(total + 2, i, f"{total:.1f}", va="center", fontsize=9)
    left.set_yticks(positions, [row["name"] for row in rows])
    left.invert_yaxis()
    left.set_xlabel("Mean end-to-end age (ms); contiguous stages")
    left.set_xlim(0, max(offsets) * 1.13)
    left.grid(axis="x", alpha=0.2)
    handles, labels = left.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=4, fontsize=8)

    p99 = [row["age_ms"]["p99"] for row in rows]
    right.barh(positions, p99, color="#547ba8")
    for i, row in enumerate(rows):
        right.text(3, i, f"{p99[i]:.1f} ms | {row['fresh_input_window_fps']:.2f} FPS"
                   f" | loss {row['candidate_loss_or_late']}", va="center", color="white", fontsize=9)
    right.set_yticks(positions, [])
    right.invert_yaxis()
    right.set_xlabel("Observed P99 (ms)")
    right.grid(axis="x", alpha=0.2)
    fig.suptitle("V014: same model, 4 x 24 Hz MJPEG input, 15 Hz sampling per stream\n"
                 "Unprofiled 120 s runs; P99s are measured independently, never summed", fontsize=11)
    fig.tight_layout(rect=(0, 0.19, 1, 0.94))
    fig.savefig(args.output, dpi=170, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
