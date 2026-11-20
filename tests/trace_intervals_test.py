"""Overlap must not inflate GPU utilization or concurrent CPU attribution."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from trace_intervals import duration, merged, overlap

# Nested and simultaneous work on different streams is counted once.
assert merged([(0, 10), (2, 7), (8, 15), (20, 25)]) == [(0, 15), (20, 25)]
assert duration([(0, 10), (5, 15)], (4, 12)) == 8
assert overlap([(0, 10), (5, 15)], [(3, 8), (7, 12)]) == 9
assert duration([(5, 5), (8, 3)], (0, 10)) == 0
assert overlap([], [(1, 2)]) == 0
print('PASS: interval union, clipped boundaries and concurrent overlap')
