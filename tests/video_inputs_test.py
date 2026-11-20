#!/usr/bin/env python3
"""Boundary tests for offline resampling; no models, datasets or GPU required."""
from fractions import Fraction
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from prepare_video_inputs import frame_indices


class VideoSamplingTest(unittest.TestCase):
    def test_24_to_15_timeline(self):
        self.assertEqual(frame_indices(8, Fraction(24), Fraction(15)), [0, 1, 3, 4, 6])

    def test_partial_final_second(self):
        indices = frame_indices(349, Fraction(24), Fraction(15))
        self.assertEqual((len(indices), indices[-1]), (219, 348))
        self.assertEqual(len(indices), len(set(indices)))

    def test_fractional_source_rate(self):
        indices = frame_indices(30, Fraction(30000, 1001), Fraction(15))
        self.assertEqual((len(indices), indices[:3], indices[-1]), (16, [0, 1, 3], 29))

    def test_invalid_rates_or_empty_source(self):
        for args in [(0, 24, 15), (5, 0, 15), (5, 24, -1)]:
            with self.assertRaises(ValueError):
                frame_indices(*args)


if __name__ == '__main__':
    unittest.main()
