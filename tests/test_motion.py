"""합성 프레임과 짧은 경로의 완전 탐색으로 검사한다."""

import unittest
from importlib.util import find_spec
from itertools import combinations_with_replacement

import numpy as np

from src.motion import describe, ordered_path, window_features


class FeatureTests(unittest.TestCase):
    def test_time_windows(self):
        edges = np.repeat(np.arange(13)[:, None], 24, axis=1)
        shifts = np.ones((13, 50))
        shifts[0] = 0
        x = window_features(edges, shifts)
        self.assertEqual(x.shape, (13, 272))
        np.testing.assert_array_equal(x[6, :72:24], [0, 6, 12])
        np.testing.assert_array_equal(x[0, 72::50], [0, 0, 1, 1])
        np.testing.assert_array_equal(x[-1, 72::50], [1, 1, 0, 0])
        slow = window_features(edges, shifts, 0.5)
        np.testing.assert_array_equal(slow[6, :72:24], [3, 6, 9])
        np.testing.assert_allclose(slow[6, 72::50], [2/3, 1/3, 2/3, 1/3])
        with self.assertRaises(ValueError):
            window_features(edges, shifts, 2.0)

    @unittest.skipUnless(find_spec("cv2"), "OpenCV 필요")
    def test_frames(self):
        frames = np.zeros((3, 192, 256), dtype=np.uint8)
        frames[:, :, :20] = 255  # 잘리는 여백
        frames[1, 76:100, 90:114] = 255
        frames[2, 76:100, 96:120] = 255
        edges, shifts = describe(frames)
        self.assertEqual(edges.shape, (3, 24))
        self.assertEqual(shifts.shape, (3, 50))
        self.assertFalse(edges[0].any())
        self.assertFalse(shifts[0].any())
        self.assertGreater(edges[1].sum(), 0)
        self.assertGreater(shifts[2, :12].sum(), 0)


class PhaseTests(unittest.TestCase):
    def test_against_exhaustive_search(self):
        rng = np.random.default_rng(42)
        for size in range(1, 8):
            p = rng.dirichlet(np.ones(4), size)
            raw = p.argmax(axis=1)
            choices = (q for q in combinations_with_replacement(range(4), size)
                       if 1 not in q or any(a == b == 1 for a, b in zip(q, raw)))
            best = max(choices, key=lambda q: np.prod(p[np.arange(size), q]))
            np.testing.assert_array_equal(ordered_path(p), best)

    def test_no_evidence_and_late_evidence(self):
        p = [[.05, .4, .5, .05], [.5, .4, .05, .05]]
        self.assertNotIn(1, ordered_path(p))
        p.append([0, 1, 0, 0])
        np.testing.assert_array_equal(ordered_path(p), [1, 1, 1])

    def test_shorter_tied_support_and_skipped_phases(self):
        np.testing.assert_array_equal(ordered_path([[0, .5, .5, 0]]), [2])
        np.testing.assert_array_equal(ordered_path(np.eye(4)[[0, 3]]), [0, 3])

    def test_bad_input(self):
        for p in ([], [[1]], [[1, 1, 0, 0]], [[-1, 1, 1, 0]], [[np.nan, 1, 0, 0]]):
            with self.assertRaises(ValueError):
                ordered_path(p)
