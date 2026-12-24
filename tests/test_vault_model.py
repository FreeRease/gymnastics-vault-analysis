"""합성 프레임과 손으로 풀 수 있는 회귀 예제로 판정 기준을 점검한다."""

import unittest

import numpy as np

from src.vault_model import Review, assess, predict_scores, time_features


class BoundaryTests(unittest.TestCase):
    ref = Review((1, 2), (5, 6), (8, 9))

    def test_closed_bounds_and_open_support_interior(self):
        for first, end, foot in [(1, 5, 8), (2, 6, 9)]:
            path = [0] * first + [1] * (end - first) + [2] * (foot - end) + [3] * (10 - foot)
            result = assess(path, self.ref)
            self.assertEqual(result.matched_frames, 2)  # 확실한 손 지지는 3, 4번뿐
            self.assertTrue(result.all_three)
            self.assertEqual(result.release, end)

    def test_overlap_does_not_imply_correct_boundaries(self):
        result = assess([0] * 3 + [1] * 4 + [3] * 3, self.ref)
        self.assertTrue(result.hand_overlap)
        self.assertEqual((result.contact_gap, result.release_gap, result.landing_gap), (1, 1, -1))
        self.assertFalse(result.both_hand)
        self.assertFalse(result.all_three)

    def test_uncertain_frames_do_not_count(self):
        self.assertFalse(assess([0, 1, 1] + [2] * 7, self.ref).hand_overlap)
        self.assertFalse(assess([0] * 5 + [1] + [2] * 4, self.ref).hand_overlap)

    def test_missing_and_truncated_detection(self):
        for path in (None, [0] * 10):
            result = assess(path, self.ref)
            self.assertIsNone(result.contact_gap)
            self.assertIsNone(result.landing_gap)
            self.assertFalse(result.all_three)
        self.assertIsNone(assess([0, 0] + [1] * 8, self.ref).release)

    def test_landing_unreadable(self):
        ref = Review((1, 2), (5, 6))
        result = assess([0, 1, 1, 1, 1, 2, 2, 3], ref)
        self.assertTrue(result.both_hand)
        self.assertEqual(result.landing, 7)
        self.assertIsNone(result.landing_gap)
        self.assertFalse(result.all_three)
        self.assertTrue(np.isnan(time_features(ref, np.arange(8) / 30, 10)[2]))

    def test_irregular_timestamps_in_seconds(self):
        times = [0, .01, .031, .04, .05, .061, .071, .08, .1, .122]
        # 지지 30~61 ms, 비행 29~61 ms
        self.assertEqual(time_features(self.ref, times, 27), (27, 45.5, 45))
        with self.assertRaises(ValueError):
            time_features(self.ref, times[:-1], 27)
        with self.assertRaises(ValueError):
            time_features(self.ref, [0] * 10, 27)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            Review(None, (5, 6))
        with self.assertRaises(ValueError):
            Review((1, 2), (5, 6), (8, None))
        with self.assertRaises(ValueError):
            Review((1, 2), (3, 4))
        for path in ([0, 2, 1] + [3] * 7, [4] * 10):
            with self.assertRaises(ValueError):
                assess(path, self.ref)


class RegressionTests(unittest.TestCase):
    train = [[0, 100, np.nan], [2, 100, 40], [4, 100, 60]]
    scores = [7, 8, 9]

    def test_predictions_with_constant_support_and_missing_flight(self):
        test = [[4, 100, np.nan], [2, 100, 60]]
        result = predict_scores(self.train, self.scores, test)
        np.testing.assert_allclose(result["mean"], [8, 8])
        np.testing.assert_allclose(result["landing"], [8.75, 8])
        # 비행 중앙값은 50. 상수 열을 뺀 정규방정식의 대각은 4, 비대각은 1.5.
        expected = [8 + 39 / 55, 8 + 6 / 55]
        np.testing.assert_allclose(result["multi_phase"], expected)
        other = predict_scores(self.train, self.scores, test + [[70, 250, 800]])
        np.testing.assert_allclose(other["multi_phase"][:2], expected)

    def test_missing_training_column_or_angle(self):
        with self.assertRaises(ValueError):
            predict_scores([[1, 100, np.nan]], [8], self.train)
        with self.assertRaises(ValueError):
            predict_scores(self.train, self.scores, [[np.nan, 100, 50]])


if __name__ == "__main__":
    unittest.main()
