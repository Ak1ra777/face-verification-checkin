import unittest

import numpy as np

from app.matching import (
    MatchResult,
    VerificationTracker,
    cosine_distance,
    match_identity,
    normalize_embedding,
)


class MatchingTests(unittest.TestCase):
    def test_normalize_embedding_rejects_zero_vector(self):
        with self.assertRaises(ValueError):
            normalize_embedding(np.zeros(512, dtype=np.float32))

    def test_cosine_distance_for_identical_vectors(self):
        vector = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        self.assertAlmostEqual(cosine_distance(vector, vector), 0.0, places=6)

    def test_match_identity_selects_nearest_candidate(self):
        live = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        known = {
            "alice": [np.array([0.9, 0.1, 0.0], dtype=np.float32)],
            "bob": [np.array([0.0, 1.0, 0.0], dtype=np.float32)],
        }

        result = match_identity(live, known, threshold=0.20)

        self.assertTrue(result.accepted)
        self.assertEqual(result.identity, "alice")
        self.assertLess(result.distance, 0.20)

    def test_match_identity_rejects_when_distance_exceeds_threshold(self):
        live = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        known = {"bob": [np.array([0.0, 1.0, 0.0], dtype=np.float32)]}

        result = match_identity(live, known, threshold=0.20)

        self.assertFalse(result.accepted)
        self.assertEqual(result.identity, "bob")


class VerificationTrackerTests(unittest.TestCase):
    def test_tracker_requires_stable_identity_for_configured_duration(self):
        tracker = VerificationTracker(match_seconds=2.0)
        result = MatchResult(identity="alice", distance=0.1, accepted=True)

        first = tracker.update(result, now=10.0)
        second = tracker.update(result, now=11.0)
        third = tracker.update(result, now=12.0)

        self.assertFalse(first.verified)
        self.assertFalse(second.verified)
        self.assertTrue(third.verified)
        self.assertEqual(third.identity, "alice")

    def test_tracker_resets_on_rejected_match(self):
        tracker = VerificationTracker(match_seconds=2.0)
        accepted = MatchResult(identity="alice", distance=0.1, accepted=True)
        rejected = MatchResult(identity=None, distance=float("inf"), accepted=False)

        tracker.update(accepted, now=10.0)
        tracker.update(rejected, now=11.0)
        state = tracker.update(accepted, now=12.0)

        self.assertFalse(state.verified)
        self.assertAlmostEqual(state.remaining_seconds, 2.0)


if __name__ == "__main__":
    unittest.main()
