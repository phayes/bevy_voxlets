"""Synthetic checks for non-inferiority gates and timing holdout."""
import unittest

from matched import LIMITS, POSES, match, failures


class Matching(unittest.TestCase):
    def setUp(self):
        self.times = {name: dict(fit_ms=fit, camera_ms=test, camera_steps=20,
                                 shadows_steps=10, total_bytes=size)
                      for name, fit, test, size in [("auto", 2, 2, 512),
                                                     ("pair-a", 1, 3, 1024),
                                                     ("pair-b", 2, 1, 512)]}
        self.q = {pose: {n: dict.fromkeys(LIMITS, 1.) for n in self.times} for pose in POSES}

    def test_holdout_is_never_used_to_reselect(self):
        row = match(self.q, self.times, "auto", "pair", "time")
        self.assertEqual(row["choice"], "pair-a")
        self.assertEqual(row["camera_pct"], 50)
        self.assertEqual(row["bytes_pct"], 100)
        self.q["test"]["pair-a"]["shadow_pp"] = 2.
        row = match(self.q, self.times, "auto", "pair", "time")
        self.assertEqual(row["status"], "miss")
        self.assertEqual(row["choice"], "pair-a")
        self.assertEqual(row["camera_pct"], "")
        self.assertEqual(match(self.q, self.times, "auto", "pair", "bytes")["choice"], "pair-b")

    def test_sign_and_pose(self):
        self.q["side"]["pair-a"]["bias_pp"] = -1.25
        self.assertEqual(failures(self.q, "auto", "pair-a", POSES), [])
        self.q["side"]["pair-a"]["bias_pp"] = -1.26
        self.assertEqual(failures(self.q, "auto", "pair-a", POSES), ["side/bias_pp"])
        self.q["fit"]["pair-b"]["luma"] = 1.01
        self.assertEqual(match(self.q, self.times, "auto", "pair", "time")["status"], "no-fit")
        self.assertEqual(match(self.q, self.times, "auto", "hierarchy", "time")["status"], "no-cut")


if __name__ == "__main__":
    unittest.main()
