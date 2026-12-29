import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'InputAtlas' / 'v13'))
from design import patterns, weights, center


class ComplementTests(unittest.TestCase):
    def test_readout_matches_moved_rows(self):
        rng = np.random.default_rng(104)
        for n in (9, 16, 17, 23, 24, 39, 40, 128, 173, 1023):
            letters = np.array(list(('ABCA' * n)[:n]))
            rows = rng.normal(size=(n, 7))
            idx = np.arange(n)
            w = np.sqrt(2) / n * np.cos(np.pi * (idx + .5) / n)
            reference = None
            for pattern in patterns:
                arms, moved = [], []
                for arm in (0, 1):
                    order, coeff, _ = weights(''.join(letters), pattern, arm)
                    np.testing.assert_array_equal(order[order], idx)
                    is_moved = order != idx
                    self.assertTrue(np.all(abs(order[is_moved] - idx[is_moved]) == n // 2))
                    moved.append(is_moved)
                    direct = center(letters[order], w) @ rows[order]
                    np.testing.assert_allclose(direct, coeff[1] @ rows, atol=1e-13)
                    arms.append(direct)
                self.assertFalse(np.any(moved[0] & moved[1]))
                self.assertEqual(int(np.sum(moved)), 16 * max(1, n // 20) if n >= 16 else 0)
                avg = np.mean(arms, axis=0)
                if reference is None:
                    reference = avg
                np.testing.assert_allclose(avg, reference, atol=1e-13, rtol=0)

    def test_singleton_letter_groups(self):
        w = np.arange(4, dtype=float)
        np.testing.assert_array_equal(center('ABCD', w), np.zeros(4))
