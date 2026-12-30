"""Smoke tests for the model protocol, using synthetic fixtures only."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "RQ3" / "capacity"))
from run import SIZES, Transformer, jobs, np, pack, select_bank, torch


class Protocol(unittest.TestCase):
    def test_target_cannot_change_context(self):
        y = np.random.default_rng(63).normal(size=(4, 191))
        before = pack(y)
        y[:, 171:] += 20
        after = pack(y)
        torch.testing.assert_close(before[0], after[0])
        np.testing.assert_array_equal(before[2], after[2])
        self.assertFalse(torch.equal(before[1], after[1]))

    def test_scale(self):
        a = np.random.default_rng(21).normal(size=(4, 191))
        x, y, h = pack(a)
        u, v, j = pack(3 * a)
        torch.testing.assert_close(x, u)
        torch.testing.assert_close(y, v)
        np.testing.assert_allclose(3 * h, j)

    def test_parameters(self):
        for size, (width, depth, count) in SIZES.items():
            with self.subTest(size=size):
                net = Transformer(width, depth)
                self.assertEqual(sum(p.numel() for p in net.parameters()), count)
                self.assertEqual(net(torch.zeros(2, 16, 16)).shape, (2, 3))

    def test_runs(self):
        runs = list(jobs())
        self.assertEqual(len(set(runs)), 93)
        self.assertEqual(sum(b == -1 for _, b, _ in runs) * len(SIZES), 144)
        self.assertEqual(sum(b >= 0 for _, b, _ in runs) * len(SIZES), 135)

    def test_bank_preserves_market_and_offset(self):
        ids = torch.arange(4 * 3 * 1024)
        for j in range(3):
            new = select_bank(ids, j)
            torch.testing.assert_close(new // 3072, ids // 3072)
            torch.testing.assert_close(new % 1024, ids % 1024)
            self.assertTrue(torch.all(new // 1024 % 3 == j))
        with self.assertRaises(ValueError):
            select_bank(ids, 3)
