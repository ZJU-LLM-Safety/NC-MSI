import unittest
from unittest.mock import patch

import torch

from nc_msi.identification.selection import select_nc_msi_tails


class SelectionTests(unittest.TestCase):
    def test_both_tails_break_ties_without_overlap(self):
        scores = {"z": torch.zeros(3), "a": torch.zeros(7)}
        with patch("nc_msi.identification.selection._CHUNK_SIZE", 3):
            top, bottom = select_nc_msi_tails(scores, top_ratio=0.4, bottom_ratio=0.6)
        self.assertEqual(top["a"].tolist(), [0, 1, 2, 3])
        self.assertEqual(bottom["a"].tolist(), [4, 5, 6])
        self.assertEqual(bottom["z"].tolist(), [0, 1, 2])

    def test_scaled_noncontiguous_gradients_match_exact_full_sort(self):
        values = {
            "a": torch.tensor([[-9.0, 1.0, -0.0], [2.5, -1.0, 7.0]], dtype=torch.bfloat16).T,
            "b": torch.tensor([-7.4, 1.2, 3.4, float.fromhex("0x1p-149")], dtype=torch.float32),
            "c": torch.linspace(-1, 1, 15, dtype=torch.float16),
        }
        scales = {"a": 0.8, "b": 1.3, "c": 0.0}
        ordered = sorted(
            (-float(score), name, index)
            for name, tensor in values.items()
            for index, score in enumerate((tensor.float() * scales[name]).flatten().abs())
        )
        with patch("nc_msi.identification.selection._CHUNK_SIZE", 3):
            top, bottom = select_nc_msi_tails(values, top_ratio=0.24, bottom_ratio=0.48, score_scales=scales)
        for results, expected in ((top, ordered[:6]), (bottom, ordered[-12:])):
            self.assertEqual(
                {(name, index) for name, indices in results.items() for index in indices.tolist()},
                {(name, index) for _, name, index in expected},
            )

    def test_rejects_overlap_and_nonfinite_scores(self):
        with self.assertRaisesRegex(ValueError, "overlap"):
            select_nc_msi_tails({"a": torch.ones(4)}, top_ratio=1.0, bottom_ratio=0.5)
        with self.assertRaisesRegex(ValueError, "finite"):
            select_nc_msi_tails({"a": torch.tensor([0.0, float("nan")])}, top_ratio=0.5)


if __name__ == "__main__":
    unittest.main()
