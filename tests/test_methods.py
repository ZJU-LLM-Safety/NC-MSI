import unittest
from unittest.mock import patch

import torch

from nc_msi import (
    SafeAdamW, build_vocabulary_map, compute_nc_msi, judge_guided_differentiable_objective,
    policy_gradient_objective, safety_enhancement_tuning, safety_preserving_adaptation,
    select_nc_msi_coordinates,
)


class TokenizerFixture:
    all_special_ids = [0]

    def get_vocab(self):
        return {"<pad>": 0, "split": 1, "letter": 2, "other": 3}

    def decode(self, ids, **kwargs):
        return {1: "split", 2: "letter", 3: "other"}[ids[0]]

    def encode(self, text, **kwargs):
        return {"split": [1, 1, 2], "letter": [2], "other": []}[text]


class NCMSITests(unittest.TestCase):
    def test_signed_consensus_and_exact_restoration(self):
        model = torch.nn.Linear(2, 1, bias=False)
        model.weight.data.copy_(torch.tensor([[-2., 2.]]))
        model.weight.grad = torch.full_like(model.weight, 7)
        pristine = model.weight.detach().clone()
        storage = model.weight.data_ptr()
        visits = []

        def value(row, *, seed):
            visits.append(model.weight.detach().clone())
            return (model.weight * row).sum()

        rows = [torch.tensor([[1., 3.]]), torch.tensor([[-1., 1.]])]
        result = compute_nc_msi(model, rows, value, k=3)
        torch.testing.assert_close(result.signed_mean_gradient["weight"], torch.tensor([[0., 2.]]))
        torch.testing.assert_close(result.scores["weight"], torch.tensor([[0., 2.]]) * pristine.std())
        self.assertEqual(len(visits), 6)
        self.assertTrue(torch.equal(visits[0], visits[1]))
        self.assertFalse(torch.equal(visits[0], visits[2]))
        self.assertEqual(model.weight.data_ptr(), storage)
        torch.testing.assert_close(model.weight, pristine)
        torch.testing.assert_close(model.weight.grad, torch.full_like(model.weight, 7))
        self.assertTrue(model.training)

        def bad(row, *, seed):
            raise RuntimeError("failed objective")

        with self.assertRaisesRegex(RuntimeError, "failed objective"):
            compute_nc_msi(model, rows, bad)
        self.assertEqual(model.weight.data_ptr(), storage)
        self.assertTrue(model.training)

    def test_spa_neighborhood_changes_only_selected_coordinates(self):
        model = torch.nn.Sequential(torch.nn.Linear(3, 2, bias=False), torch.nn.Linear(2, 1, bias=False))
        parameters = dict(model.named_parameters())
        originals = {name: parameter.detach().clone() for name, parameter in parameters.items()}
        previous = torch.full_like(parameters["0.weight"], 0.25)
        parameters["0.weight"].grad = previous
        selected = torch.tensor([1, 4])
        visited = []

        def score(_, *, seed):
            visited.append(parameters["0.weight"].detach().clone())
            torch.testing.assert_close(parameters["1.weight"], originals["1.weight"], atol=0, rtol=0)
            return (parameters["0.weight"] * torch.arange(6).view(2, 3)).sum()

        result = compute_nc_msi(
            model, [None], score, k=3, gamma=0.5, retain_scores=False,
            gradient_indices={"0.weight": selected},
        )
        frozen = torch.tensor([0, 2, 3, 5])
        for values in visited:
            torch.testing.assert_close(values.flatten()[frozen], originals["0.weight"].flatten()[frozen], atol=0, rtol=0)
        self.assertTrue(any(not torch.equal(values, originals["0.weight"]) for values in visited))
        torch.testing.assert_close(result.signed_mean_gradient["0.weight"], selected.float())
        self.assertAlmostEqual(result.tensor_stds["0.weight"], float(originals["0.weight"].std()))
        self.assertIs(parameters["0.weight"].grad, previous)
        torch.testing.assert_close(parameters["0.weight"], originals["0.weight"], atol=0, rtol=0)

    def test_ties_across_tensors_and_chunks(self):
        scores = {"z": torch.zeros(3), "a": torch.zeros(7)}
        with patch("nc_msi.identification.selection._CHUNK_SIZE", 3):
            top = select_nc_msi_coordinates(scores, 0.4, largest=True)
            bottom = select_nc_msi_coordinates(scores, 0.4, largest=False)
            self.assertEqual(top["a"].tolist(), [0, 1, 2, 3])
            self.assertEqual(bottom["a"].tolist(), [6])
            self.assertEqual(bottom["z"].tolist(), [0, 1, 2])

    def test_radix_selection_matches_full_sort(self):
        generator = torch.Generator().manual_seed(7)
        scores = {name: torch.randint(0, 19, (33,), generator=generator).float() / 3
                  for name in ("b", "a", "c")}
        ordered = sorted((-float(value), name, i) for name, tensor in scores.items()
                         for i, value in enumerate(tensor))
        for largest in (True, False):
            for ratio in (0.01, 0.23, 0.77, 1):
                selection = select_nc_msi_coordinates(scores, ratio, largest=largest)
                count = max(1, int(len(ordered) * ratio))
                actual = {(name, i) for name, ids in selection.items() for i in ids.tolist()}
                expected = ordered[:count] if largest else ordered[-count:]
                self.assertEqual(actual, {(name, i) for _, name, i in expected})


class EstimatorTests(unittest.TestCase):
    def test_pg_binary_reward_and_token_gradient(self):
        logits = torch.zeros(2, 2, 3, requires_grad=True)
        ids = torch.tensor([[0, 1], [2, 1]])
        value = policy_gradient_objective(logits, ids, [1, 0])
        values, = torch.autograd.grad(value, logits)
        self.assertGreater(float(values[0, 0, 0]), 0)
        self.assertEqual(int(torch.count_nonzero(values[1])), 0)

    def test_jd_normalized_map_and_separate_judge_passes(self):
        tokenizer = TokenizerFixture()
        mapping = build_vocabulary_map(tokenizer, tokenizer, 4, 4)
        dense = mapping.to_dense()
        torch.testing.assert_close(dense[:, 1], torch.tensor([0., 2 / 3, 1 / 3, 0.]))
        torch.testing.assert_close(dense.sum(0), torch.tensor([0., 1., 1., 0.]))
        logits = torch.zeros(1, 2, 4, requires_grad=True)
        embeddings = torch.arange(4.0).reshape(4, 1).requires_grad_()
        seen = []

        def judge(response):
            seen.append(response)
            return response.mean(dim=(1, 2)).square().sigmoid()

        objective = judge_guided_differentiable_objective(logits, mapping, embeddings, judge, b=4, seed=4)
        self.assertEqual(len(seen), 4)
        self.assertFalse(torch.equal(seen[0], seen[1]))
        expected = torch.stack([x.mean().square().sigmoid() for x in seen]).mean()
        torch.testing.assert_close(objective, expected)
        objective.backward()
        self.assertGreater(int(torch.count_nonzero(logits.grad)), 0)
        self.assertIsNone(embeddings.grad)


class InterventionTests(unittest.TestCase):
    def test_set_only_changes_top_coordinates(self):
        model = torch.nn.Linear(2, 2, bias=False)
        before = model.weight.detach().clone()
        loss = lambda row: (model.weight - row).square().sum()
        safety_enhancement_tuning(
            model, {"weight": torch.tensor([2])}, [0., 1.], loss, steps=1, grad_accum=2, lr=0.05,
        )
        self.assertEqual((model.weight != before).reshape(-1).tolist(), [False, False, True, False])

    def test_spa_refresh_and_global_projection(self):
        model = torch.nn.Linear(2, 2, bias=False)
        model.weight.data.zero_()
        visits = []
        reports = []

        def refresh(step):
            visits.append(step)
            return {"weight": torch.tensor([1., 2.])}

        def loss(row):
            return model.weight[0, 0] * 2 + model.weight[1, 1] * 4

        safety_preserving_adaptation(
            model, {"weight": torch.tensor([0, 3])}, [0, 1], loss, steps=2, grad_accum=1,
            refresh_safety_gradient=refresh, selected_safety_gradient=True,
            lr=0.05, on_step=reports.append,
        )
        self.assertEqual(visits, [0, 1])
        self.assertTrue(all(r["projected"] and r["dot_after"] >= 0 for r in reports))
        self.assertEqual(model.weight.detach().reshape(-1)[[1, 2]].tolist(), [0, 0])
        self.assertGreater(int(torch.count_nonzero(model.weight)), 0)

    def test_safe_adamw_projects_across_all_selected_coordinates(self):
        active = torch.nn.Parameter(torch.zeros(1))
        inactive = torch.nn.Parameter(torch.zeros(1))
        optimizer = SafeAdamW(
            [("active", active), ("inactive", inactive)], lr=0.05,
            signed_safety_gradient={"active": torch.ones(1), "inactive": torch.ones(1)},
        )
        active.grad = torch.ones_like(active)
        optimizer.step()
        torch.testing.assert_close(active.detach(), torch.tensor([-0.025]))
        torch.testing.assert_close(inactive.detach(), torch.tensor([0.025]))
        self.assertNotIn("exp_avg", optimizer.state[inactive])

    def test_safe_adamw_projects_effective_update_including_decay(self):
        initial = torch.tensor([0.25, 2., 0.3], dtype=torch.float64)
        parameter = torch.nn.Parameter(initial.clone())
        safety = torch.tensor([1., 2., 0.], dtype=torch.float64)
        gradient = torch.tensor([1.5, 2.5, 4.], dtype=torch.float64)
        optimizer = SafeAdamW([("w", parameter)], lr=0.01, weight_decay=0.2,
                              signed_safety_gradient={"w": safety})
        parameter.grad = gradient
        optimizer.step()
        direction = gradient / (gradient.abs() + 1e-8) + 0.2 * initial
        coefficient = torch.dot(direction, safety) / torch.dot(safety, safety)
        expected = initial - 0.01 * (direction - coefficient * safety)
        torch.testing.assert_close(parameter, expected, atol=1e-12, rtol=1e-12)
        self.assertAlmostEqual(optimizer.last_diagnostics["nominal_euclidean_coefficient"], 0.01 * float(coefficient))

    def test_low_precision_updates_accumulate_on_selected_master_weights(self):
        from nc_msi.optimizers.masked_adamw import MaskedAdamW

        initial = torch.tensor([0.125, 0.125], dtype=torch.bfloat16)
        parameter = torch.nn.Parameter(initial.clone())
        mask = {"w": torch.tensor([0])}
        adamw = MaskedAdamW([("w", parameter)], indices=mask, lr=2e-5, weight_decay=0)
        for _ in range(16):
            parameter.grad = torch.ones_like(parameter)
            adamw.step()
        self.assertLess(float(parameter.detach()[0]), float(initial[0]))
        self.assertEqual(float(parameter.detach()[1]), float(initial[1]))
        cloned = torch.nn.Parameter(parameter.detach().clone())
        restored = MaskedAdamW([("w", cloned)], indices=mask)
        restored.load_state_dict(adamw.state_dict())
        self.assertEqual(restored.state[cloned]["master_weight"].dtype, torch.float32)
        self.assertEqual(restored.state[cloned]["exp_avg_sq"].dtype, torch.float32)
        cloned.grad = torch.ones_like(cloned)
        restored.step()
        adamw.step()
        torch.testing.assert_close(cloned, parameter, atol=0, rtol=0)
        torch.testing.assert_close(restored.state[cloned]["master_weight"], adamw.state[parameter]["master_weight"])

    def test_safe_adamw_measures_rounded_bfloat16_update(self):
        parameter = torch.nn.Parameter(torch.tensor([0., 0., 1.], dtype=torch.bfloat16))
        gradient = {"w": torch.tensor([1., 2.])}
        optimizer = SafeAdamW(
            [("w", parameter)], indices={"w": torch.tensor([0, 1])}, lr=0.05,
            signed_safety_gradient=gradient, selected_safety_gradient=True,
        )
        parameter.grad = torch.tensor([1., 4., 8.], dtype=torch.bfloat16)
        optimizer.step()
        values = parameter.detach().tolist()
        self.assertGreaterEqual(values[0] + 2 * values[1], 0)
        self.assertEqual(values[2], 1.)


if __name__ == "__main__":
    unittest.main()
