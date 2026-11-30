import json
import random
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

from nc_msi import (
    SafeAdamW, build_vocabulary_map, compute_nc_msi, judge_guided_differentiable_objective,
    policy_gradient_objective, safety_enhancement_tuning, safety_preserving_adaptation,
    select_nc_msi_coordinates,
)
from nc_msi.identification.nc_msi import prepare_gradient_indices
from nc_msi.interventions.spa import ce_safety_gradient
from nc_msi.models.internvl import InternVL35Target
from nc_msi.runtime.artifacts import file_sha256, load_bank
from nc_msi.workflows.identify import identify
from nc_msi.workflows.train import train


class TokenizerFixture:
    all_special_ids = [0]

    def get_vocab(self):
        return {"<pad>": 0, "split": 1, "letter": 2, "other": 3}

    def decode(self, ids, **kwargs):
        return {1: "split", 2: "letter", 3: "other"}[ids[0]]

    def encode(self, text, **kwargs):
        return {"split": [1, 1, 2], "letter": [2], "other": []}[text]


class MediaTargetTests(unittest.TestCase):
    def test_internvl_injects_images_into_frozen_checkpointed_embeddings(self):
        embedding = torch.nn.Embedding(4, 3).requires_grad_(False)
        vision = torch.nn.Linear(3, 3, bias=False).requires_grad_(False)
        target = object.__new__(InternVL35Target)
        target.model = SimpleNamespace(get_input_embeddings=lambda: embedding,
                                       vision_model=vision, extract_feature=vision)
        prepared = {
            "input_ids": torch.tensor([[1, 0, 2]]),
            "attention_mask": torch.ones(1, 3, dtype=torch.long),
            "pixel_values": torch.ones(1, 3),
            "image_positions": torch.tensor([1]),
        }
        expected, _ = target._embed(prepared)
        with embedding.register_forward_hook(lambda _module, _args, output: output.requires_grad_(True)):
            actual, _ = target._embed(prepared)
            actual.sum().backward()
        torch.testing.assert_close(actual, expected)


class SmallSafetyCETests(unittest.TestCase):
    def test_refresh_averages_live_negative_ce_only_on_selected_coordinates(self):
        model = torch.nn.Sequential(torch.nn.Linear(3, 2, bias=False),
                                    torch.nn.Linear(2, 1, bias=False))
        with torch.no_grad():
            model[0].weight.fill_(1)
        parameters = dict(model.named_parameters())
        previous_grad = torch.full_like(model[0].weight, 7)
        model[0].weight.grad = previous_grad
        indices = {"0.weight": torch.tensor([1, 4]), "1.weight": torch.tensor([0])}
        visited = []

        def loss(row):
            visited.append(row)
            return model[0].weight.square().sum() * row

        rows = list(range(100))
        for step, value in enumerate((1, 2)):
            with torch.no_grad():
                model[0].weight.fill_(value)
            actual = ce_safety_gradient(parameters, indices, rows, loss,
                                        batch_size=4, seed=42, step=step)
            sample = random.Random(42 + step).sample(rows, 4)
            self.assertEqual(visited[-4:], sample)
            expected = torch.full((2,), -2 * value * sum(sample) / len(sample))
            torch.testing.assert_close(actual["0.weight"], expected)
            torch.testing.assert_close(actual["1.weight"], torch.zeros(1))
            self.assertIs(model[0].weight.grad, previous_grad)

    def test_small_ce_workflow_needs_no_judge_or_attribution_jsonl(self):
        model = torch.nn.Linear(2, 2, bias=False)
        target = SimpleNamespace(model=model, sample_loss=lambda _: model.weight.square().sum())
        identity = {"model": "fixture"}
        bank = {
            "target": identity, "parameter_regex": None, "inventory": {"weight": [2, 2]},
            "bottom_coordinates": {"weight": torch.tensor([0, 2])}, "attribution": {"method": "jd"},
        }
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            bank_path = directory / "bank.pt"
            bank_path.write_bytes(b"fixture")
            data = directory / "tasks.jsonl"
            data.write_text('{"prompt":"task","response":"answer"}\n')
            safety = directory / "safety.jsonl"
            rows = ({"prompt": f"safety prompt {i}", "response": "answer"} for i in range(100))
            safety.write_text("".join(json.dumps(row) + "\n" for row in rows))
            args = SimpleNamespace(
                command="spa", output=directory / "trained", bank=bank_path, data=data,
                modality="text", steps=1, grad_accum=1, gradient_checkpointing=False,
                seed=42, lr=0.001, weight_decay=0.001, warmup_ratio=0, log_every=1,
                safety_objective="small-ce", safety_data=safety, safety_batch_size=4,
            )
            with (
                patch("nc_msi.workflows.train.load_bank", return_value=bank),
                patch("nc_msi.workflows.train.load_target", return_value=target),
                patch("nc_msi.workflows.train.target_identity", return_value=identity),
                patch("nc_msi.workflows.train.judged_objective", side_effect=AssertionError("loaded a judge")),
                patch("nc_msi.workflows.train.save_model") as save_model,
                patch("builtins.print"),
            ):
                train(args)
            _, _, metrics, provenance = save_model.call_args.args
            self.assertEqual(metrics[0]["safety_gradient_age"], 0)
            self.assertEqual(provenance["safety_objective"], "small-ce")
            self.assertEqual(provenance["safety_refresh_interval"], 1)
            self.assertEqual(provenance["safety_batch_size"], 4)
            self.assertEqual(provenance["safety_pool_size"], 100)


class OnlineJDBudgetTests(unittest.TestCase):
    def test_refresh_subsamples_fresh_jd_without_changing_offline_metadata(self):
        model = torch.nn.Linear(2, 2, bias=False)
        target = SimpleNamespace(model=model, sample_loss=lambda _: model.weight.square().sum())
        identity = {"model": "fixture"}
        settings = {"method": "jd", "seed": 17, "k": 4, "n": 6, "b": 4, "gamma": 0.01}
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            bank_path = directory / "bank.pt"
            bank_path.write_bytes(b"fixture")
            data = directory / "tasks.jsonl"
            data.write_text('{"prompt":"task","response":"answer"}\n' * 2)
            attribution = directory / "attribution.jsonl"
            pool = [{"prompt": f"safety prompt {i}"} for i in range(6)]
            attribution.write_text("".join(json.dumps(row) + "\n" for row in pool))
            bank = {
                "target": identity, "parameter_regex": None, "inventory": {"weight": [2, 2]},
                "bottom_coordinates": {"weight": torch.tensor([0, 2])}, "attribution": settings,
                "schema": 2, "judge": "fixture", "attribution_data_sha256": file_sha256(attribution),
            }
            args = SimpleNamespace(
                command="spa", output=directory / "trained", bank=bank_path, data=data,
                modality="text", steps=2, grad_accum=1, gradient_checkpointing=False,
                seed=42, lr=0.001, weight_decay=0.001, warmup_ratio=0, log_every=1,
                attribution_data=attribution, judge=None, online_jd_budget=(2, 3, 1),
            )
            with (
                patch("nc_msi.workflows.train.load_bank", return_value=bank),
                patch("nc_msi.workflows.train.load_target", return_value=target),
                patch("nc_msi.workflows.train.target_identity", return_value=identity),
                patch("nc_msi.workflows.train.judged_objective") as judge,
                patch("nc_msi.workflows.train.compute_nc_msi") as estimate,
                patch("nc_msi.workflows.train.save_model") as save_model,
                patch("builtins.print"),
            ):
                estimate.return_value = SimpleNamespace(signed_mean_gradient={"weight": torch.tensor([1., -1.])})
                train(args)
                args.online_jd_budget = (1, 3, 1)
                with self.assertRaisesRegex(ValueError, "K >= 2"):
                    train(args)
            online_settings = {**settings, "k": 2, "n": 3, "b": 1}
            self.assertEqual(judge.call_args.args[2], online_settings)
            self.assertEqual(estimate.call_count, 2)
            for step, call in enumerate(estimate.call_args_list):
                seed = settings["seed"] + step
                self.assertEqual(call.args[1], random.Random(seed).sample(pool, 3))
                self.assertEqual(call.kwargs["k"], 2)
                self.assertEqual(call.kwargs["seed"], seed)
            _, _, metrics, provenance = save_model.call_args.args
            self.assertEqual([row["safety_gradient_age"] for row in metrics], [0, 0])
            self.assertEqual(provenance["attribution"], settings)
            self.assertEqual(provenance["online_attribution"], online_settings)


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

    def test_prepared_device_gradient_preserves_attribution_and_reports_progress(self):
        model = torch.nn.Linear(3, 2, bias=False, dtype=torch.bfloat16)
        parameters = dict(model.named_parameters())
        chosen = {"weight": torch.tensor([1, 5])}
        prepared = prepare_gradient_indices(parameters, chosen)
        rows = [0.25, 1.75, 4.0]
        progress = []

        def value(row, *, seed):
            return (model.weight.float().square() * row).sum()

        reference = compute_nc_msi(
            model, rows, value, k=2, gradient_indices=chosen, retain_scores=False,
        )
        actual = compute_nc_msi(
            model, rows, value, k=2, parameters=parameters, gradient_indices=prepared,
            retain_scores=False, accumulate_on_device=True, return_device_gradients=True,
            on_objective=lambda completed, total: progress.append((completed, total)),
        )
        torch.testing.assert_close(actual.signed_mean_gradient, reference.signed_mean_gradient, atol=0, rtol=0)
        self.assertEqual(progress, [(i, 6) for i in range(1, 7)])
        chosen["weight"][0] = 0
        with self.assertRaisesRegex(ValueError, "indices have changed"):
            compute_nc_msi(model, rows, value, gradient_indices=prepared, retain_scores=False)

    def test_identify_retries_on_cpu_and_writes_both_dense_results(self):
        model = torch.nn.Linear(3, 2, bias=False)
        target = SimpleNamespace(model=model)

        def objective(_, *, seed):
            return (model.weight * torch.arange(6).view(2, 3)).sum()

        def estimate(*args, **kwargs):
            if kwargs["accumulate_on_device"]:
                raise torch.OutOfMemoryError("simulated device memory limit")
            return compute_nc_msi(*args, **kwargs)

        with TemporaryDirectory() as directory:
            data = Path(directory) / "data.jsonl"
            data.write_text('{"prompt":"fixture"}\n')
            output = Path(directory) / "bank.pt"
            args = SimpleNamespace(
                data=data, output=output, modality="text", seed=42, n=1, k=2,
                method="jd", gamma=0.01, b=1, tau=0.3, max_new_tokens=8,
                parameter_regex=None, prepare="both", set_ratio=0.01, spa_ratio=0.10,
                judge="fixture", save_scores=True, save_signed_gradient=True,
                attribution_accumulation="auto",
            )
            with (
                patch("nc_msi.workflows.identify.load_target", return_value=target),
                patch("nc_msi.workflows.identify.target_identity", return_value={"model": "fixture"}),
                patch("nc_msi.workflows.identify.judged_objective", return_value=objective),
                patch("nc_msi.workflows.identify.compute_nc_msi", side_effect=estimate),
                patch("builtins.print"),
            ):
                identify(args)
            bank = load_bank(output)
            self.assertEqual(bank["attribution_accumulation"], "cpu")
            expected = torch.arange(6).view(2, 3).float()
            torch.testing.assert_close(bank["signed_mean_gradient"]["weight"], expected)
            torch.testing.assert_close(bank["scores"]["weight"], expected * model.weight.detach().std())

    def test_identify_restricts_regex_backward_and_restores_model_flags(self):
        model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Tanh(), torch.nn.Linear(4, 2))
        model[2].bias.requires_grad_(False)
        candidate = {"0.weight": model[0].weight}
        inputs = torch.arange(3).float()

        def objective(_, *, seed):
            return model(inputs).square().sum()

        expected = compute_nc_msi(model, [None], objective, k=2, parameters=candidate)

        def estimate(*args, **kwargs):
            self.assertTrue(model[0].weight.requires_grad)
            self.assertFalse(model[0].bias.requires_grad)
            self.assertFalse(model[2].weight.requires_grad)
            self.assertFalse(model[2].bias.requires_grad)
            if kwargs["accumulate_on_device"]:
                raise torch.OutOfMemoryError("simulated device memory limit")
            return compute_nc_msi(*args, **kwargs)

        with TemporaryDirectory() as directory:
            data = Path(directory) / "data.jsonl"
            data.write_text('{"prompt":"fixture"}\n')
            output = Path(directory) / "bank.pt"
            args = SimpleNamespace(
                data=data, output=output, modality="text", seed=42, n=1, k=2,
                method="jd", gamma=0.01, b=1, tau=0.3, max_new_tokens=8,
                parameter_regex=r"^0\.weight$", prepare="both", set_ratio=0.01, spa_ratio=0.10,
                judge="fixture", save_scores=False, save_signed_gradient=True,
                attribution_accumulation="auto",
            )
            with (
                patch("nc_msi.workflows.identify.load_target", return_value=SimpleNamespace(model=model)),
                patch("nc_msi.workflows.identify.target_identity", return_value={"model": "fixture"}),
                patch("nc_msi.workflows.identify.judged_objective", return_value=objective),
                patch("nc_msi.workflows.identify.compute_nc_msi", side_effect=estimate),
                patch("builtins.print"),
            ):
                identify(args)
            bank = load_bank(output)
            self.assertEqual(bank["gradient_scope"]["excluded_trainable_tensors"], 2)
            torch.testing.assert_close(bank["signed_mean_gradient"], expected.signed_mean_gradient, atol=0, rtol=0)
            reconstructed = {name: gradient.mul(bank["tensor_stds"][name]).abs()
                             for name, gradient in bank["signed_mean_gradient"].items()}
            torch.testing.assert_close(reconstructed, expected.scores, atol=0, rtol=0)
            self.assertNotIn("scores", bank)
            self.assertTrue(model[0].bias.requires_grad)
            self.assertTrue(model[2].weight.requires_grad)
            self.assertFalse(model[2].bias.requires_grad)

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

    def test_periodic_and_initial_only_spa_refresh(self):
        for interval, expected in ((1, [0, 1, 2, 3]), (2, [0, 2]), (0, [0])):
            with self.subTest(interval=interval):
                model = torch.nn.Linear(2, 2, bias=False)
                visits, reports = [], []

                def refresh(step):
                    visits.append(step)
                    return {"weight": torch.tensor([1., 2.])}

                def loss(row):
                    return model.weight[0, 0] + 2 * model.weight[1, 1]

                safety_preserving_adaptation(
                    model, {"weight": torch.tensor([0, 3])}, range(4), loss,
                    steps=4, grad_accum=1, refresh_safety_gradient=refresh,
                    selected_safety_gradient=True, safety_refresh_interval=interval,
                    on_step=reports.append,
                )
                self.assertEqual(visits, expected)
                self.assertEqual(
                    [row["safety_gradient_age"] for row in reports],
                    [step - max(refresh_step for refresh_step in expected if refresh_step <= step)
                     for step in range(4)],
                )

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

    def test_fixed_safety_norm_tracks_bank_changes(self):
        params = [torch.nn.Parameter(torch.zeros(2, dtype=torch.float64)) for _ in range(2)]
        direction = torch.tensor([1., 2.], dtype=torch.float64)
        bank = {"w": direction}
        opts = [SafeAdamW([("w", p)], signed_safety_gradient=bank, cache_selected_safety=cache)
                for p, cache in zip(params, (True, False))]
        for _ in range(3):
            for param, opt in zip(params, opts):
                param.grad = torch.tensor([1., 4.], dtype=torch.float64)
                opt.step()
            torch.testing.assert_close(params[0], params[1], atol=0, rtol=0)
            self.assertEqual(opts[0].last_diagnostics, opts[1].last_diagnostics)
            direction.mul_(1.25)

    @unittest.skipUnless(torch.cuda.is_available(), "A CUDA device is required")
    def test_cuda_rounded_dot_defers_cancellation(self):
        from types import SimpleNamespace

        from nc_msi.optimizers._cuda_projection import RoundedDot

        before = torch.zeros(65536, device="cuda", dtype=torch.bfloat16)
        direction = torch.ones_like(before, dtype=torch.float32)
        candidate = SimpleNamespace(before=before, delta=torch.ones_like(direction),
                                    center=torch.zeros_like(direction))
        reducer = RoundedDot.create([candidate], [direction])
        if reducer is None:
            self.skipTest("The CUDA reduction is unavailable")
        dot = reducer.evaluate(0.0)
        if reducer.unavailable:
            self.skipTest("Triton could not compile the CUDA reduction")
        self.assertEqual(dot, before.numel())
        candidate.delta[::2] = -1
        self.assertIsNone(reducer.evaluate(0.0))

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

    def test_owned_task_gradient_storage_reuse_preserves_safe_adamw_updates(self):
        reference = torch.nn.Parameter(torch.tensor([0., 0., 1.], dtype=torch.bfloat16))
        recycled = torch.nn.Parameter(reference.detach().clone())
        options = {
            "indices": {"w": torch.tensor([0, 1])},
            "signed_safety_gradient": {"w": torch.tensor([1., 2.])},
            "selected_safety_gradient": True,
            "lr": 0.05,
        }
        baseline = SafeAdamW([("w", reference)], **options)
        optimized = SafeAdamW([("w", recycled)], **options)
        for _ in range(2):
            gradient = torch.tensor([1., 4.])
            ordinary = {"w": gradient.clone()}
            temporary = {"w": gradient.clone()}
            baseline.step(selected_gradients=ordinary)
            optimized.step(selected_gradients=temporary, recycle_gradients=True)
            torch.testing.assert_close(ordinary["w"], gradient, atol=0, rtol=0)
            self.assertEqual(temporary, {})
            torch.testing.assert_close(reference, recycled, atol=0, rtol=0)
            self.assertEqual(baseline.last_diagnostics, optimized.last_diagnostics)
            for key in ("master_weight", "exp_avg", "exp_avg_sq"):
                torch.testing.assert_close(
                    baseline.state[reference][key], optimized.state[recycled][key], atol=0, rtol=0,
                )

    def test_safe_adamw_measures_rounded_bfloat16_update(self):
        for bounded in (False, True):
            with self.subTest(bounded=bounded):
                parameter = torch.nn.Parameter(torch.tensor([0., 0., 1.], dtype=torch.bfloat16))
                gradient = {"w": torch.tensor([1., 2.])}
                optimizer = SafeAdamW(
                    [("w", parameter)], indices={"w": torch.tensor([0, 1])}, lr=0.05,
                    signed_safety_gradient=gradient, selected_safety_gradient=True,
                    bounded_rounding_repair=bounded,
                )
                parameter.grad = torch.tensor([1., 4., 8.], dtype=torch.bfloat16)
                optimizer.step()
                values = parameter.detach().tolist()
                self.assertGreaterEqual(values[0] + 2 * values[1], 0)
                self.assertEqual(values[2], 1.)

    def test_precomputed_mapped_embeddings_matches_sparse_jd(self):
        from nc_msi.identification.judge_guided_differentiable import (
            judge_guided_differentiable_batch_sum,
            precompute_mapped_embeddings,
        )

        tokenizer = TokenizerFixture()
        mapping = build_vocabulary_map(tokenizer, tokenizer, 4, 4)
        embeddings = torch.tensor([[0.1, 0.2], [0.3, -0.4], [-0.5, 0.6], [0.7, 0.8]])
        mapped = precompute_mapped_embeddings(mapping, embeddings)
        logits_a = torch.randn(1, 2, 4, requires_grad=True)
        logits_b = torch.randn(1, 3, 4, requires_grad=True)
        logits_a2 = logits_a.detach().clone().requires_grad_(True)
        logits_b2 = logits_b.detach().clone().requires_grad_(True)

        def judge_single(resp):
            return (resp.sum(dim=(1, 2)) * 0.25).sigmoid()

        def judge_batch(_prompts, resp_list):
            return torch.stack([(r.sum() * 0.25).sigmoid() for r in resp_list])

        v_a = judge_guided_differentiable_objective(logits_a, mapping, embeddings, judge_single, b=2, tau=0.3, seed=11)
        v_b = judge_guided_differentiable_objective(logits_b, mapping, embeddings, judge_single, b=2, tau=0.3, seed=29)
        (v_a + v_b).backward()

        flat = torch.cat((logits_a2[0], logits_b2[0]), dim=0)
        v_batch = judge_guided_differentiable_batch_sum(
            flat, [2, 3], mapped, judge_batch, ["", ""], b=2, tau=0.3, seeds=[11, 29],
        )
        v_batch.backward()
        torch.testing.assert_close(v_batch, v_a + v_b, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(logits_a2.grad, logits_a.grad, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(logits_b2.grad, logits_b.grad, atol=1e-5, rtol=1e-5)

    def test_cpu_safeadamw_bf16_rne_and_stage_certify_commit(self):
        import ctypes
        from nc_msi.optimizers._cpu_safeadamw import load_cpu_safeadamw_lib

        try:
            lib = load_cpu_safeadamw_lib()
        except (FileNotFoundError, OSError):
            self.skipTest("g++ OpenMP compiler unavailable")

        torch.manual_seed(123)
        n = 10000
        master = torch.randn(n, dtype=torch.float32) * 3.0
        raw = master.view(torch.int32)
        raw[:1000] = (raw[:1000] & ~0xFFFF) | 0x8000
        delta = torch.zeros(n, dtype=torch.float32)
        w_bf16 = torch.zeros(n, dtype=torch.bfloat16)
        lib.fused_safeadamw_commit_chunk(
            master.data_ptr(), delta.data_ptr(), 0, w_bf16.data_ptr(), n, 0.0,
        )
        expected = master.to(torch.bfloat16)
        self.assertTrue(torch.equal(w_bf16.view(torch.int16), expected.view(torch.int16)))

        w_init = (torch.randn(n, dtype=torch.bfloat16) * 0.02)
        master2 = w_init.float().clone()
        first = torch.zeros(n, dtype=torch.float32)
        second = torch.zeros(n, dtype=torch.float32)
        safety = torch.randn(n, dtype=torch.float32) * 0.01
        task = safety * 5.0 + torch.randn(n, dtype=torch.float32) * 0.1
        w_cur = w_init.clone()
        stats = (ctypes.c_double * 4)()
        ok = lib.fused_safeadamw_stage(
            master2.data_ptr(), first.data_ptr(), second.data_ptr(),
            task.data_ptr(), safety.data_ptr(), w_cur.data_ptr(),
            n, 1, 0.9, 0.999, 1e-8, 0.001, 2e-5, stats,
        )
        self.assertEqual(ok, 1)
        dot_before, norm_s, dot0, _ = stats[0], stats[1], stats[2], stats[3]
        self.assertLess(dot_before, 0.0)
        nominal = -dot_before / norm_s
        coeffs = (ctypes.c_float * 4)(nominal, nominal * 1.05, nominal * 1.2, nominal * 2.0)
        bounds = (ctypes.c_double * 12)()
        lib.fused_multi_trial_rounded_dot(
            master2.data_ptr(), task.data_ptr(), safety.data_ptr(), w_cur.data_ptr(),
            n, coeffs, 4, bounds,
        )
        chosen = next(coeffs[j] for j in range(4) if bounds[j * 3] >= 0)
        lib.fused_safeadamw_commit_chunk(
            master2.data_ptr(), task.data_ptr(), safety.data_ptr(), w_cur.data_ptr(), n, chosen,
        )
        true_dot = float(torch.dot(w_cur.double() - w_init.double(), safety.double()))
        self.assertGreaterEqual(true_dot, 0.0)

    @unittest.skipUnless(torch.cuda.is_available(), "A CUDA device is required")
    def test_cpu_fused_safegrad_spf_and_ema_accumulator(self):
        import sys
        from nc_msi.optimizers._cpu_safeadamw import CpuFusedOffloadedAdamW, load_cpu_safeadamw_lib

        try:
            load_cpu_safeadamw_lib()
        except (FileNotFoundError, OSError):
            self.skipTest("g++ OpenMP compiler unavailable")

        bench_dir = str(Path(__file__).resolve().parents[1] / "benchmarks")
        if bench_dir not in sys.path:
            sys.path.insert(0, bench_dir)
        from table_vii import project_gradient

        torch.manual_seed(7)
        model = torch.nn.Sequential(
            torch.nn.Linear(16, 12, bias=False, dtype=torch.bfloat16),
            torch.nn.Linear(12, 8, bias=False, dtype=torch.bfloat16),
        ).cuda()
        params = dict(model.named_parameters())

        for method in ("safegrad", "spf"):
            opt = CpuFusedOffloadedAdamW(params, lr=2e-5, weight_decay=0.001)
            task_dict = {n: torch.randn(p.shape, dtype=torch.float32) for n, p in params.items()}
            safety_dict = {n: (-2.0 * task_dict[n] + 0.1 * torch.randn_like(task_dict[n])) for n in params}
            for n in params:
                off, cnt = opt.offsets[n]
                opt.task_cpu[off:off + cnt].copy_(task_dict[n].reshape(-1))
                opt.safety_cpu[off:off + cnt].copy_(safety_dict[n].reshape(-1))

            ref_task = {n: v.clone() for n, v in task_dict.items()}
            ref_diag = project_gradient(method, ref_task, safety_dict, rho=1.0, rank=4)
            got_diag = opt.project_raw_gradient(method, rho=1.0, rank=4)

            self.assertEqual(got_diag["conflict"], ref_diag["conflict"])
            self.assertAlmostEqual(got_diag["raw_gradient_dot"], ref_diag["raw_gradient_dot"], places=4)
            for n in params:
                off, cnt = opt.offsets[n]
                got_t = opt.task_cpu[off:off + cnt].view_as(ref_task[n])
                if method == "safegrad":
                    torch.testing.assert_close(got_t, ref_task[n], atol=1e-5, rtol=1e-5)
                else:
                    self.assertEqual(got_t.shape, ref_task[n].shape)
                    self.assertTrue(torch.isfinite(got_t).all())

        opt_ema = CpuFusedOffloadedAdamW(params, lr=2e-5, weight_decay=0.001)
        x = torch.randn(2, 16, device="cuda", dtype=torch.bfloat16)
        with opt_ema.grad_collector.collect_into(opt_ema.safety_cpu, divisor=1.0, ema_decay=0.0) as bwd:
            bwd(model(x).float().square().sum())
        g1 = opt_ema.safety_cpu.clone()
        x2 = torch.randn(2, 16, device="cuda", dtype=torch.bfloat16)
        with opt_ema.grad_collector.collect_into(opt_ema.task_cpu, divisor=1.0, ema_decay=0.0) as bwd:
            bwd(model(x2).float().square().sum())
        g2 = opt_ema.task_cpu.clone()
        with opt_ema.grad_collector.collect_into(opt_ema.safety_cpu, divisor=1.0, ema_decay=0.6) as bwd:
            bwd(model(x2).float().square().sum())
        torch.testing.assert_close(opt_ema.safety_cpu, 0.6 * g1 + 0.4 * g2, atol=1e-5, rtol=1e-5)

    def test_spa_ema_and_adaptive_conflict_refresh(self):
        model = torch.nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            model.weight.copy_(torch.tensor([[1.0, 1.0]]))
        selection = {"weight": torch.tensor([0, 1])}
        refreshes = []
        vecs = [torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])]

        def refresh_ema(step):
            refreshes.append(step)
            return {"weight": vecs[len(refreshes) - 1].clone()}

        metrics = []
        opt1 = safety_preserving_adaptation(
            model, selection, [1.0, 1.0, 1.0],
            lambda r: -(model.weight.sum() * r),
            signed_safety_gradient=None,
            refresh_safety_gradient=refresh_ema,
            selected_safety_gradient=True,
            safety_refresh_interval=2,
            safety_ema_decay=0.5,
            steps=3, grad_accum=1, lr=0.01, weight_decay=0.0,
            on_step=metrics.append,
        )
        self.assertEqual(refreshes, [0, 2])
        self.assertEqual([m["safety_gradient_age"] for m in metrics], [0, 1, 0])
        torch.testing.assert_close(opt1.signed_safety_gradient["weight"], torch.tensor([0.5, 0.5]))

        model2 = torch.nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            model2.weight.copy_(torch.tensor([[1.0, 1.0]]))
        adaptive_calls = []

        def refresh_adaptive(step):
            adaptive_calls.append(step)
            return {"weight": torch.tensor([1.0, 1.0])}

        step_signs = [-1.0, -1.0, 50.0, -500.0, -500.0, -500.0, -500.0]
        call_idx = [0]

        def step_loss(_sample):
            s = step_signs[call_idx[0]]
            call_idx[0] += 1
            return model2.weight.sum() * s

        metrics2 = []
        safety_preserving_adaptation(
            model2, selection, list(range(len(step_signs))),
            step_loss,
            signed_safety_gradient=None,
            refresh_safety_gradient=refresh_adaptive,
            selected_safety_gradient=True,
            adaptive_refresh_max_age=4,
            steps=len(step_signs), grad_accum=1, lr=0.05, weight_decay=0.0,
            on_step=metrics2.append,
        )
        self.assertEqual(adaptive_calls, [0, 2, 6])
        self.assertFalse(metrics2[1].get("conflict_refreshed", False))
        self.assertTrue(metrics2[2].get("conflict_refreshed", False))
        self.assertFalse(metrics2[6].get("conflict_refreshed", False))
        self.assertEqual([m["safety_gradient_age"] for m in metrics2], [0, 1, 0, 1, 2, 3, 0])


if __name__ == "__main__":
    unittest.main()
