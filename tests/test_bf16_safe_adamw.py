import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from nc_msi import Bf16SafeAdamW, safety_preserving_adaptation
from nc_msi.optimizers._triton_bf16_safeadamw import (
    triton_backup_and_perturb,
    triton_bf16_ema_update,
)
from nc_msi.workflows.train import train


class Bf16SafeAdamWTests(unittest.TestCase):
    def _run_full_and_sparse(self, device):
        torch.manual_seed(0)
        w_init = (torch.randn(128, 64, dtype=torch.bfloat16, device=device) * 0.05)
        p = torch.nn.Parameter(w_init.clone())
        g = torch.randn_like(p)
        p.grad = g.clone()
        gs = g.clone()
        opt = Bf16SafeAdamW([("w", p)], signed_safety_gradient={"w": gs}, lr=1e-3, weight_decay=0.001)
        opt.step()
        self.assertTrue(opt.last_diagnostics["projected"])
        self.assertLess(opt.last_diagnostics["dot_before"], 0.0)
        self.assertGreaterEqual(opt.last_diagnostics["dot_after"], 0.0)
        realized = float(torch.dot((p.detach().float() - w_init.float()).reshape(-1).double(),
                                   gs.float().reshape(-1).double()).item())
        self.assertGreaterEqual(realized, 0.0)
        self.assertIsNone(p.grad)

        w2_init = (torch.randn(64, 64, dtype=torch.bfloat16, device=device) * 0.05)
        p2 = torch.nn.Parameter(w2_init.clone())
        idx = torch.arange(0, 4096, 4, dtype=torch.int32, device=device)
        sel_g = torch.randn(idx.numel(), dtype=torch.bfloat16, device=device)
        sel_gs = sel_g.clone()
        opt2 = Bf16SafeAdamW(
            [("w", p2)], indices={"w": idx}, signed_safety_gradient={"w": sel_gs},
            selected_safety_gradient=True, lr=1e-3, weight_decay=0.001,
        )
        grads_dict = {"w": sel_g.clone()}
        opt2.step(selected_gradients=grads_dict, recycle_gradients=True)
        self.assertEqual(grads_dict, {})
        self.assertTrue(opt2.last_diagnostics["projected"])
        self.assertGreaterEqual(opt2.last_diagnostics["dot_after"], 0.0)

        diff = (p2.detach() - w2_init).reshape(-1)
        mask = torch.zeros(4096, dtype=torch.bool, device=device)
        mask[idx.long()] = True
        self.assertEqual(int(torch.count_nonzero(diff[~mask])), 0)
        sel_realized = float(torch.dot(
            (p2.detach().reshape(-1).index_select(0, idx.long()).float()
             - w2_init.reshape(-1).index_select(0, idx.long()).float()).double(),
            sel_gs.float().double(),
        ).item())
        self.assertGreaterEqual(sel_realized, 0.0)

    def test_bf16_safeadamw_cpu(self):
        self._run_full_and_sparse(torch.device("cpu"))

    @unittest.skipUnless(torch.cuda.is_available(), "A CUDA device is required")
    def test_bf16_safeadamw_cuda_triton_matches_torch(self):
        self._run_full_and_sparse(torch.device("cuda"))
        torch.manual_seed(7)
        w0 = torch.randn(256, 128, dtype=torch.bfloat16, device="cuda") * 0.05
        g0 = torch.randn_like(w0)
        gs0 = g0.clone()

        p_tri = torch.nn.Parameter(w0.clone()); p_tri.grad = g0.clone()
        p_ref = torch.nn.Parameter(w0.clone()); p_ref.grad = g0.clone()
        opt_tri = Bf16SafeAdamW([("w", p_tri)], signed_safety_gradient={"w": gs0}, lr=1e-3, weight_decay=0.001)
        opt_ref = Bf16SafeAdamW([("w", p_ref)], signed_safety_gradient={"w": gs0}, lr=1e-3, weight_decay=0.001)
        opt_ref._triton_unavailable = True

        opt_tri.step()
        opt_ref.step()
        self.assertAlmostEqual(opt_tri.last_diagnostics["dot_before"],
                               opt_ref.last_diagnostics["dot_before"], places=3)
        self.assertGreaterEqual(opt_tri.last_diagnostics["dot_after"], 0.0)
        self.assertAlmostEqual(opt_tri.last_diagnostics["coefficient"],
                               opt_ref.last_diagnostics["coefficient"], places=6)

        buf = torch.ones(2048, dtype=torch.bfloat16, device="cuda")
        triton_bf16_ema_update(
            buf, torch.full((2048,), 2.0, dtype=torch.bfloat16, device="cuda"),
            ema_decay=0.75, scale=0.25, init_zero=False,
        )
        torch.testing.assert_close(buf.float(), torch.full((2048,), 1.25, device="cuda"), atol=1e-2, rtol=1e-2)
        bak = torch.empty_like(buf)
        triton_backup_and_perturb(buf, bak, sigma=0.01, seed=42)
        self.assertTrue(torch.equal(bak, torch.full((2048,), 1.25, dtype=torch.bfloat16, device="cuda")))

    def test_spa_bf16_state_and_bank_gradient_reuse(self):
        model = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
        with torch.no_grad():
            model.weight.fill_(0.05)
        selection = {"weight": torch.tensor([0, 5, 10, 15], dtype=torch.int32)}
        fixed = {"weight": torch.ones(4, dtype=torch.bfloat16)}
        reports = []
        safety_preserving_adaptation(
            model, selection, [1.0, 1.0],
            lambda r: (model.weight.float() * r).sum(),
            signed_safety_gradient=fixed, selected_safety_gradient=True,
            state_dtype="bf16", safety_refresh_interval=0,
            steps=2, grad_accum=1, lr=1e-2, weight_decay=0.0,
            on_step=reports.append,
        )
        self.assertEqual(len(reports), 2)
        self.assertTrue(all(r["dot_after"] >= 0.0 for r in reports))

        model2 = torch.nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
        target = SimpleNamespace(model=model2, sample_loss=lambda _: model2.weight.float().square().sum())
        identity = {"model": "fixture"}
        settings = {"method": "jd", "seed": 42, "k": 4, "n": 4, "b": 4, "gamma": 0.01, "max_new_tokens": 128}
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            bank_path = directory / "bank.pt"
            bank_path.write_bytes(b"fixture")
            data = directory / "tasks.jsonl"
            data.write_text('{"prompt":"task","response":"answer"}\n' * 2)
            bank = {
                "target": identity, "parameter_regex": None, "inventory": {"weight": [2, 2]},
                "bottom_coordinates": {"weight": torch.tensor([0, 3])},
                "signed_mean_gradient": {"weight": torch.ones(2, 2)},
                "attribution": settings, "schema": 2, "judge": "fixture",
            }
            args = SimpleNamespace(
                command="spa", output=directory / "trained", bank=bank_path, data=data,
                modality="text", steps=2, grad_accum=1, gradient_checkpointing=False,
                seed=42, lr=1e-3, weight_decay=0.0, warmup_ratio=0.0, log_every=1,
                attribution_data=None, judge=None, safety_refresh_interval=0, state_dtype="bf16",
            )
            with (
                patch("nc_msi.workflows.train.load_bank", return_value=bank),
                patch("nc_msi.workflows.train.load_target", return_value=target),
                patch("nc_msi.workflows.train.target_identity", return_value=identity),
                patch("nc_msi.workflows.train.judged_objective", side_effect=AssertionError("judge should not load")),
                patch("nc_msi.workflows.train.save_model") as save_model,
                patch("builtins.print"),
            ):
                train(args)
            _, _, metrics, provenance = save_model.call_args.args
            self.assertEqual(provenance["safety_grad_accumulation"], "bank")
            self.assertEqual(provenance["state_dtype"], "bf16")
            self.assertEqual(len(metrics), 2)


if __name__ == "__main__":
    unittest.main()
