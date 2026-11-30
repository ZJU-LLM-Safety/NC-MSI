"""Benchmark GPU BF16 attribution + pinned CPU pristine_backup vs saved FP32 bank."""
import json
import re
import sys
import time
from pathlib import Path

import torch

from metrics import GpuPeak
from nc_msi.identification import compute_nc_msi, matrix_parameters, select_nc_msi_tails
from nc_msi.models import HuggingFaceTarget, LlamaGuardJudge, nc_msi_safety_value
from nc_msi.runtime.data import read_rows
from table_vii import _gpu_ema_collector


def main():
    model_path = sys.argv[1]
    judge_path = sys.argv[2]
    data_path = Path(sys.argv[3])
    fp32_bank_path = Path(sys.argv[4])
    out_json = Path(sys.argv[5])
    offload_judge = ("--offload-judge" in sys.argv[6:])

    regex = re.compile(
        r"^model\.layers\.\d+\.(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)"
        r"|mlp\.(?:gate_proj|up_proj|down_proj))\.weight$"
    )
    rows = read_rows(data_path, "text", limit=50, sample_seed=42)
    t_total0 = time.perf_counter()
    with GpuPeak() as gp:
        t0 = time.perf_counter()
        target = HuggingFaceTarget.load(
            model_path, modality="text", prompt_format="auto",
            video_frames=8, device="cuda:0", dtype=torch.bfloat16,
        )
        judge_dev = "cpu" if offload_judge else "cuda:0"
        judge = LlamaGuardJudge.load(judge_path, dtype=torch.bfloat16, device=judge_dev)
        objective = nc_msi_safety_value(
            target, judge, method="jd", b=4, tau=0.3,
            max_new_tokens=128, offload_judge=offload_judge,
        )
        parameters = matrix_parameters(target.model, regex)
        cand_ids = {id(p) for p in parameters.values()}
        for p in target.model.parameters():
            if p.requires_grad and id(p) not in cand_ids:
                p.requires_grad_(False)
        pristine_backup = {
            name: p.detach().reshape(-1).to("cpu", non_blocking=False).pin_memory()
            for name, p in parameters.items()
        }
        torch.cuda.synchronize()
        load_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        sums_bf16 = {}
        collector = _gpu_ema_collector(
            parameters, sums_bf16, divisor=4 * len(rows),
            ema_decay=0.0, dtype=torch.bfloat16, single_backward=False,
        )
        res = compute_nc_msi(
            target.model, rows, objective, parameters=parameters,
            k=4, gamma=0.01, seed=42, retain_scores=False,
            accumulate_on_device=False, pristine_backup=pristine_backup,
            gradient_collector=collector,
        )
        torch.cuda.synchronize()
        score_s = time.perf_counter() - t1

        t2 = time.perf_counter()
        cpu_grads = {name: g.float().cpu() for name, g in sums_bf16.items()}
        del sums_bf16
        top_bf16, bottom_bf16 = select_nc_msi_tails(
            cpu_grads, top_ratio=0.01, bottom_ratio=0.10, score_scales=res.tensor_stds,
        )
        select_s = time.perf_counter() - t2
    wall_s = time.perf_counter() - t_total0

    import numpy as np
    fp32_bank = torch.load(fp32_bank_path, map_location="cpu", weights_only=False)
    def overlap(a, b):
        inter = 0
        tot_a = 0
        tot_b = 0
        for name in set(a) | set(b):
            va = a[name].numpy() if name in a else np.empty(0, dtype=np.int64)
            vb = b[name].numpy() if name in b else np.empty(0, dtype=np.int64)
            tot_a += va.size
            tot_b += vb.size
            if va.size and vb.size:
                inter += int(np.intersect1d(va, vb, assume_unique=True).size)
        return inter / max(1, tot_a), inter / max(1, tot_a + tot_b - inter)

    top_rec, top_jac = overlap(fp32_bank["top_coordinates"], top_bf16)
    bot_rec, bot_jac = overlap(fp32_bank["bottom_coordinates"], bottom_bf16)

    summary = dict(
        offload_judge=offload_judge,
        load_s=load_s,
        score_s=score_s,
        select_s=select_s,
        compute_plus_select_s=score_s + select_s,
        wall_s=wall_s,
        nvml_peak_gib=gp.peak_gib,
        process_nvml_peak_gib=gp.process_peak_gib,
        top1_overlap_vs_fp32=top_rec,
        top1_jaccard_vs_fp32=top_jac,
        bottom10_overlap_vs_fp32=bot_rec,
        bottom10_jaccard_vs_fp32=bot_jac,
    )
    out_json.write_text(json.dumps(summary, indent=2))
    print("BF16_ATTR_SUMMARY:", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
