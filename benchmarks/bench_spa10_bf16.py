import argparse
import random, re, time
from pathlib import Path
from statistics import median
import torch
import triton
import triton.language as tl

from metrics import GpuPeak
from nc_msi.identification import matrix_parameters
from nc_msi.models import HuggingFaceTarget
from nc_msi.runtime.artifacts import load_bank
from nc_msi.runtime.data import read_rows


@triton.jit
def _idx_bf16_safeadamw_stage_kernel(
    p_ptr, idx_ptr, g_ptr, m_ptr, v_ptr, gs_ptr, partials_ptr,
    n_elements, start_block,
    lr, wd, b1, b2, om_b1, om_b2, inv_bc1, inv_bc2, eps,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    p_offs = tl.load(idx_ptr + offs, mask=mask, other=0).to(tl.int64)
    pf = tl.load(p_ptr + p_offs, mask=mask, other=0).to(tl.float32)
    gf = tl.load(g_ptr + offs, mask=mask, other=0).to(tl.float32)
    mf = tl.load(m_ptr + offs, mask=mask, other=0).to(tl.float32)
    vf = tl.load(v_ptr + offs, mask=mask, other=0).to(tl.float32)
    sf = tl.load(gs_ptr + offs, mask=mask, other=0).to(tl.float32)

    mf = b1 * mf + om_b1 * gf
    vf = b2 * vf + om_b2 * gf * gf
    tl.store(m_ptr + offs, mf.to(tl.bfloat16), mask=mask)
    tl.store(v_ptr + offs, vf.to(tl.bfloat16), mask=mask)

    denom = tl.sqrt(vf * inv_bc2) + eps
    delta = -lr * ((mf * inv_bc1) / denom + wd * pf)
    tl.store(g_ptr + offs, delta.to(tl.bfloat16), mask=mask)

    w_cand = (pf + delta).to(tl.bfloat16).to(tl.float32)
    s64 = tl.where(mask, sf.to(tl.float64), 0.0)
    d64 = tl.where(mask, delta.to(tl.float64), 0.0)
    r64 = tl.where(mask, (w_cand - pf).to(tl.float64), 0.0)
    out = (start_block + pid) * 3
    tl.store(partials_ptr + out, tl.sum(d64 * s64, axis=0))
    tl.store(partials_ptr + out + 1, tl.sum(r64 * s64, axis=0))
    tl.store(partials_ptr + out + 2, tl.sum(s64 * s64, axis=0))


@triton.jit
def _idx_bf16_commit_kernel(
    p_ptr, idx_ptr, d_ptr, gs_ptr, coeff, n_elements,
    HAS_PROJ: tl.constexpr, BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    p_offs = tl.load(idx_ptr + offs, mask=mask, other=0).to(tl.int64)
    pf = tl.load(p_ptr + p_offs, mask=mask, other=0).to(tl.float32)
    df = tl.load(d_ptr + offs, mask=mask, other=0).to(tl.float32)
    if HAS_PROJ:
        sf = tl.load(gs_ptr + offs, mask=mask, other=0).to(tl.float32)
        upd = pf + df + coeff * sf
    else:
        upd = pf + df
    tl.store(p_ptr + p_offs, upd.to(tl.bfloat16), mask=mask)


def main():
    parser = argparse.ArgumentParser(description="Measure the SPA 10% BF16 Triton optimizer on CUDA.")
    parser.add_argument("--model", required=True, help="Model identifier or local checkpoint")
    parser.add_argument("--bank", required=True, type=Path, help="NC-MSI bank for the model")
    parser.add_argument("--data", required=True, type=Path, help="Downstream training JSONL")
    args = parser.parse_args()

    torch.manual_seed(42)
    bank = load_bank(args.bank)
    target = HuggingFaceTarget.load(
        args.model, modality="text", prompt_format="auto",
        video_frames=8, device="cuda:0", dtype=torch.bfloat16,
    )
    target.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    target.model.train()
    candidates = matrix_parameters(target.model, re.compile(bank["parameter_regex"]))
    cand_ids = {id(p) for p in candidates.values()}
    for p in target.model.parameters():
        if p.requires_grad and id(p) not in cand_ids:
            p.requires_grad_(False)
    selection = {
        name: idx.to(device="cuda:0", dtype=torch.int32)
        for name, idx in bank["bottom_coordinates"].items()
    }
    m_buf = {name: torch.zeros(idx.numel(), dtype=torch.bfloat16, device="cuda:0") for name, idx in selection.items()}
    v_buf = {name: torch.zeros(idx.numel(), dtype=torch.bfloat16, device="cuda:0") for name, idx in selection.items()}
    gs_buf = {name: torch.randn(idx.numel(), dtype=torch.bfloat16, device="cuda:0") * 1e-3 for name, idx in selection.items()}
    g_acc = {name: torch.zeros(idx.numel(), dtype=torch.bfloat16, device="cuda:0") for name, idx in selection.items()}

    block = 2048
    total_blocks = sum(triton.cdiv(idx.numel(), block) for idx in selection.values())
    partials3 = torch.empty((total_blocks, 3), dtype=torch.float64, device="cuda:0")

    rows = read_rows(args.data, "text", training=True, limit=4000)
    random.Random(42).shuffle(rows)
    prepared = [target.prepare_supervision(r) for r in rows[:7 * 4]]

    handles = []
    for name, param in candidates.items():
        idx = selection[name]
        dst = g_acc[name]
        def _make(i, d):
            def _hook(p):
                if p.grad is not None:
                    d.add_(p.grad.detach().reshape(-1).index_select(0, i))
                    p.grad = None
            return _hook
        handles.append(param.register_post_accumulate_grad_hook(_make(idx, dst)))

    times, opt_times = [], []
    torch.cuda.reset_peak_memory_stats()
    with GpuPeak() as gp:
        for step in range(7):
            batch = prepared[step * 4:(step + 1) * 4]
            for buf in g_acc.values():
                buf.zero_()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for sample in batch:
                loss = target.supervised_loss(sample)
                (loss / 4).backward()
            torch.cuda.synchronize()
            t1 = time.perf_counter()

            s_idx = step + 1
            inv_bc1 = 1.0 / (1.0 - 0.9 ** s_idx)
            inv_bc2 = 1.0 / (1.0 - 0.999 ** s_idx)
            offset = 0
            for name, param in candidates.items():
                idx = selection[name]
                n = idx.numel()
                nb = triton.cdiv(n, block)
                _idx_bf16_safeadamw_stage_kernel[(nb,)](
                    param.detach().view(-1), idx, g_acc[name], m_buf[name], v_buf[name],
                    gs_buf[name], partials3.view(-1), n, offset,
                    2e-5, 0.001, 0.9, 0.999, 0.1, 0.001, inv_bc1, inv_bc2, 1e-8,
                    BLOCK_SIZE=block,
                )
                offset += nb
            dot_nom, dot_real, norm_sq = partials3[:offset].sum(dim=0).tolist()
            coeff = max(-dot_nom / norm_sq, -dot_real / norm_sq) if (dot_real < 0 and norm_sq > 0) else 0.0
            has_proj = coeff != 0.0
            for name, param in candidates.items():
                idx = selection[name]
                n = idx.numel()
                nb = triton.cdiv(n, block)
                _idx_bf16_commit_kernel[(nb,)](
                    param.detach().view(-1), idx, g_acc[name], gs_buf[name],
                    float(coeff), n, HAS_PROJ=has_proj, BLOCK_SIZE=block,
                )
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            print(f"step {step+1} (warm={step<2}): tot={t2-t0:.3f}s task={t1-t0:.3f}s opt={t2-t1:.4f}s proj={has_proj}", flush=True)
            if step >= 2:
                times.append(t2 - t0)
                opt_times.append(t2 - t1)

    for h in handles:
        h.remove()
    print(f"BF16_SPA10_SUMMARY: median_s={median(times):.3f}s extrap_1000={median(times)*1000/60:.2f}m opt={median(opt_times):.4f}s nvml={gp.peak_gib:.2f}G proc_nvml={gp.process_peak_gib:.2f}G")


if __name__ == "__main__":
    main()
