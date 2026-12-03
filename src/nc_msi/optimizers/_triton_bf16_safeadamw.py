from subprocess import CalledProcessError

import torch

try:
    import triton
    import triton.language as tl
    from triton.compiler.errors import CompilationError
except ImportError:
    triton = None
    CompilationError = RuntimeError


def triton_bf16_available(device):
    return (
        triton is not None
        and torch.version.cuda is not None
        and device.type == "cuda"
        and torch.cuda.get_device_capability(device)[0] >= 8
    )


if triton is not None:
    @triton.jit
    def _bf16_safeadamw_stage_dot_kernel(
        p_ptr, idx_ptr, g_ptr, m_ptr, v_ptr, gs_ptr, partials_ptr,
        n_elements, start_block,
        lr, wd, b1, b2, one_minus_b1, one_minus_b2, inv_bc1, inv_bc2, eps,
        HAS_INDEX: tl.constexpr,
        HAS_SAFETY: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements

        if HAS_INDEX:
            p_offs = tl.load(idx_ptr + offs, mask=mask, other=0).to(tl.int64)
            p_bf16 = tl.load(p_ptr + p_offs, mask=mask, other=0)
        else:
            p_bf16 = tl.load(p_ptr + offs, mask=mask, other=0)
        pf = p_bf16.to(tl.float32)
        gf = tl.load(g_ptr + offs, mask=mask, other=0).to(tl.float32)
        mf = tl.load(m_ptr + offs, mask=mask, other=0).to(tl.float32)
        vf = tl.load(v_ptr + offs, mask=mask, other=0).to(tl.float32)

        mf = b1 * mf + one_minus_b1 * gf
        vf = b2 * vf + one_minus_b2 * gf * gf
        tl.store(m_ptr + offs, mf.to(tl.bfloat16), mask=mask)
        tl.store(v_ptr + offs, vf.to(tl.bfloat16), mask=mask)

        denom = tl.sqrt(vf * inv_bc2) + eps
        delta = -lr * ((mf * inv_bc1) / denom + wd * pf)
        tl.store(g_ptr + offs, delta.to(tl.bfloat16), mask=mask)

        if HAS_SAFETY:
            sf = tl.load(gs_ptr + offs, mask=mask, other=0).to(tl.float32)
            sf64 = sf.to(tl.float64)
            w_cand = (pf + delta).to(tl.bfloat16).to(tl.float32)
            realized = tl.where(mask, (w_cand - pf).to(tl.float64), 0.0)
            d64 = tl.where(mask, delta.to(tl.float64), 0.0)
            s64 = tl.where(mask, sf64, 0.0)
            out_off = (start_block + pid) * 3
            tl.store(partials_ptr + out_off, tl.sum(d64 * s64, axis=0))
            tl.store(partials_ptr + out_off + 1, tl.sum(realized * s64, axis=0))
            tl.store(partials_ptr + out_off + 2, tl.sum(s64 * s64, axis=0))

    @triton.jit
    def _bf16_multi_trial_dot_kernel(
        p_ptr, idx_ptr, d_ptr, gs_ptr, trials_ptr, partials_ptr,
        n_elements, start_block,
        HAS_INDEX: tl.constexpr,
        NUM_TRIALS: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements

        if HAS_INDEX:
            p_offs = tl.load(idx_ptr + offs, mask=mask, other=0).to(tl.int64)
            pf = tl.load(p_ptr + p_offs, mask=mask, other=0).to(tl.float32)
        else:
            pf = tl.load(p_ptr + offs, mask=mask, other=0).to(tl.float32)
        df = tl.load(d_ptr + offs, mask=mask, other=0).to(tl.float32)
        sf = tl.load(gs_ptr + offs, mask=mask, other=0).to(tl.float32)
        s64 = tl.where(mask, sf.to(tl.float64), 0.0)
        base_out = (start_block + pid) * NUM_TRIALS

        for j in tl.static_range(NUM_TRIALS):
            coeff = tl.load(trials_ptr + j)
            w_new = (pf + df + coeff * sf).to(tl.bfloat16).to(tl.float32)
            realized = tl.where(mask, (w_new - pf).to(tl.float64), 0.0)
            tl.store(partials_ptr + base_out + j, tl.sum(realized * s64, axis=0))

    @triton.jit
    def _bf16_commit_kernel(
        p_ptr, idx_ptr, d_ptr, gs_ptr, changed_ptr, coeff, n_elements, start_block,
        HAS_INDEX: tl.constexpr,
        HAS_PROJ: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements

        if HAS_INDEX:
            p_offs = tl.load(idx_ptr + offs, mask=mask, other=0).to(tl.int64)
            p_old = tl.load(p_ptr + p_offs, mask=mask, other=0)
        else:
            p_old = tl.load(p_ptr + offs, mask=mask, other=0)
        pf = p_old.to(tl.float32)
        df = tl.load(d_ptr + offs, mask=mask, other=0).to(tl.float32)
        if HAS_PROJ:
            sf = tl.load(gs_ptr + offs, mask=mask, other=0).to(tl.float32)
            upd = (pf + df + coeff * sf).to(tl.bfloat16)
        else:
            upd = (pf + df).to(tl.bfloat16)
        if HAS_INDEX:
            tl.store(p_ptr + p_offs, upd, mask=mask)
        else:
            tl.store(p_ptr + offs, upd, mask=mask)
        changed = tl.where(mask & (upd != p_old), 1, 0).to(tl.int64)
        tl.store(changed_ptr + start_block + pid, tl.sum(changed, axis=0))

    @triton.jit
    def _bf16_ema_accum_kernel(
        buf_ptr, g_ptr, ema, scale, n_elements,
        INIT_ZERO: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        gf = tl.load(g_ptr + offs, mask=mask, other=0).to(tl.float32)
        if INIT_ZERO:
            out = scale * gf
        else:
            bf = tl.load(buf_ptr + offs, mask=mask, other=0).to(tl.float32)
            out = ema * bf + scale * gf
        tl.store(buf_ptr + offs, out.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _bf16_backup_perturb_kernel(
        p_ptr, bak_ptr, sigma, seed, n_elements,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        p_bf16 = tl.load(p_ptr + offs, mask=mask, other=0)
        tl.store(bak_ptr + offs, p_bf16, mask=mask)
        noise = tl.randn(seed, offs)
        pert = (p_bf16.to(tl.float32) + sigma * noise).to(tl.bfloat16)
        tl.store(p_ptr + offs, pert, mask=mask)


def triton_bf16_ema_update(buf, grad, *, ema_decay, scale, init_zero):
    if triton_bf16_available(buf.device) and buf.dtype == torch.bfloat16 and buf.is_contiguous():
        n = grad.numel()
        block = 2048
        grid = (triton.cdiv(n, block),)
        try:
            with torch.cuda.device(buf.device):
                _bf16_ema_accum_kernel[grid](
                    buf.view(-1), grad.reshape(-1),
                    float(ema_decay), float(scale), n,
                    INIT_ZERO=init_zero, BLOCK_SIZE=block,
                )
            return
        except (CalledProcessError, CompilationError, OSError):
            pass
    if init_zero:
        buf.copy_(grad.float().mul(scale).to(buf.dtype))
    else:
        buf.copy_(buf.float().mul_(ema_decay).add_(grad.float(), alpha=scale).to(buf.dtype))


def triton_backup_and_perturb(param, backup, *, sigma, seed):
    if triton_bf16_available(param.device) and param.dtype == torch.bfloat16 and param.is_contiguous():
        n = param.numel()
        block = 2048
        grid = (triton.cdiv(n, block),)
        try:
            with torch.cuda.device(param.device):
                _bf16_backup_perturb_kernel[grid](
                    param.detach().view(-1), backup.view(-1),
                    float(sigma), int(seed) & 0x7FFFFFFF, n,
                    BLOCK_SIZE=block,
                )
            return
        except (CalledProcessError, CompilationError, OSError):
            pass
    backup.copy_(param.detach())
    rng = torch.Generator(device=param.device).manual_seed(int(seed) % (2**63 - 1))
    noise = torch.empty(param.shape, dtype=torch.float32, device=param.device).normal_(generator=rng)
    param.detach().copy_((param.detach().float() + sigma * noise).to(param.dtype))
