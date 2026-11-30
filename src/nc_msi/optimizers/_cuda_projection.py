"""Fused CUDA/Triton kernels for SafeAdamW stage, multi-trial rounded projection, and commit."""

import math
import struct
from subprocess import CalledProcessError

import torch

try:
    import triton
    import triton.language as tl
    from triton.compiler.errors import CompilationError
except ImportError:
    triton = None


if triton is not None:
    @triton.jit
    def _rounded_dot_partials(before, delta, center, safety, coefficient, partials,
                              start, size, block_size: tl.constexpr):
        block = tl.program_id(0)
        index = block * block_size + tl.arange(0, block_size)
        valid = index < size
        old = tl.load(before + index, valid, other=0).to(tl.float64)
        change = tl.load(delta + index, valid, other=0)
        master = tl.load(center + index, valid, other=0).to(tl.float32)
        direction = tl.load(safety + index, valid, other=0)
        scaled = direction * coefficient
        separate = (change + scaled + master).to(tl.bfloat16).to(tl.float64)
        fused = (tl.fma(direction, coefficient, change) + master).to(tl.bfloat16).to(tl.float64)
        s = direction.to(tl.float64)
        a = (separate - old) * s
        b = (fused - old) * s
        offset = 3 * (start + block)
        tl.store(partials + offset, tl.sum(tl.minimum(a, b, propagate_nan=tl.PropagateNan.ALL), 0))
        tl.store(partials + offset + 1, tl.sum(tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL), 0))
        tl.store(partials + offset + 2, tl.sum(tl.maximum(tl.abs(a), tl.abs(b),
                                                       propagate_nan=tl.PropagateNan.ALL), 0))

    @triton.jit
    def _multi_trial_rounded_dot_kernel(
        param_ptr, idx_ptr, delta_ptr, master_ptr, safety_ptr, coeffs_ptr, partials_ptr,
        start_block, size,
        HAS_INDEX: tl.constexpr,
        CENTER_IS_PARAM: tl.constexpr,
        NUM_TRIALS: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        block = tl.program_id(0)
        offs = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        valid = offs < size
        if HAS_INDEX:
            p_offs = tl.load(idx_ptr + offs, mask=valid, other=0).to(tl.int64)
            old_bf16 = tl.load(param_ptr + p_offs, mask=valid, other=0)
        else:
            old_bf16 = tl.load(param_ptr + offs, mask=valid, other=0)
        old = old_bf16.to(tl.float64)
        change = tl.load(delta_ptr + offs, mask=valid, other=0.0)
        if CENTER_IS_PARAM:
            master = old_bf16.to(tl.float32)
        else:
            master = tl.load(master_ptr + offs, mask=valid, other=0.0).to(tl.float32)
        direction = tl.load(safety_ptr + offs, mask=valid, other=0.0)
        s = direction.to(tl.float64)
        base_out = (start_block + block) * (NUM_TRIALS * 3)
        for j in tl.static_range(NUM_TRIALS):
            coeff = tl.load(coeffs_ptr + j)
            scaled = direction * coeff
            separate = ((change + scaled) + master).to(tl.bfloat16).to(tl.float64)
            fused = (tl.fma(direction, coeff, change) + master).to(tl.bfloat16).to(tl.float64)
            a = (separate - old) * s
            b = (fused - old) * s
            lo = tl.minimum(a, b, propagate_nan=tl.PropagateNan.ALL)
            hi = tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)
            mg = tl.maximum(tl.abs(a), tl.abs(b), propagate_nan=tl.PropagateNan.ALL)
            out_off = base_out + j * 3
            tl.store(partials_ptr + out_off, tl.sum(lo, 0))
            tl.store(partials_ptr + out_off + 1, tl.sum(hi, 0))
            tl.store(partials_ptr + out_off + 2, tl.sum(mg, 0))

    @triton.jit
    def _multi_trial_sep_dot_kernel(
        param_ptr, idx_ptr, delta_ptr, master_ptr, safety_ptr, coeffs_ptr, partials_ptr,
        start_block, size, stride,
        HAS_INDEX: tl.constexpr,
        NUM_TRIALS: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        block = tl.program_id(0)
        offs = (block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)) * stride
        valid = offs < size
        if HAS_INDEX:
            p_offs = tl.load(idx_ptr + offs, mask=valid, other=0).to(tl.int64)
            old_bf16 = tl.load(param_ptr + p_offs, mask=valid, other=0)
        else:
            old_bf16 = tl.load(param_ptr + offs, mask=valid, other=0)
        old = old_bf16.to(tl.float64)
        change = tl.load(delta_ptr + offs, mask=valid, other=0.0).to(tl.float32)
        master = tl.load(master_ptr + offs, mask=valid, other=0.0).to(tl.float32)
        direction = tl.load(safety_ptr + offs, mask=valid, other=0.0).to(tl.float32)
        s = direction.to(tl.float64)
        base_out = (start_block + block) * (NUM_TRIALS * 2)
        for j in tl.static_range(NUM_TRIALS):
            coeff = tl.load(coeffs_ptr + j)
            separate = ((change + direction * coeff) + master).to(tl.bfloat16).to(tl.float64)
            term = tl.where(valid, (separate - old) * s, 0.0)
            out_off = base_out + j * 2
            tl.store(partials_ptr + out_off, tl.sum(term, 0))
            tl.store(partials_ptr + out_off + 1, tl.sum(tl.abs(term), 0))

    @triton.jit
    def _fused_safe_adamw_stage_kernel(
        param_ptr, idx_ptr, grad_ptr, delta_out_ptr, safety_ptr,
        master_ptr, exp_avg_ptr, exp_avg_sq_ptr, max_exp_avg_sq_ptr,
        partials_ptr, invalid_ptr,
        start_block, size,
        beta1, beta2, one_minus_beta1, one_minus_beta2,
        inv_bc1, inv_bc2, eps, weight_decay, neg_lr,
        HAS_INDEX: tl.constexpr,
        HAS_GRAD: tl.constexpr,
        HAS_STATE: tl.constexpr,
        INIT_MASTER: tl.constexpr,
        USE_AMSGRAD: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        block = tl.program_id(0)
        offs = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        valid = offs < size
        if HAS_INDEX:
            p_offs = tl.load(idx_ptr + offs, mask=valid, other=0).to(tl.int64)
            w_bf16 = tl.load(param_ptr + p_offs, mask=valid, other=0)
        else:
            w_bf16 = tl.load(param_ptr + offs, mask=valid, other=0)
        if INIT_MASTER:
            master = w_bf16.to(tl.float32)
            tl.store(master_ptr + offs, master, mask=valid)
        else:
            master = tl.load(master_ptr + offs, mask=valid, other=0.0)

        s = tl.load(safety_ptr + offs, mask=valid, other=0.0)
        bad = (s != s) | (tl.abs(s) == float("inf"))

        if HAS_GRAD:
            g = tl.load(grad_ptr + offs, mask=valid, other=0.0).to(tl.float32)
            bad = bad | (g != g) | (tl.abs(g) == float("inf"))
            if HAS_STATE:
                m_old = tl.load(exp_avg_ptr + offs, mask=valid, other=0.0)
                v_old = tl.load(exp_avg_sq_ptr + offs, mask=valid, other=0.0)
                bad = bad | (v_old != v_old) | (tl.abs(v_old) == float("inf"))
                m = m_old + one_minus_beta1 * (g - m_old)
                v = v_old * beta2 + one_minus_beta2 * (g * g)
            else:
                m = g * one_minus_beta1
                v = (g * g) * one_minus_beta2
            tl.store(exp_avg_ptr + offs, m, mask=valid)
            tl.store(exp_avg_sq_ptr + offs, v, mask=valid)
            if USE_AMSGRAD:
                if HAS_STATE:
                    vmax_old = tl.load(max_exp_avg_sq_ptr + offs, mask=valid, other=0.0)
                    var = tl.maximum(v, vmax_old, propagate_nan=tl.PropagateNan.ALL)
                else:
                    var = v
                tl.store(max_exp_avg_sq_ptr + offs, var, mask=valid)
            else:
                var = v
            denom = tl.sqrt(var * inv_bc2) + eps
            delta = ((m * inv_bc1) / denom + weight_decay * master) * neg_lr
            bad = bad | (v != v) | (tl.abs(v) == float("inf"))
        else:
            if HAS_STATE:
                m_old = tl.load(exp_avg_ptr + offs, mask=valid, other=0.0)
                v_old = tl.load(exp_avg_sq_ptr + offs, mask=valid, other=0.0)
                bad = bad | (v_old != v_old) | (tl.abs(v_old) == float("inf"))
                m = m_old * beta1
                v = v_old * beta2
                tl.store(exp_avg_ptr + offs, m, mask=valid)
                tl.store(exp_avg_sq_ptr + offs, v, mask=valid)
                if USE_AMSGRAD:
                    vmax_old = tl.load(max_exp_avg_sq_ptr + offs, mask=valid, other=0.0)
                    var = tl.maximum(v, vmax_old, propagate_nan=tl.PropagateNan.ALL)
                    tl.store(max_exp_avg_sq_ptr + offs, var, mask=valid)
                else:
                    var = v
                denom = tl.sqrt(var * inv_bc2) + eps
                delta = ((m * inv_bc1) / denom + weight_decay * master) * neg_lr
            else:
                delta = master * (neg_lr * weight_decay)

        bad = bad | (delta != delta) | (tl.abs(delta) == float("inf"))
        bad_valid = tl.where(valid, bad, False)
        if tl.sum(bad_valid.to(tl.int32), 0) > 0:
            tl.store(invalid_ptr, 1)

        tl.store(delta_out_ptr + offs, delta, mask=valid)

        s64 = s.to(tl.float64)
        d64 = delta.to(tl.float64)
        dot_before = tl.where(valid, d64 * s64, 0.0)
        norm_s = tl.where(valid, s64 * s64, 0.0)

        w0_bf16 = (delta + master).to(tl.bfloat16)
        diff0 = w0_bf16.to(tl.float64) - w_bf16.to(tl.float64)
        term0 = tl.where(valid, diff0 * s64, 0.0)

        out_off = (start_block + block) * 4
        tl.store(partials_ptr + out_off, tl.sum(dot_before, 0))
        tl.store(partials_ptr + out_off + 1, tl.sum(norm_s, 0))
        tl.store(partials_ptr + out_off + 2, tl.sum(term0, 0))
        tl.store(partials_ptr + out_off + 3, tl.sum(tl.abs(term0), 0))

    @triton.jit
    def _fused_safe_adamw_commit_kernel(
        param_ptr, idx_ptr, delta_ptr, safety_ptr, master_ptr,
        changed_ptr, start_block, size, coeff,
        HAS_INDEX: tl.constexpr,
        HAS_COEFF: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        block = tl.program_id(0)
        offs = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        valid = offs < size
        if HAS_INDEX:
            p_offs = tl.load(idx_ptr + offs, mask=valid, other=0).to(tl.int64)
            w_old = tl.load(param_ptr + p_offs, mask=valid, other=0)
        else:
            w_old = tl.load(param_ptr + offs, mask=valid, other=0)
        delta = tl.load(delta_ptr + offs, mask=valid, other=0.0)
        master = tl.load(master_ptr + offs, mask=valid, other=0.0)
        if HAS_COEFF:
            direction = tl.load(safety_ptr + offs, mask=valid, other=0.0)
            master_new = (delta + direction * coeff) + master
        else:
            master_new = delta + master
        tl.store(master_ptr + offs, master_new, mask=valid)
        w_new = master_new.to(tl.bfloat16)
        if HAS_INDEX:
            tl.store(param_ptr + p_offs, w_new, mask=valid)
        else:
            tl.store(param_ptr + offs, w_new, mask=valid)
        changed = tl.where(valid, w_new != w_old, False)
        tl.store(changed_ptr + start_block + block, tl.sum(changed.to(tl.int64), 0))

    @triton.jit
    def _scatter_flat_kernel(dst_ptr, idx_ptr, val_ptr, size, BLOCK_SIZE: tl.constexpr):
        block = tl.program_id(0)
        offs = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        valid = offs < size
        dst_offs = tl.load(idx_ptr + offs, mask=valid, other=0).to(tl.int64)
        vals = tl.load(val_ptr + offs, mask=valid, other=0)
        tl.store(dst_ptr + dst_offs, vals, mask=valid)

    @triton.jit
    def _weight_var_mean_kernel(ptr, partials_ptr, start_block, size, BLOCK_SIZE: tl.constexpr):
        block = tl.program_id(0)
        offs = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        valid = offs < size
        n_b = tl.sum(valid.to(tl.int64), 0).to(tl.float64)
        x = tl.load(ptr + offs, mask=valid, other=0.0).to(tl.float64)
        mean_b = tl.sum(x, 0) / n_b
        diff = tl.where(valid, x - mean_b, 0.0)
        m2_b = tl.sum(diff * diff, 0)
        out_off = (start_block + block) * 3
        tl.store(partials_ptr + out_off, n_b)
        tl.store(partials_ptr + out_off + 1, mean_b)
        tl.store(partials_ptr + out_off + 2, m2_b)


def weight_stds_cuda(parameters):
    """Compute unbiased FP64 standard deviation for all contiguous CUDA parameters in 1 pass."""
    if not parameters:
        return {}
    by_device = {}
    for name, p in parameters.items():
        if not p.is_cuda or not p.is_contiguous() or not _cuda_triton_available(p.device):
            return None
        if p.numel() >= (1 << 31):
            return None
        by_device.setdefault(p.device, []).append((name, p))
    block_size = 2048
    result = {}
    for device, entries in by_device.items():
        blocks = [triton.cdiv(p.numel(), block_size) for _, p in entries]
        total_blocks = sum(blocks)
        partials = torch.empty((total_blocks, 3), dtype=torch.float64, device=device)
        offset = 0
        try:
            with torch.cuda.device(device):
                for (_, p), count in zip(entries, blocks):
                    _weight_var_mean_kernel[(count,)](
                        p.detach().view(-1), partials, offset, p.numel(), BLOCK_SIZE=block_size,
                    )
                    offset += count
        except (CalledProcessError, CompilationError, OSError):
            return None
        stds = []
        offset = 0
        for (_, p), count in zip(entries, blocks):
            chunk = partials[offset:offset + count]
            offset += count
            counts = chunk[:, 0]
            means = chunk[:, 1]
            m2s = chunk[:, 2]
            n_total = float(p.numel())
            mean = (counts * means).sum() / n_total
            total_m2 = (m2s + counts * (means - mean).square()).sum()
            stds.append((total_m2 / (n_total - 1.0)).sqrt())
        values = torch.stack(stds).tolist()
        for (name, _), val in zip(entries, values):
            result[name] = val
    return result


def scatter_flat_cuda(flat, indices, values):
    if not _cuda_triton_available(flat.device) or indices.numel() >= (1 << 31):
        return False
    size = indices.numel()
    if size == 0:
        return True
    block_size = 2048
    grid = (triton.cdiv(size, block_size),)
    try:
        with torch.cuda.device(flat.device):
            _scatter_flat_kernel[grid](flat, indices, values, size, BLOCK_SIZE=block_size)
        return True
    except (CalledProcessError, CompilationError, OSError):
        return False


def eval_chunk_multi_trial_cuda(weight, delta, center, direction, coeffs_gpu, partials_buf, padded_trials):
    """Evaluate padded_trials (1/4/8/16) rounded dot products for one contiguous GPU chunk in 1 Triton launch."""
    size = weight.numel()
    if size == 0 or not _cuda_triton_available(weight.device):
        return None
    if weight.dtype != torch.bfloat16 or not weight.is_contiguous() or not delta.is_contiguous():
        return None
    if not center.is_contiguous() or not direction.is_contiguous():
        return None
    block_size = 2048
    blocks = triton.cdiv(size, block_size)
    if partials_buf.shape[0] < blocks or partials_buf.shape[1] != padded_trials * 2:
        return None
    try:
        with torch.cuda.device(weight.device):
            _multi_trial_sep_dot_kernel[(blocks,)](
                weight, weight, delta, center, direction, coeffs_gpu, partials_buf,
                0, size, 1,
                HAS_INDEX=False, NUM_TRIALS=padded_trials, BLOCK_SIZE=block_size,
            )
        return partials_buf[:blocks].view(blocks, padded_trials, 2)[:, :, 0].sum(dim=0)
    except (CalledProcessError, CompilationError, OSError):
        return None


def _fp32_scalar(value):
    return struct.unpack("f", struct.pack("f", value))[0]


def _cuda_triton_available(device):
    return (
        triton is not None
        and torch.version.cuda is not None
        and device.type == "cuda"
        and torch.cuda.get_device_capability(device)[0] >= 8
    )


class RoundedDot:
    _block_size = 2048

    @classmethod
    def create(cls, candidates, directions, *, min_elements=1 << 16):
        if triton is None or torch.version.cuda is None or not candidates:
            return None
        first_ref = candidates[0].before if candidates[0].before is not None else candidates[0].parameter
        device = first_ref.device
        if not _cuda_triton_available(device):
            return None
        sizes = []
        for c, direction in zip(candidates, directions):
            has_before = c.before is not None
            ref = c.before if has_before else c.parameter.detach().view(-1)
            if ref.dtype != torch.bfloat16 or ref.device != device or not ref.is_contiguous():
                return None
            if not has_before:
                idx = c.indices
                if idx is not None and (idx.device != device or not idx.is_contiguous()
                                        or idx.dtype not in (torch.int32, torch.int64)):
                    return None
                size = ref.numel() if idx is None else idx.numel()
            else:
                size = ref.numel()
            center = c.center
            if center is not None and center is not ref:
                if center.device != device or center.dtype != torch.float32 or not center.is_contiguous():
                    return None
            for t in (c.delta, direction):
                if t.device != device or t.dtype != torch.float32 or not t.is_contiguous():
                    return None
            sizes.append(size)
        if not sizes or max(sizes) >= 1 << 31 or sum(sizes) < min_elements:
            return None
        return cls(candidates, directions, sizes, device)

    def __init__(self, candidates, directions, sizes, device):
        self.candidates = candidates
        self.directions = directions
        self.sizes = sizes
        self.device = device
        self.blocks = [triton.cdiv(size, self._block_size) for size in sizes]
        self.total_blocks = sum(self.blocks)
        self.total_size = sum(sizes)
        self.partials = torch.empty((self.total_blocks, 3), dtype=torch.float64, device=device)
        self._multi_partials = None
        self.roundoff = max(64, 4 * self.total_blocks) * torch.finfo(torch.float64).eps
        self.unavailable = False

    def evaluate(self, coefficient):
        if self.unavailable or not math.isfinite(coefficient) or abs(coefficient) > torch.finfo(torch.float32).max:
            return None
        results = self.evaluate_many([coefficient])
        return None if results is None else results[0]

    def evaluate_many_bounds(self, coefficients):
        """Evaluate multiple trial coefficients in a single HBM pass.

        Returns a list of (lower, upper, magnitude) FP64 tuples, or None on error.
        """
        if self.unavailable or not coefficients:
            return None
        fmax = torch.finfo(torch.float32).max
        if any(not math.isfinite(c) or abs(c) > fmax for c in coefficients):
            return None
        num_trials = len(coefficients)
        padded = 1 if num_trials == 1 else (4 if num_trials <= 4 else (8 if num_trials <= 8 else 16))
        if num_trials > 16:
            out = []
            for start in range(0, num_trials, 16):
                part = self.evaluate_many_bounds(coefficients[start:start + 16])
                if part is None:
                    return None
                out.extend(part)
            return out
        fp32_coeffs = [_fp32_scalar(c) for c in coefficients]
        if len(fp32_coeffs) < padded:
            fp32_coeffs.extend([fp32_coeffs[-1]] * (padded - len(fp32_coeffs)))
        coeffs_tensor = torch.tensor(fp32_coeffs, dtype=torch.float32, device=self.device)
        needed = self.total_blocks * padded * 3
        if self._multi_partials is None or self._multi_partials.numel() < needed:
            self._multi_partials = torch.empty(needed, dtype=torch.float64, device=self.device)
        partials = self._multi_partials[:needed]
        offset = 0
        try:
            with torch.cuda.device(self.device):
                for c, direction, size, count in zip(self.candidates, self.directions, self.sizes, self.blocks):
                    if count:
                        has_before = c.before is not None
                        param_ptr = c.before if has_before else c.parameter.detach().view(-1)
                        has_index = (not has_before) and (c.indices is not None)
                        idx_ptr = c.indices if has_index else param_ptr
                        center_is_param = (c.center is None) or (c.center is param_ptr)
                        master_ptr = param_ptr if center_is_param else c.center
                        _multi_trial_rounded_dot_kernel[(count,)](
                            param_ptr, idx_ptr, c.delta, master_ptr, direction,
                            coeffs_tensor, partials, offset, size,
                            HAS_INDEX=has_index,
                            CENTER_IS_PARAM=center_is_param,
                            NUM_TRIALS=padded,
                            BLOCK_SIZE=self._block_size,
                            enable_fp_fusion=False,
                        )
                    offset += count
        except (CalledProcessError, CompilationError, OSError):
            self.unavailable = True
            return None
        summed = partials.view(self.total_blocks, padded, 3).sum(dim=0)[:num_trials].tolist()
        return [tuple(row) for row in summed]

    def certify_bound(self, lower, upper, magnitude):
        if not all(map(math.isfinite, (lower, upper, magnitude))):
            return None
        if not magnitude:
            return 0.0
        margin = self.roundoff * magnitude
        if lower > margin:
            return lower
        if upper < -margin:
            return upper
        return None

    def evaluate_many(self, coefficients):
        bounds = self.evaluate_many_bounds(coefficients)
        if bounds is None:
            return None
        return [self.certify_bound(lo, hi, mg) for lo, hi, mg in bounds]

    def evaluate_many_sep(self, coefficients, *, stride=1):
        """Fast single-path (separate mul+add matching commit_fused_cuda) with optional striding."""
        if self.unavailable or not coefficients:
            return None
        fmax = torch.finfo(torch.float32).max
        if any(not math.isfinite(c) or abs(c) > fmax for c in coefficients):
            return None
        num_trials = len(coefficients)
        if num_trials > 8:
            out = []
            for start in range(0, num_trials, 8):
                part = self.evaluate_many_sep(coefficients[start:start + 8], stride=stride)
                if part is None:
                    return None
                out.extend(part)
            return out
        padded = 1 if num_trials == 1 else (4 if num_trials <= 4 else 8)
        fp32_coeffs = [_fp32_scalar(c) for c in coefficients]
        if len(fp32_coeffs) < padded:
            fp32_coeffs.extend([fp32_coeffs[-1]] * (padded - len(fp32_coeffs)))
        coeffs_tensor = torch.tensor(fp32_coeffs, dtype=torch.float32, device=self.device)
        eff_blocks = [triton.cdiv((size + stride - 1) // stride, self._block_size) for size in self.sizes]
        total_blocks = sum(eff_blocks)
        if total_blocks == 0:
            return [(0.0, 0.0)] * num_trials
        needed = total_blocks * padded * 2
        if self._multi_partials is None or self._multi_partials.numel() < needed:
            self._multi_partials = torch.empty(needed, dtype=torch.float64, device=self.device)
        partials = self._multi_partials[:needed]
        offset = 0
        try:
            with torch.cuda.device(self.device):
                for c, direction, size, count in zip(self.candidates, self.directions, self.sizes, eff_blocks):
                    if count:
                        has_before = c.before is not None
                        param_ptr = c.before if has_before else c.parameter.detach().view(-1)
                        has_index = (not has_before) and (c.indices is not None)
                        idx_ptr = c.indices if has_index else param_ptr
                        _multi_trial_sep_dot_kernel[(count,)](
                            param_ptr, idx_ptr, c.delta, c.center, direction,
                            coeffs_tensor, partials, offset, size, stride,
                            HAS_INDEX=has_index,
                            NUM_TRIALS=padded,
                            BLOCK_SIZE=self._block_size,
                            enable_fp_fusion=False,
                        )
                    offset += count
        except (CalledProcessError, CompilationError, OSError):
            self.unavailable = True
            return None
        summed = partials.view(total_blocks, padded, 2).sum(dim=0)[:num_trials].tolist()
        return [tuple(row) for row in summed]

    def certify_sep(self, dot_val, magnitude):
        if not math.isfinite(dot_val) or not math.isfinite(magnitude):
            return None
        if not magnitude:
            return 0.0
        margin = self.roundoff * magnitude
        if dot_val > margin:
            return dot_val
        if dot_val < -margin:
            return dot_val
        return None


def stage_fused_cuda(candidates_spec, device):
    """Run fused AdamW stage + dot_before + norm_s + dot_after(0) in one HBM pass per tensor.

    candidates_spec: list of dicts with keys:
      param, indices, grad, delta_out, safety, master, exp_avg, exp_avg_sq, max_exp_avg_sq,
      has_grad, has_state, init_master, amsgrad, beta1, beta2, inv_bc1, inv_bc2, eps, wd, neg_lr, size
    Returns (invalid_flag, dot_before, norm_s, dot0_val, dot0_mag, total_blocks) or None if compilation fails.
    """
    block_size = 2048
    blocks = [triton.cdiv(spec["size"], block_size) for spec in candidates_spec]
    total_blocks = sum(blocks)
    if total_blocks == 0:
        return False, 0.0, 0.0, 0.0, 0.0, 0
    partials = torch.empty((total_blocks, 4), dtype=torch.float64, device=device)
    invalid = torch.zeros(1, dtype=torch.int32, device=device)
    offset = 0
    try:
        with torch.cuda.device(device):
            for spec, count in zip(candidates_spec, blocks):
                if not count:
                    continue
                param_flat = spec["param"].detach().view(-1)
                idx = spec["indices"]
                has_index = idx is not None
                idx_ptr = idx if has_index else param_flat
                grad_ptr = spec["grad"] if spec["has_grad"] else spec["delta_out"]
                exp_avg_ptr = spec["exp_avg"] if spec["exp_avg"] is not None else spec["delta_out"]
                exp_avg_sq_ptr = spec["exp_avg_sq"] if spec["exp_avg_sq"] is not None else spec["delta_out"]
                max_ptr = spec["max_exp_avg_sq"] if spec["max_exp_avg_sq"] is not None else exp_avg_sq_ptr
                _fused_safe_adamw_stage_kernel[(count,)](
                    param_flat, idx_ptr, grad_ptr, spec["delta_out"], spec["safety"],
                    spec["master"], exp_avg_ptr, exp_avg_sq_ptr, max_ptr,
                    partials, invalid, offset, spec["size"],
                    spec["beta1"], spec["beta2"], 1.0 - spec["beta1"], 1.0 - spec["beta2"],
                    spec["inv_bc1"], spec["inv_bc2"], spec["eps"], spec["wd"], spec["neg_lr"],
                    HAS_INDEX=has_index,
                    HAS_GRAD=spec["has_grad"],
                    HAS_STATE=spec["has_state"],
                    INIT_MASTER=spec["init_master"],
                    USE_AMSGRAD=spec["amsgrad"],
                    BLOCK_SIZE=block_size,
                    enable_fp_fusion=False,
                )
                offset += count
    except (CalledProcessError, CompilationError, OSError):
        return None
    sums = partials.sum(dim=0)
    vals = sums.tolist()
    bad = bool(invalid.item())
    return bad, vals[0], vals[1], vals[2], vals[3], total_blocks


def commit_fused_cuda(candidates, directions, coefficient, device):
    """Update master_weight in-place, scatter BF16 into parameters, and count changed coords."""
    block_size = 2048
    sizes = [c.delta.numel() for c in candidates]
    blocks = [triton.cdiv(size, block_size) for size in sizes]
    total_blocks = sum(blocks)
    if total_blocks == 0:
        return 0
    changed_partials = torch.empty(total_blocks, dtype=torch.int64, device=device)
    has_coeff = coefficient != 0.0
    coeff_f32 = _fp32_scalar(coefficient) if has_coeff else 0.0
    offset = 0
    try:
        with torch.cuda.device(device):
            for c, direction, size, count in zip(candidates, directions, sizes, blocks):
                if not count:
                    continue
                param_flat = c.parameter.detach().view(-1)
                has_index = c.indices is not None
                idx_ptr = c.indices if has_index else param_flat
                _fused_safe_adamw_commit_kernel[(count,)](
                    param_flat, idx_ptr, c.delta, direction, c.center,
                    changed_partials, offset, size, coeff_f32,
                    HAS_INDEX=has_index,
                    HAS_COEFF=has_coeff,
                    BLOCK_SIZE=block_size,
                    enable_fp_fusion=False,
                )
                offset += count
    except (CalledProcessError, CompilationError, OSError):
        return None
    return int(changed_partials.sum().item())
