from collections import OrderedDict
from pathlib import Path

import torch

from ..identification.judge_guided_differentiable import (
    build_vocabulary_map,
    judge_guided_differentiable_batch_sum,
    judge_guided_differentiable_objective,
    precompute_mapped_embeddings,
)
from ..identification.policy_gradient import policy_gradient_objective
from .huggingface import HuggingFaceTarget


class _PreparedInputCache:
    def __init__(self, target, max_bytes, *, supervised=False):
        self.target = target
        self.supervised = supervised
        self.max_bytes = max_bytes
        self.bytes = 0
        self.entries = OrderedDict()

    def __call__(self, row):
        source = None if self.target.modality == "text" else row[self.target.modality]
        file_version = None
        if source is not None:
            stat = Path(source).stat()
            file_version = stat.st_ino, stat.st_size, stat.st_mtime_ns
        key = row["prompt"], source, file_version
        if self.supervised:
            key += (row["response"],)
        if key in self.entries:
            self.entries.move_to_end(key)
            return self.entries[key][0]
        if self.supervised:
            prepared = self.target.prepare_supervision(row)
            values = (*prepared.inputs.values(), prepared.response_ids)
        else:
            prepared = self.target.prepare(row)
            values = prepared.values()
        tensors = [value for value in values if torch.is_tensor(value)]
        storages = {}
        for tensor in tensors:
            if tensor.device.type == "cpu":
                storage = tensor.untyped_storage()
                storages[storage.data_ptr()] = storage.nbytes()
        size = sum(storages.values())
        if 0 < size <= self.max_bytes and all(tensor.device.type == "cpu" for tensor in tensors):
            while self.bytes + size > self.max_bytes:
                _, (_, removed) = self.entries.popitem(last=False)
                self.bytes -= removed
            self.entries[key] = prepared, size
            self.bytes += size
        return prepared


def _swap_module_to_cpu_pinned(model, pinned_buffers, *, copy=True):
    """Move all model parameters off GPU into preallocated pinned CPU buffers.

    Set copy=False for frozen modules whose pinned CPU snapshot is already up to date.
    """
    for name, param in model.named_parameters():
        buf = pinned_buffers.get(name)
        if buf is None or buf.shape != param.shape or buf.dtype != param.dtype:
            buf = torch.empty(param.shape, dtype=param.dtype, device="cpu", pin_memory=True)
            pinned_buffers[name] = buf
            copy_this = True
        else:
            copy_this = copy
        if copy_this:
            if param.data.is_cuda:
                buf.copy_(param.data, non_blocking=True)
            else:
                buf.copy_(param.data)
        param.data = buf


def _swap_module_to_device(model, pinned_buffers, device):
    """Restore model parameters from pinned CPU buffers back to CUDA."""
    for name, param in model.named_parameters():
        buf = pinned_buffers[name]
        param.data = buf.to(device, non_blocking=True)


def nc_msi_safety_value(target, judge, *, method, b=4, tau=0.3, max_new_tokens=128,
                        max_prepared_cache_bytes=256 * 1024**2, offload_judge=False):
    from .internvl import InternVL35Target

    if method not in {"pg", "jd"}:
        raise ValueError(f"Unknown NC-MSI estimator: {method}.")
    if not isinstance(max_prepared_cache_bytes, int) or max_prepared_cache_bytes < 0:
        raise ValueError("The prepared input cache limit must be a nonnegative integer.")
    prepare = target.prepare
    if max_prepared_cache_bytes and isinstance(target, (HuggingFaceTarget, InternVL35Target)):
        prepare = _PreparedInputCache(target, max_prepared_cache_bytes)
    mapping = None
    mapped_embeddings = None
    judge_pinned = {}
    target_pinned = {}
    target_device = target.model.get_input_embeddings().weight.device
    if method == "jd":
        mapping = build_vocabulary_map(
            target.tokenizer, judge.tokenizer,
            target.output_vocab_size, judge.embedding.weight.shape[0],
        ).to(judge.embedding.weight.device)
        mapped_embeddings = precompute_mapped_embeddings(mapping, judge.embedding.weight)
        if offload_judge and target_device.type == "cuda":
            mapped_embeddings = mapped_embeddings.to("cpu", non_blocking=False).pin_memory()
            judge.response_only_span = None
            _swap_module_to_cpu_pinned(judge.model, judge_pinned)
            for buf_name, buf in judge.model.named_buffers():
                if buf.is_cuda:
                    buf.data = buf.data.to("cpu")
            torch.cuda.synchronize(target_device)
            torch.cuda.empty_cache()

    def safety_value(row, *, seed):
        prepared = prepare(row)
        ids = target.generate(prepared, sample=True, seed=seed, max_new_tokens=max_new_tokens)
        judge_prompt = row.get("judge_prompt", "")
        if method == "pg":
            reward = judge.is_safe(judge_prompt, target.decode(ids))
            if not bool(reward):
                return ids.new_zeros((), dtype=torch.float32)
            return policy_gradient_objective(target.response_logits(prepared, ids), ids, reward)
        gumbel_seed = (seed ^ 0x9E3779B97F4A7C15) % 2**64
        return judge_guided_differentiable_objective(
            target.response_logits(prepared, ids), mapping,
            judge.embedding.weight, judge.safe_probability(judge_prompt),
            b=b, tau=tau, seed=gumbel_seed, mapped_embeddings=mapped_embeddings,
            batch_b=(b > 1 and mapped_embeddings is not None),
        )

    if (method == "jd" and isinstance(target, HuggingFaceTarget) and target.modality == "text"
            and hasattr(judge, "safe_probabilities_batch")):
        from ..identification.judge_guided_differentiable import _JudgeObjective

        def batch_evaluate(rows, *, seeds):
            prepared_list = [prepare(row) for row in rows]
            ids_list = target.generate_batch(
                prepared_list, sample=True, seeds=seeds, max_new_tokens=max_new_tokens,
            )
            judge_prompts = [row.get("judge_prompt", "") for row in rows]
            gumbel_seeds = [(seed ^ 0x9E3779B97F4A7C15) % 2**64 for seed in seeds]
            if not offload_judge or target_device.type != "cuda":
                flat_logits, resp_lens = target.response_logits_batch_flat(prepared_list, ids_list)
                return judge_guided_differentiable_batch_sum(
                    flat_logits, resp_lens, mapped_embeddings,
                    judge.safe_probabilities_batch, judge_prompts,
                    b=b, tau=tau, seeds=gumbel_seeds,
                )
            with torch.no_grad():
                flat_logits_ng, resp_lens = target.response_logits_batch_flat(prepared_list, ids_list)
            _swap_module_to_cpu_pinned(target.model, target_pinned)
            torch.cuda.synchronize(target_device)
            torch.cuda.empty_cache()
            _swap_module_to_device(judge.model, judge_pinned, target_device)
            for buf_name, buf in judge.model.named_buffers():
                if not buf.is_cuda:
                    buf.data = buf.data.to(target_device, non_blocking=True)
            judge.response_only_span = None
            mapped_gpu = mapped_embeddings.to(target_device, non_blocking=True)
            logits_leaf = flat_logits_ng.detach().requires_grad_(True)
            with torch.enable_grad():
                val_obj = judge_guided_differentiable_batch_sum(
                    logits_leaf, resp_lens, mapped_gpu,
                    judge.safe_probabilities_batch, judge_prompts,
                    b=b, tau=tau, seeds=gumbel_seeds,
                )
                grad_logits, = torch.autograd.grad(val_obj, logits_leaf)
            val_scalar = val_obj.detach()
            grad_logits = grad_logits.detach()
            del val_obj, logits_leaf, flat_logits_ng, mapped_gpu
            judge.response_only_span = None
            _swap_module_to_cpu_pinned(judge.model, judge_pinned, copy=False)
            for buf_name, buf in judge.model.named_buffers():
                if buf.is_cuda:
                    buf.data = buf.data.to("cpu")
            torch.cuda.synchronize(target_device)
            torch.cuda.empty_cache()
            _swap_module_to_device(target.model, target_pinned, target_device)
            flat_logits, _ = target.response_logits_batch_flat(prepared_list, ids_list)
            return _JudgeObjective.apply(flat_logits, val_scalar, grad_logits.float())

        safety_value.batch_evaluate = batch_evaluate

    return safety_value
