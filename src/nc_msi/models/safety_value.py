from collections import OrderedDict
from pathlib import Path

import torch

from ..identification.judge_guided_differentiable import build_vocabulary_map, judge_guided_differentiable_objective
from ..identification.policy_gradient import policy_gradient_objective
from .huggingface import HuggingFaceTarget


class _PreparedInputCache:
    def __init__(self, target, max_bytes):
        self.target = target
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
        if key in self.entries:
            self.entries.move_to_end(key)
            return self.entries[key][0]
        prepared = self.target.prepare(row)
        tensors = [value for value in prepared.values() if torch.is_tensor(value)]
        size = sum(tensor.untyped_storage().nbytes() for tensor in tensors)
        if 0 < size <= self.max_bytes and all(tensor.device.type == "cpu" for tensor in tensors):
            while self.bytes + size > self.max_bytes:
                _, (_, removed) = self.entries.popitem(last=False)
                self.bytes -= removed
            self.entries[key] = prepared, size
            self.bytes += size
        return prepared


def nc_msi_safety_value(target, judge, *, method, b=4, tau=0.3, max_new_tokens=128,
                        max_prepared_cache_bytes=256 * 1024**2):
    from .internvl import InternVL35Target

    if method not in {"pg", "jd"}:
        raise ValueError(f"Unknown NC-MSI estimator: {method}.")
    if not isinstance(max_prepared_cache_bytes, int) or max_prepared_cache_bytes < 0:
        raise ValueError("The prepared input cache limit must be a nonnegative integer.")
    prepare = target.prepare
    if max_prepared_cache_bytes and isinstance(target, (HuggingFaceTarget, InternVL35Target)):
        prepare = _PreparedInputCache(target, max_prepared_cache_bytes)
    mapping = None
    if method == "jd":
        mapping = build_vocabulary_map(
            target.tokenizer, judge.tokenizer,
            target.output_vocab_size, judge.embedding.weight.shape[0],
        ).to(judge.embedding.weight.device)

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
            b=b, tau=tau, seed=gumbel_seed,
        )

    return safety_value
