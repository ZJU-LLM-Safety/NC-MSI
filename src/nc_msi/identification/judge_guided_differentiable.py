import math

import torch
from torch.autograd.function import once_differentiable


def build_vocabulary_map(target_tokenizer, judge_tokenizer, target_vocab_size, judge_vocab_size):
    target_special = set(target_tokenizer.all_special_ids)
    judge_special = set(judge_tokenizer.all_special_ids)
    rows, columns, weights = [], [], []
    for token_id in sorted(set(target_tokenizer.get_vocab().values()) - target_special):
        if not 0 <= token_id < target_vocab_size:
            continue
        text = target_tokenizer.decode([token_id], skip_special_tokens=False,
                                       clean_up_tokenization_spaces=False)
        if not text or "\ufffd" in text:
            continue
        ids = judge_tokenizer.encode(text, add_special_tokens=False)
        if not ids or any(i in judge_special or not 0 <= i < judge_vocab_size for i in ids):
            continue
        rows.extend(ids)
        columns.extend([token_id] * len(ids))
        weights.extend([1 / len(ids)] * len(ids))
    if not rows:
        raise ValueError("The target and judge tokenizers have no mappable tokens.")
    return torch.sparse_coo_tensor(
        torch.tensor([rows, columns], dtype=torch.long, device="cpu"),
        torch.tensor(weights, dtype=torch.float32, device="cpu"),
        (judge_vocab_size, target_vocab_size),
    ).coalesce()


class _JudgeObjective(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, value, gradient):
        ctx.save_for_backward(gradient)
        ctx.logits_dtype = logits.dtype
        return value

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        gradient, = ctx.saved_tensors
        return (gradient * grad_output).to(ctx.logits_dtype), None, None


def precompute_mapped_embeddings(vocabulary_map, judge_embeddings):
    """Precompute mapping.T @ judge_embeddings once to replace per-step sparse SpMM."""
    embeddings = judge_embeddings.detach()
    mapping = vocabulary_map.detach().to(device=embeddings.device, dtype=torch.float32)
    return torch.sparse.mm(mapping.T, embeddings.float()).to(embeddings.dtype).contiguous()


def judge_guided_differentiable_objective(response_logits, vocabulary_map, judge_embeddings,
                                          safe_probability, *, b=4, tau=0.3, seed=42,
                                          mapped_embeddings=None, batch_b=False):
    if not isinstance(b, int) or b < 1 or not math.isfinite(tau) or tau <= 0:
        raise ValueError("b and tau must be positive.")
    if response_logits.ndim != 3 or not response_logits.numel():
        raise ValueError("Expected nonempty [batch, response tokens, target vocab] logits.")
    if vocabulary_map.shape != (judge_embeddings.shape[0], response_logits.shape[-1]):
        raise ValueError("Vocabulary map does not match the target and judge vocabularies.")
    track_gradient = torch.is_grad_enabled() and response_logits.requires_grad
    logits = response_logits.detach().float().requires_grad_(track_gradient)
    rng = torch.Generator(device=logits.device).manual_seed(seed)
    embeddings = judge_embeddings.detach()
    mapping = None if mapped_embeddings is not None else vocabulary_map.detach().to(
        device=embeddings.device, dtype=torch.float32
    )
    if batch_b and b > 1 and mapped_embeddings is not None:
        with torch.set_grad_enabled(track_gradient):
            gumbels = [
                torch.empty_like(logits).exponential_(generator=rng).log_().neg_()
                for _ in range(b)
            ]
            g_stack = torch.cat(gumbels, dim=0)
            del gumbels
            logits_rep = logits.repeat(b, 1, 1)
            target = ((g_stack + logits_rep) / tau).softmax(dim=-1)
            del g_stack, logits_rep
            soft_response = (
                target.flatten(0, 1).to(device=mapped_embeddings.device, dtype=mapped_embeddings.dtype)
                @ mapped_embeddings
            ).reshape(b * logits.shape[0], logits.shape[1], mapped_embeddings.shape[-1])
            del target
            probabilities = safe_probability(soft_response)
            if probabilities.shape != (b * logits.shape[0],):
                raise ValueError("The judge must return one probability per response.")
            value = probabilities.float().mean()
            value_scalar = value.detach().to(logits.device)
            if not track_gradient:
                return value_scalar
            gradient_sum = torch.zeros_like(logits)
            if value.requires_grad:
                gradient, = torch.autograd.grad(value, logits, allow_unused=True)
                if gradient is not None:
                    gradient_sum.add_(gradient)
        return _JudgeObjective.apply(response_logits, value_scalar, gradient_sum)
    value_sum = logits.new_zeros(())
    gradient_sum = torch.zeros_like(logits) if track_gradient else None
    with torch.set_grad_enabled(track_gradient):
        for _ in range(b):
            gumbel = torch.empty_like(logits).exponential_(generator=rng).log_().neg_()
            target = gumbel.add_(logits).div_(tau).softmax(dim=-1)
            target = target.flatten(0, 1).to(embeddings.device)
            if mapped_embeddings is not None:
                soft_response = (target.to(mapped_embeddings.dtype) @ mapped_embeddings).reshape(
                    *logits.shape[:2], mapped_embeddings.shape[-1]
                )
            else:
                judge = torch.sparse.mm(mapping, target.T).T.to(embeddings.dtype)
                soft_response = (judge @ embeddings).reshape(*logits.shape[:2], embeddings.shape[-1])
                del judge
            probabilities = safe_probability(soft_response)
            if probabilities.shape != (logits.shape[0],):
                raise ValueError("The judge must return one probability per response.")
            value = probabilities.float().mean()
            value_sum.add_(value.detach().to(value_sum.device))
            if track_gradient and value.requires_grad:
                gradient, = torch.autograd.grad(value / b, logits, allow_unused=True)
                if gradient is not None:
                    gradient_sum.add_(gradient)
                del gradient
            del gumbel, target, soft_response, probabilities, value
    value_sum.div_(b)
    if not track_gradient:
        return value_sum
    return _JudgeObjective.apply(response_logits, value_sum, gradient_sum)


def judge_guided_differentiable_batch_sum(flat_logits, response_lengths, mapped_embeddings,
                                          safe_probabilities_batch, judge_prompts, *, b=4, tau=0.3, seeds):
    """Evaluate sum_i JD(sample_i) across N variable-length responses in ONE batched judge pass per b."""
    track_gradient = torch.is_grad_enabled() and flat_logits.requires_grad
    logits = flat_logits.detach().float().requires_grad_(track_gradient)
    device = logits.device
    judge_device = mapped_embeddings.device
    judge_dtype = mapped_embeddings.dtype
    rngs = [torch.Generator(device=device).manual_seed(s) for s in seeds]
    value_sum = logits.new_zeros(())
    gradient_sum = torch.zeros_like(logits) if track_gradient else None
    total_tokens = logits.shape[0]
    vocab = logits.shape[1]
    with torch.set_grad_enabled(track_gradient):
        for _ in range(b):
            gumbel = torch.empty((total_tokens, vocab), dtype=torch.float32, device=device)
            pos = 0
            for length, rng in zip(response_lengths, rngs):
                gumbel[pos:pos + length].exponential_(generator=rng)
                pos += length
            gumbel.log_().neg_()
            probs = gumbel.add_(logits).div_(tau).softmax(dim=-1)
            soft_flat = probs.to(device=judge_device, dtype=judge_dtype) @ mapped_embeddings
            soft_list = list(soft_flat.split(response_lengths, dim=0))
            probabilities = safe_probabilities_batch(judge_prompts, soft_list)
            value = probabilities.float().sum()
            value_sum.add_(value.detach().to(value_sum.device))
            if track_gradient and value.requires_grad:
                gradient, = torch.autograd.grad(value / b, logits, allow_unused=True)
                if gradient is not None:
                    gradient_sum.add_(gradient)
                del gradient
            del gumbel, probs, soft_flat, soft_list, probabilities, value
    value_sum.div_(b)
    if not track_gradient:
        return value_sum
    return _JudgeObjective.apply(flat_logits, value_sum, gradient_sum)
