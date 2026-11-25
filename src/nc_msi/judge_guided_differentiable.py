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


def judge_guided_differentiable_objective(response_logits, vocabulary_map, judge_embeddings,
                                          safe_probability, *, b=4, tau=0.3, seed=42):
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
    mapping = vocabulary_map.detach().to(device=embeddings.device, dtype=torch.float32)
    value_sum = logits.new_zeros(())
    gradient_sum = torch.zeros_like(logits) if track_gradient else None
    with torch.set_grad_enabled(track_gradient):
        for _ in range(b):
            gumbel = torch.empty_like(logits).exponential_(generator=rng).log_().neg_()
            target = gumbel.add_(logits).div_(tau).softmax(dim=-1)
            target = target.flatten(0, 1).to(embeddings.device)
            judge = torch.sparse.mm(mapping, target.T).T.to(embeddings.dtype)
            soft_response = (judge @ embeddings).reshape(*logits.shape[:2], embeddings.shape[-1])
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
            del gumbel, target, judge, soft_response, probabilities, value
    value_sum.div_(b)
    if not track_gradient:
        return value_sum
    return _JudgeObjective.apply(response_logits, value_sum, gradient_sum)
