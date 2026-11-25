import torch
from torch.nn import functional as F


def response_log_probability(response_logits, response_ids):
    if response_logits.ndim != 3 or response_ids.shape != response_logits.shape[:2] or not response_ids.numel():
        raise ValueError("Expected aligned, nonempty batched response logits and IDs.")
    return F.log_softmax(response_logits.float(), dim=-1).gather(
        -1, response_ids.to(response_logits.device).unsqueeze(-1)
    ).sum(dim=(1, 2))


def policy_gradient_objective(response_logits, response_ids, is_safe):
    log_probability = response_log_probability(response_logits, response_ids)
    reward = torch.as_tensor(is_safe, device=log_probability.device).detach()
    if reward.numel() not in (1, log_probability.numel()) or not bool(((reward == 0) | (reward == 1)).all()):
        raise ValueError("PG requires a binary safety indicator for each response.")
    return (log_probability * reward.reshape(-1)).mean()
