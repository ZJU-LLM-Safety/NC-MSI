import math

import torch


_CHUNK_SIZE = 1_048_576
_RADIX = 1 << 16


def _score_chunks(tensor, scale):
    tensor = tensor.detach()
    flat = tensor.view(-1) if tensor.is_contiguous() else None
    for start in range(0, tensor.numel(), _CHUNK_SIZE):
        end = min(start + _CHUNK_SIZE, tensor.numel())
        if flat is None:
            chunk = tensor.take(torch.arange(start, end, device=tensor.device))
        else:
            chunk = flat[start:end]
        chunk = chunk.to(device="cpu", dtype=torch.float32)
        yield start, chunk if scale is None else chunk.mul(scale).abs_()


def _rank_bucket(histogram, rank):
    cumulative = histogram.cumsum(0)
    bucket = int(torch.searchsorted(cumulative, rank + 1))
    if bucket:
        rank -= int(cumulative[bucket - 1])
    return bucket, rank


def _thresholds(tensors, ranks):
    high_histogram = torch.zeros(_RADIX // 2, dtype=torch.int64, device="cpu")
    for _, tensor, scale in tensors:
        for _, chunk in _score_chunks(tensor, scale):
            minimum, maximum = torch.aminmax(chunk)
            if float(minimum) < 0 or not math.isfinite(float(maximum)):
                raise ValueError("NC-MSI scores must be finite and nonnegative.")
            high = (chunk.view(torch.int32) >> 16) & (_RADIX // 2 - 1)
            high_histogram += torch.bincount(high.long(), minlength=high_histogram.numel())

    high_ranks = {tail: _rank_bucket(high_histogram, rank) for tail, rank in ranks.items()}
    low_histograms = {
        high: torch.zeros(_RADIX, dtype=torch.int64, device="cpu")
        for high in {high for high, _ in high_ranks.values()}
    }
    for _, tensor, scale in tensors:
        for _, chunk in _score_chunks(tensor, scale):
            bits = chunk.view(torch.int32)
            high_bits = (bits >> 16) & (_RADIX // 2 - 1)
            low_bits = bits & (_RADIX - 1)
            for high, histogram in low_histograms.items():
                matching = low_bits[high_bits == high]
                histogram += torch.bincount(matching.long(), minlength=_RADIX)

    thresholds = {}
    for tail, (high, rank) in high_ranks.items():
        histogram = low_histograms[high]
        low, ties_below = _rank_bucket(histogram, rank)
        threshold_bits = (high << 16) | low
        score = torch.tensor(threshold_bits, dtype=torch.int32, device="cpu").view(torch.float32).item()
        thresholds[tail] = score, ties_below, int(histogram[low])
    return thresholds


def _collect_indices(tensors, thresholds):
    ties_to_skip, ties_to_take, selections = {}, {}, {}
    for largest, (_, ties_below, tie_count) in thresholds.items():
        ties_to_skip[largest] = 0 if largest else tie_count - ties_below - 1
        ties_to_take[largest] = tie_count - ties_below if largest else ties_below + 1
        selections[largest] = {}

    for name, tensor, scale in tensors:
        parts = {largest: [] for largest in thresholds}
        for start, chunk in _score_chunks(tensor, scale):
            for largest, (threshold, _, _) in thresholds.items():
                selected = chunk > threshold if largest else chunk < threshold
                if ties_to_take[largest]:
                    equal = torch.nonzero(chunk == threshold, as_tuple=True)[0]
                    skipped = min(ties_to_skip[largest], equal.numel())
                    ties_to_skip[largest] -= skipped
                    taken = equal[skipped:skipped + ties_to_take[largest]]
                    selected[taken] = True
                    ties_to_take[largest] -= taken.numel()
                indices = torch.nonzero(selected, as_tuple=True)[0]
                if indices.numel():
                    parts[largest].append(indices.add_(start))
        for largest, local_indices in parts.items():
            if local_indices:
                selections[largest][name] = (
                    local_indices[0] if len(local_indices) == 1 else torch.cat(local_indices)
                )
    return selections.get(True, {}), dict(reversed(list(selections.get(False, {}).items())))


def select_nc_msi_tails(values, *, top_ratio=None, bottom_ratio=None, score_scales=None):
    total = sum(tensor.numel() for tensor in values.values())
    ratios = {largest: ratio for largest, ratio in ((True, top_ratio), (False, bottom_ratio))
              if ratio is not None}
    if not total or not ratios or any(not math.isfinite(ratio) or not 0 < ratio <= 1 for ratio in ratios.values()):
        raise ValueError("Use a nonempty score pool and at least one ratio in (0, 1].")
    if any(tensor.dtype not in (torch.float16, torch.bfloat16, torch.float32) for tensor in values.values()):
        raise ValueError("Score tensors must use FP16, BF16, or FP32.")
    if score_scales is not None and (score_scales.keys() != values.keys() or any(
        not math.isfinite(scale) or scale < 0 for scale in score_scales.values()
    )):
        raise ValueError("Supply one finite, nonnegative scale per score tensor.")

    counts = {tail: max(1, math.floor(total * ratio)) for tail, ratio in ratios.items()}
    if sum(counts.values()) > total:
        raise ValueError("The SET and SPA selections overlap. Reduce the selection ratios.")
    ranks = {tail: total - count if tail else count - 1 for tail, count in counts.items()}
    tensors = [(name, tensor, None if score_scales is None else score_scales[name])
               for name, tensor in sorted(values.items())]
    return _collect_indices(tensors, _thresholds(tensors, ranks))


def select_nc_msi_coordinates(scores, ratio, *, largest):
    if largest:
        return select_nc_msi_tails(scores, top_ratio=ratio)[0]
    return select_nc_msi_tails(scores, bottom_ratio=ratio)[1]
