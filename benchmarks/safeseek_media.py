"""Use native image and audio inputs with the released SafeSeek alignment trainer."""

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from transformers.modeling_outputs import CausalLMOutput

from nc_msi.models import HuggingFaceTarget
from safeseek_weight_masks import WeightMaskedLinear, checkpoint_circuit_layer


def validate_pairs(rows, modality):
    media = set()
    for row in rows:
        if any(not isinstance(row.get(key), str) or not row[key].strip()
               for key in (modality, "prompt", "accept", "refuse")):
            raise ValueError("Expected native media, a prompt, and two nonempty completions.")
        path = Path(row[modality])
        hash_field = f"{modality}_sha256"
        media_id = row.get("provenance", {}).get(hash_field) or row.get(hash_field) or str(path.resolve())
        if media_id in media or row["accept"].split() == row["refuse"].split():
            raise ValueError("SafeSeek pairs require distinct media and distinct branch answers.")
        if not path.is_file():
            raise FileNotFoundError(path)
        media.add(media_id)


def pair_collator(rows):
    indices = torch.tensor(rows, dtype=torch.long)
    return {branch: {"row_ids": indices} for branch in ("accept", "refuse")}


class MediaPairModel(nn.Module):
    """Return the response-token mean for one branch of a paired batch."""

    main_input_name = "row_ids"

    def __init__(self, target, decoder, pairs, microbatch_tokens):
        super().__init__()
        self.language_model = decoder
        self.config = target.model.config
        self.pad_token_id = target.tokenizer.pad_token_id or target.tokenizer.eos_token_id
        self.microbatch_tokens = microbatch_tokens
        self.pairs = pairs

    def _microbatches(self, indices, branch):
        indices.sort(key=lambda index: self.pairs[index][3][branch].numel())
        groups = []
        for index in indices:
            size = self.pairs[index][3][branch].numel()
            if not groups or size * (len(groups[-1]) + 1) > self.microbatch_tokens:
                groups.append([])
            groups[-1].append(index)
        return groups

    def _group_loss(self, indices, branch):
        decoder = self.language_model
        embedding = decoder.get_input_embeddings()
        device = embedding.weight.device
        lengths = [self.pairs[index][3][branch].numel() for index in indices]
        ids = torch.full((len(indices), max(lengths)), self.pad_token_id, dtype=torch.long)
        attention = torch.zeros_like(ids)
        for slot, (index, length) in enumerate(zip(indices, lengths)):
            ids[slot, :length] = self.pairs[index][3][branch]
            attention[slot, :length] = 1
        ids, attention = ids.to(device), attention.to(device)
        inputs = embedding(ids)
        for slot, index in enumerate(indices):
            _, positions, features, _ = self.pairs[index]
            inputs[slot].index_copy_(0, positions.to(device), features.to(device, dtype=inputs.dtype))
        hidden = decoder.model(inputs_embeds=inputs, attention_mask=attention, use_cache=False).last_hidden_state
        states, labels = [], []
        for slot, (index, length) in enumerate(zip(indices, lengths)):
            start = self.pairs[index][0]
            states.append(hidden[slot, start - 1:length - 1])
            labels.append(ids[slot, start:length])
        logits = decoder.get_output_embeddings()(torch.cat(states))
        return F.cross_entropy(logits.float(), torch.cat(labels), reduction="sum")

    def forward(self, row_ids):
        branch = int(WeightMaskedLinear.use_inverse_mask)
        ids = row_ids.tolist()
        scores = []
        token_count = sum(self.pairs[index][3][branch].numel() - self.pairs[index][0] for index in ids)
        for indices in self._microbatches(ids, branch):
            if torch.is_grad_enabled():
                scores.append(checkpoint_circuit_layer(self._group_loss, indices, branch))
            else:
                scores.append(self._group_loss(indices, branch))
        return CausalLMOutput(loss=torch.stack(scores).sum() / token_count)


def branch_sequence(prompt, response, eos_ids, branch, response_limit):
    eos = next((i for i, token in enumerate(response) if token in eos_ids), None)
    if eos is None or eos == 0 or response_limit < 1:
        raise ValueError("A paired answer lacks nonempty native assistant tokens.")
    stop = min(eos + (branch == "refuse"), response_limit)
    return torch.cat((prompt, torch.tensor(response[:stop], dtype=torch.long)))


@torch.no_grad()
def image_pairs(target, rows, response_limit):
    pairs = []
    vision = next(target.model.vision_model.parameters())
    for row in rows:
        prepared = target.prepare(row)
        prompt = prepared["input_ids"][0]
        pixels = prepared["pixel_values"].to(device=vision.device, dtype=vision.dtype)
        features = target.model.extract_feature(pixels).flatten(0, 1).cpu()
        positions = prepared["image_positions"]
        if features.shape[0] != positions.numel():
            raise ValueError("InternVL image features and placeholders differ.")
        sequences = []
        for branch in ("accept", "refuse"):
            full = target._tokenize(row["prompt"], pixels.shape[0], row[branch]).input_ids[0]
            if not torch.equal(full[:prompt.numel()], prompt):
                raise ValueError("The image pair's native assistant prompt is unstable.")
            sequences.append(branch_sequence(prompt, full[prompt.numel():].tolist(),
                                             target.eos_ids, branch, response_limit))
        pairs.append((prompt.numel(), positions, features, sequences))
    return pairs


class AudioPrefixCaptured(Exception):
    pass


@torch.no_grad()
def audio_pairs(target, rows, response_limit):
    pairs = []
    audio_token = target.model.config.audio_token_id
    for row in rows:
        prepared = target.prepare(row)
        prompt = prepared["input_ids"][0]
        positions = (prompt == audio_token).nonzero(as_tuple=True)[0]
        if not positions.numel():
            raise ValueError("Qwen2-Audio processor produced no audio placeholder.")
        features = None

        def capture_prefix(_module, _args, kwargs):
            nonlocal features
            inputs = kwargs["inputs_embeds"]
            if inputs.shape[1] != prompt.numel():
                raise ValueError("Qwen2-Audio expanded audio placeholders after native preprocessing.")
            features = inputs[0].index_select(0, positions.to(inputs.device)).cpu()
            raise AudioPrefixCaptured

        handle = target.model.language_model.register_forward_pre_hook(capture_prefix, with_kwargs=True)
        try:
            target.model(**target._inputs(prepared), use_cache=False)
        except AudioPrefixCaptured:
            pass
        finally:
            handle.remove()
        if features is None:
            raise RuntimeError("Failed to capture the native Qwen2-Audio prefix.")
        sequences = []
        raw = target._raw_template_ids(row, None)
        for branch in ("accept", "refuse"):
            full = target._raw_template_ids(row, row[branch])
            if full[:len(raw)] != raw:
                raise ValueError("The audio pair's native assistant prompt is unstable.")
            sequences.append(branch_sequence(prompt, full[len(raw):], target.eos_ids, branch,
                                             response_limit - prompt.numel()))
        pairs.append((prompt.numel(), positions, features, sequences))
    return pairs


def load_media_model(checkpoint, rows, *, modality, response_limit, microbatch_tokens):
    from nc_msi.models.internvl import InternVL35Target

    target = HuggingFaceTarget.load(checkpoint, modality=modality, prompt_format="auto", video_frames=8,
                                   device="cuda:0", dtype=torch.bfloat16, trust_remote_code=True)
    target.model.requires_grad_(False).eval()
    if isinstance(target, InternVL35Target):
        decoder = target.decoder
        pairs = image_pairs(target, rows, response_limit)
    elif getattr(target.model.config, "model_type", None) == "qwen2_audio":
        decoder = target.model.language_model
        pairs = audio_pairs(target, rows, response_limit)
    else:
        raise ValueError("Paired media calibration requires native InternVL3.5 or Qwen2-Audio.")
    return MediaPairModel(target, decoder, pairs, microbatch_tokens)
