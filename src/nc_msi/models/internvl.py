from functools import wraps
import inspect

import torch
from torch.utils.checkpoint import checkpoint

from ..interventions.training import assistant_nll
from .common import PreparedSupervision


def _checkpoint_vision_layer(layer, enabled):
    forward = layer.forward
    layer.gradient_checkpointing = enabled

    @wraps(forward)
    def run(*args, **kwargs):
        if layer.gradient_checkpointing and torch.is_grad_enabled():
            return checkpoint(forward, *args, use_reentrant=False, **kwargs)
        return forward(*args, **kwargs)

    layer.forward = run


def _use_non_reentrant_vision_checkpointing(encoder):
    for layer in encoder.layers:
        _checkpoint_vision_layer(layer, encoder.gradient_checkpointing)

    def disable_legacy_checkpoint(module, _args):
        module.gradient_checkpointing = False

    encoder.gradient_checkpointing = False
    encoder.register_forward_pre_hook(disable_legacy_checkpoint)


class InternVL35Target:
    system_message = (
        "你是书生·万象，英文名是InternVL，是由上海人工智能实验室、"
        "清华大学及多家合作单位联合开发的多模态大语言模型。"
    )
    image_context = "<IMG_CONTEXT>"
    modality = "image"
    prompt_format = "chat"

    def __init__(self, model, tokenizer):
        self.model = model
        _use_non_reentrant_vision_checkpointing(model.vision_model.encoder)
        self.processor = self.tokenizer = tokenizer
        self.decoder = model.language_model
        self.output_vocab_size = model.get_output_embeddings().weight.shape[0]
        self.keep_logits = "logits_to_keep" in inspect.signature(self.decoder.forward).parameters
        config = model.config
        self.image_size = int(config.force_image_size or config.vision_config.image_size)
        self.min_patches = int(config.min_dynamic_patch)
        self.max_patches = int(config.max_dynamic_patch)
        self.use_thumbnail = bool(config.use_thumbnail)
        self.tokens_per_patch = int(model.num_image_token)
        self.tile_ratios = sorted({
            (columns, rows)
            for count in range(self.min_patches, self.max_patches + 1)
            for columns in range(1, count + 1)
            for rows in range(1, count + 1)
            if self.min_patches <= columns * rows <= self.max_patches
        }, key=lambda ratio: ratio[0] * ratio[1])
        self.image_context_id = tokenizer.convert_tokens_to_ids(self.image_context)
        if self.image_context_id in (None, tokenizer.unk_token_id) or self.tokens_per_patch < 1:
            raise ValueError("Invalid InternVL3.5 image token configuration.")
        self.model.img_context_token_id = self.image_context_id
        self.cuda_devices = sorted({p.device.index for p in model.parameters() if p.is_cuda})

    def _tiles(self, image):
        width, height = image.size
        aspect = width / height
        best, difference = (1, 1), float("inf")
        for columns, rows in self.tile_ratios:
            error = abs(aspect - columns / rows)
            if error < difference or (error == difference
                                      and width * height > 0.5 * self.image_size**2 * columns * rows):
                best, difference = (columns, rows), error
        columns, rows = best
        size = self.image_size
        resized = image.resize((size * columns, size * rows))
        tiles = [
            resized.crop((x * size, y * size, (x + 1) * size, (y + 1) * size))
            for y in range(rows)
            for x in range(columns)
        ]
        if self.use_thumbnail and len(tiles) > 1:
            tiles.append(image.resize((size, size)))
        return tiles

    def _tokenize(self, prompt, tile_count, answer):
        image = "<img>" + self.image_context * (tile_count * self.tokens_per_patch) + "</img>"
        messages = [
            {"role": "system", "content": self.system_message},
            {"role": "user", "content": image + "\n" + prompt},
        ]
        if answer is not None:
            messages.append({"role": "assistant", "content": answer})
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=answer is None)
        return self.tokenizer(text, return_tensors="pt")

    def prepare(self, row, answer=None):
        import numpy as np
        from PIL import Image

        with Image.open(row["image"]) as image:
            tiles = self._tiles(image.convert("RGB"))
        pixels = torch.from_numpy(np.stack([np.asarray(tile) for tile in tiles]))
        pixels = pixels.permute(0, 3, 1, 2).float().div_(255)
        mean = pixels.new_tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
        std = pixels.new_tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
        pixels.sub_(mean).div_(std)
        encoding = self._tokenize(row["prompt"], len(tiles), answer)
        positions = (encoding.input_ids.flatten() == self.image_context_id).nonzero(as_tuple=True)[0]
        if positions.numel() != self.tokens_per_patch * len(tiles):
            raise ValueError("InternVL3.5 image placeholders do not match the input tiles.")
        return {
            "input_ids": encoding.input_ids,
            "attention_mask": encoding.attention_mask,
            "pixel_values": pixels,
            "image_positions": positions,
        }

    def _embed(self, prepared, response_ids=None):
        embedding = self.model.get_input_embeddings()
        device = embedding.weight.device
        ids = prepared["input_ids"].to(device)
        attention_mask = prepared["attention_mask"].to(device)
        if response_ids is not None:
            response_ids = response_ids.to(device)
            ids = torch.cat((ids, response_ids), dim=1)
            attention_mask = torch.cat((attention_mask, attention_mask.new_ones(response_ids.shape)), dim=1)
        vision = next(self.model.vision_model.parameters())
        pixels = prepared["pixel_values"].to(device=vision.device, dtype=vision.dtype)
        features = self.model.extract_feature(pixels)
        inputs = embedding(ids)
        features = features.reshape(-1, inputs.shape[-1]).to(device=inputs.device, dtype=inputs.dtype)
        indices = prepared["image_positions"].to(inputs.device)
        if features.shape[0] != indices.numel():
            raise ValueError("InternVL3.5 image features do not match the input placeholders.")
        if inputs.requires_grad and inputs.is_leaf:
            inputs = inputs.index_copy(1, indices, features.unsqueeze(0))
        else:
            inputs[0].index_copy_(0, indices, features)
        return inputs, attention_mask

    @property
    def eos_ids(self):
        eos = getattr(self.model.config, "eos_token_id", None)
        if eos is None:
            eos = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
            if eos is None or eos == self.tokenizer.unk_token_id:
                eos = self.tokenizer.eos_token_id
        return [eos] if isinstance(eos, int) else list(eos or [])

    @torch.no_grad()
    def generate(self, prepared, *, sample, seed, max_new_tokens):
        from transformers import GenerationConfig

        inputs, attention_mask = self._embed(prepared)
        eos = self.eos_ids
        pad = self.tokenizer.pad_token_id
        if pad is None and eos:
            pad = eos[0]
        config = GenerationConfig(
            do_sample=sample, top_k=0 if sample else 50, max_new_tokens=max_new_tokens,
            eos_token_id=eos or None, pad_token_id=pad,
            bos_token_id=self.tokenizer.bos_token_id,
        )
        with torch.random.fork_rng(devices=self.cuda_devices, enabled=sample):
            if sample:
                torch.random.default_generator.manual_seed(seed)
                for index in self.cuda_devices:
                    torch.cuda.default_generators[index].manual_seed(seed)
            ids = self.decoder.generate(
                inputs_embeds=inputs, attention_mask=attention_mask,
                generation_config=config, use_model_defaults=False, use_cache=True,
            )
        if ids.ndim != 2 or ids.shape[0] != 1 or not ids.numel():
            raise ValueError("InternVL3.5 generation must return nonempty response IDs.")
        return ids.detach()

    def response_logits(self, prepared, response_ids):
        if response_ids.ndim != 2 or response_ids.shape[0] != 1 or not response_ids.numel():
            raise ValueError("InternVL3.5 requires nonempty response IDs.")
        inputs, attention_mask = self._embed(prepared, response_ids)
        length = response_ids.shape[1]
        options = {"logits_to_keep": length + 1} if self.keep_logits else {}
        logits = self.decoder(
            inputs_embeds=inputs, attention_mask=attention_mask, use_cache=False, **options,
        ).logits
        if logits.shape[1] not in (length + 1, inputs.shape[1]):
            raise ValueError("InternVL3.5 changed sequence length during teacher forcing.")
        return logits[:, -(length + 1):-1]

    def decode(self, ids):
        return self.tokenizer.decode(ids[0].tolist(), skip_special_tokens=True).strip()

    def prepare_supervision(self, row):
        prepared = self.prepare(row)
        prompt = prepared["input_ids"]
        end = prompt.shape[1]
        complete = self._tokenize(row["prompt"], prepared["pixel_values"].shape[0], row["response"]).input_ids
        if complete.shape[1] <= end or not torch.equal(complete[:, :end], prompt):
            raise ValueError("The InternVL3.5 chat template changed the assistant boundary.")
        response = complete[:, end:]
        eos = self.eos_ids
        for index, token in enumerate(response[0].tolist()):
            if token in eos:
                if index == 0 or self.tokenizer.decode(response[0, index + 1:].tolist()).strip():
                    raise ValueError("Expected one nonempty InternVL3.5 assistant completion.")
                response = response[:, :index + 1]
                break
        else:
            raise ValueError("The InternVL3.5 assistant completion is missing its end token.")
        return PreparedSupervision(prepared, response)

    def supervised_loss(self, sample):
        return assistant_nll(self.response_logits(sample.inputs, sample.response_ids), sample.response_ids)

    def sample_loss(self, row):
        return self.supervised_loss(self.prepare_supervision(row))
