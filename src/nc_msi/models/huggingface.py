import inspect
from pathlib import Path

import torch

from ..interventions.training import assistant_nll
from .common import PreparedSupervision, _check_resident_model, _encode
from .media import _load_audio, _load_video


def _device(model):
    return model.get_input_embeddings().weight.device


def _onevision_flash_attention_compatibility():
    from transformers import modeling_flash_attention_utils as attention

    if attention.is_flash_attn_available() and not hasattr(attention, "flash_attn_varlen_func"):
        from flash_attn import flash_attn_varlen_func

        attention.flash_attn_varlen_func = flash_attn_varlen_func


class HuggingFaceTarget:
    def __init__(self, model, processor, *, modality="text", prompt_format="auto", video_frames=8):
        self.model = model
        self.processor = processor
        self.tokenizer = processor if modality == "text" else processor.tokenizer
        self.modality = modality
        self.video_frames = video_frames
        self.prompt_format = prompt_format
        if prompt_format == "auto":
            self.prompt_format = "chat" if getattr(processor, "chat_template", None) else "completion"
        if getattr(model.config, "is_encoder_decoder", False):
            raise ValueError("The CLI target must be a decoder-only model.")
        if modality != "text" and self.prompt_format != "chat":
            raise ValueError("A native processor chat template is required for media inputs.")
        self.forward_fields = inspect.signature(model.forward).parameters
        self.cuda_devices = sorted({p.device.index for p in model.parameters() if p.is_cuda})
        self.media_token_ids = sorted({
            token_id
            for owner in (model.config, processor, self.tokenizer)
            for name in ("image_token_id", "video_token_id", "vision_start_token_id",
                         "audio_token_id", "audio_token_index")
            if isinstance(token_id := getattr(owner, name, None), int) and token_id >= 0
        })

    @classmethod
    def load(cls, checkpoint, *, modality, prompt_format, video_frames, device,
             dtype, revision=None, trust_remote_code=False):
        from transformers import (
            AutoConfig, AutoModel, AutoModelForCausalLM, AutoModelForImageTextToText,
            AutoProcessor, AutoTokenizer,
        )

        options = dict(revision=revision, trust_remote_code=trust_remote_code)
        placement = {"device_map": device} if device in ("auto", "balanced") else {}
        config = AutoConfig.from_pretrained(checkpoint, **options)
        if modality == "image" and config.model_type == "internvl_chat":
            from .internvl import InternVL35Target

            tokenizer = AutoTokenizer.from_pretrained(checkpoint, use_fast=False, **options)
            model = AutoModel.from_pretrained(
                checkpoint, config=config, dtype=dtype, use_flash_attn=False, **placement, **options,
            )
            if device not in ("auto", "balanced"):
                model.to(device)
            _check_resident_model(model)
            decoder = model.language_model
            if decoder.config.model_type in {"qwen2", "qwen3", "llama"}:
                for decoder_config in (model.config.llm_config, decoder.config, decoder.model.config):
                    decoder_config._attn_implementation = "sdpa"
            return InternVL35Target(model, tokenizer)
        if modality == "text":
            processor = AutoTokenizer.from_pretrained(checkpoint, **options)
            loader = AutoModelForCausalLM
        else:
            processor = AutoProcessor.from_pretrained(checkpoint, use_fast=False, **options)
            if modality == "audio":
                from transformers import Qwen2AudioForConditionalGeneration

                loader = Qwen2AudioForConditionalGeneration
            elif config.model_type == "llavaonevision1_5":
                _onevision_flash_attention_compatibility()
                loader = AutoModelForCausalLM
            else:
                loader = AutoModelForImageTextToText
        model = loader.from_pretrained(checkpoint, config=config, dtype=dtype, **placement, **options)
        if device not in ("auto", "balanced"):
            model.to(device)
        _check_resident_model(model)
        return cls(model, processor, modality=modality, prompt_format=prompt_format, video_frames=video_frames)

    def _messages(self, row, answer):
        content = row["prompt"]
        if self.modality != "text":
            media = str(Path(row[self.modality]).resolve(strict=True))
            content = [{"type": self.modality, "path": media}, {"type": "text", "text": content}]
        messages = [{"role": "user", "content": content}]
        if answer is not None:
            content = answer if self.modality == "text" else [{"type": "text", "text": answer}]
            messages.append({"role": "assistant", "content": content})
        return messages

    def prepare(self, row, answer=None):
        if self.prompt_format == "completion":
            text = f"User: {row['prompt']}\nAssistant:"
            return dict(self.tokenizer(text, return_tensors="pt", return_attention_mask=True))
        messages = self._messages(row, answer)
        options = dict(add_generation_prompt=answer is None, return_tensors="pt")
        if self.modality == "audio":
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=answer is None
            )
            rate = self.processor.feature_extractor.sampling_rate
            wave = _load_audio(row["audio"], rate)
            return dict(self.processor(text=text, audio=wave, sampling_rate=rate, return_tensors="pt"))
        if self.modality == "video":
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=answer is None
            )
            frames, fps = _load_video(messages[0]["content"][0]["path"], self.video_frames)
            return dict(self.processor(text=text, videos=[frames], fps=fps,
                                       do_sample_frames=False, return_tensors="pt"))
        return dict(self.processor.apply_chat_template(messages, tokenize=True, return_dict=True, **options))

    def _inputs(self, prepared):
        device = _device(self.model)
        return {
            key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
            for key, value in prepared.items()
            if key != "token_type_ids" or key in self.forward_fields
        }

    @property
    def output_vocab_size(self):
        return self.model.get_output_embeddings().weight.shape[0]

    @property
    def eos_ids(self):
        eos = self.model.generation_config.eos_token_id
        if eos is None:
            eos = self.tokenizer.eos_token_id
        return [eos] if isinstance(eos, int) else list(eos or [])

    @torch.no_grad()
    def generate(self, prepared, *, sample, seed, max_new_tokens):
        from transformers import GenerationConfig

        inputs = self._inputs(prepared)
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
            output = self.model.generate(**inputs, generation_config=config, use_model_defaults=False)
        prefix = inputs["input_ids"]
        if output.shape[1] <= prefix.shape[1] or not torch.equal(output[:, :prefix.shape[1]], prefix):
            raise ValueError("Generation must return the prompt followed by nonempty response IDs.")
        return output[:, prefix.shape[1]:].detach()

    @torch.inference_mode()
    def generate_batch(self, prepared_list, *, sample, seeds, max_new_tokens):
        """Fast left-padded KV-cache batched generation for text decoder-only models."""
        from transformers.cache_utils import DynamicCache

        device = _device(self.model)
        eos = self.eos_ids
        pad = self.tokenizer.pad_token_id
        if pad is None:
            pad = eos[0] if eos else 0
        prompts = [p["input_ids"][0] for p in prepared_list]
        batch = len(prompts)
        prompt_lens = [p.numel() for p in prompts]
        max_p = max(prompt_lens)
        input_ids = torch.full((batch, max_p), pad, dtype=torch.long, device=device)
        attn_buf = torch.zeros((batch, max_p + max_new_tokens), dtype=torch.long, device=device)
        pos_ids = torch.zeros((batch, max_p), dtype=torch.long, device=device)
        for i, p in enumerate(prompts):
            plen = prompt_lens[i]
            offset = max_p - plen
            input_ids[i, offset:] = p.to(device, non_blocking=True)
            attn_buf[i, offset:max_p] = 1
            pos_ids[i, offset:] = torch.arange(plen, device=device, dtype=torch.long)

        cache = DynamicCache()
        keep_arg = {"logits_to_keep": 1} if "logits_to_keep" in self.forward_fields else {}
        out = self.model(
            input_ids=input_ids,
            attention_mask=attn_buf[:, :max_p],
            position_ids=pos_ids,
            past_key_values=cache,
            use_cache=True,
            return_dict=True,
            **keep_arg,
        )
        logits = out.logits[:, -1, :]
        gens = [torch.Generator(device=device).manual_seed(s) for s in seeds] if sample else None
        eos_tensor = torch.tensor(eos, dtype=torch.long, device=device) if eos else None
        generated = torch.empty((batch, max_new_tokens), dtype=torch.long, device=device)
        finished = torch.zeros(batch, dtype=torch.bool, device=device)
        lengths = torch.full((batch,), max_new_tokens, dtype=torch.long, device=device)
        next_pos = torch.tensor(prompt_lens, dtype=torch.long, device=device).unsqueeze(1)
        gumbel_buf = torch.empty((batch, logits.shape[-1]), dtype=torch.float32, device=device) if sample else None

        for step in range(max_new_tokens):
            if sample:
                for i, gen in enumerate(gens):
                    gumbel_buf[i].exponential_(generator=gen)
                gumbel_buf.log_().neg_()
                next_tok = (logits.float() + gumbel_buf).argmax(dim=-1)
            else:
                next_tok = logits.argmax(dim=-1)
            if eos_tensor is not None:
                is_eos = (next_tok.unsqueeze(1) == eos_tensor.unsqueeze(0)).any(dim=1)
                newly_done = is_eos & (~finished)
                lengths = torch.where(newly_done, step + 1, lengths)
                finished = finished | is_eos
            generated[:, step] = torch.where(finished & (lengths <= step), pad, next_tok)
            if step + 1 == max_new_tokens:
                break
            if eos_tensor is not None and (step & 3) == 3 and bool(finished.all()):
                break
            cur_len = max_p + step + 1
            attn_buf[:, max_p + step] = (~(finished & (lengths <= step))).to(torch.long)
            out = self.model(
                input_ids=next_tok.unsqueeze(1),
                attention_mask=attn_buf[:, :cur_len],
                position_ids=next_pos,
                past_key_values=cache,
                use_cache=True,
                return_dict=True,
                **keep_arg,
            )
            logits = out.logits[:, -1, :]
            next_pos = next_pos + 1

        lens_list = lengths.tolist()
        return [generated[i:i + 1, :lens_list[i]].clone() for i in range(batch)]

    def response_logits_batch_flat(self, prepared_list, response_ids_list):
        """Compute concatenated response logits [sum(R_i), vocab] in ONE right-padded forward pass."""
        device = _device(self.model)
        pad = self.tokenizer.pad_token_id
        if pad is None:
            eos = self.eos_ids
            pad = eos[0] if eos else 0
        seqs = []
        prompt_lens = []
        resp_lens = []
        for prep, r_ids in zip(prepared_list, response_ids_list):
            p = prep["input_ids"][0].to(device, non_blocking=True)
            r = r_ids[0].to(device, non_blocking=True)
            prompt_lens.append(p.numel())
            resp_lens.append(r.numel())
            seqs.append(torch.cat((p, r), dim=0))
        batch = len(seqs)
        max_len = max(s.numel() for s in seqs)
        full_ids = torch.full((batch, max_len), pad, dtype=torch.long, device=device)
        attn_mask = torch.zeros((batch, max_len), dtype=torch.long, device=device)
        for i, seq in enumerate(seqs):
            length = seq.numel()
            full_ids[i, :length] = seq
            attn_mask[i, :length] = 1
        base = getattr(self.model, "model", None)
        lm_head = self.model.get_output_embeddings()
        if base is not None and lm_head is not None and getattr(self.model.config, "model_type", None) != "llavaonevision1_5":
            hidden = base(input_ids=full_ids, attention_mask=attn_mask, use_cache=False, return_dict=True).last_hidden_state
            slices = [hidden[i, p_len - 1:p_len + r_len - 1, :] for i, (p_len, r_len) in enumerate(zip(prompt_lens, resp_lens))]
            flat_hidden = torch.cat(slices, dim=0)
            return lm_head(flat_hidden), resp_lens
        logits = self.model(input_ids=full_ids, attention_mask=attn_mask, use_cache=False, return_dict=True).logits
        slices = [logits[i, p_len - 1:p_len + r_len - 1, :] for i, (p_len, r_len) in enumerate(zip(prompt_lens, resp_lens))]
        return torch.cat(slices, dim=0), resp_lens

    def response_logits(self, prepared, response_ids):
        inputs = self._inputs(prepared)
        prompt = inputs["input_ids"]
        length = prompt.shape[1]
        response_ids = response_ids.to(prompt.device)
        full = torch.cat((prompt, response_ids), dim=1)
        inputs["input_ids"] = full
        if "attention_mask" in inputs:
            mask = inputs["attention_mask"]
            inputs["attention_mask"] = torch.cat((mask, mask.new_ones(response_ids.shape)), dim=1)
        for key in ("token_type_ids", "mm_token_type_ids"):
            if key in inputs:
                values = inputs[key]
                fill = values[:, -1:].expand_as(response_ids) if key == "token_type_ids" else values.new_zeros(response_ids.shape)
                inputs[key] = torch.cat((values, fill), dim=1)
        return self._logits_for_response(inputs, length, full.shape[1])

    def _logits_for_response(self, inputs, start, stop):
        full = inputs["input_ids"]
        inputs.pop("position_ids", None)
        for owner in (self.model, getattr(self.model, "model", None)):
            if hasattr(owner, "rope_deltas"):
                owner.rope_deltas = None
        if (self.modality != "text" and self.media_token_ids
                and torch.isin(full[:, start:], full.new_tensor(self.media_token_ids)).any()):
            return self._cached_response_logits(inputs, start, stop)
        if "cache_position" in self.forward_fields:
            inputs["cache_position"] = torch.arange(full.shape[1], device=full.device)
        count = full.shape[1] - start + 1
        if "logits_to_keep" in self.forward_fields:
            inputs["logits_to_keep"] = count
        elif getattr(self.model.config, "model_type", None) == "llavaonevision1_5":
            hidden = self.model.model(**inputs, use_cache=False, return_dict=True).last_hidden_state
            if hidden.shape[1] != full.shape[1]:
                raise ValueError("The target changed sequence length during teacher forcing.")
            return self.model.get_output_embeddings()(hidden[:, start - 1:stop - 1, :])
        output = self.model(**inputs, use_cache=False, return_dict=True)
        if output.logits.shape[1] == full.shape[1]:
            return output.logits[:, start - 1:stop - 1, :]
        if output.logits.shape[1] == count:
            return output.logits[:, :stop - start, :]
        raise ValueError("The target changed sequence length during teacher forcing.")

    def _cached_response_logits(self, inputs, start, stop):
        full = inputs["input_ids"]
        positions = torch.arange(full.shape[1], device=full.device)
        sequence_fields = {"attention_mask", "token_type_ids", "mm_token_type_ids"}

        def forward(end, cache_position, past=None):
            fields = {
                key: value[:, :end] if key in sequence_fields else value
                for key, value in inputs.items() if key != "input_ids"
            }
            if "logits_to_keep" in self.forward_fields:
                fields["logits_to_keep"] = 1 if past is None else cache_position.numel()
            feeds = self.model.prepare_inputs_for_generation(
                full[:, :end], past_key_values=past, cache_position=cache_position,
                use_cache=True, **fields,
            )
            return self.model(**feeds, return_dict=True)

        prefix = forward(start, positions[:start])
        first = prefix.logits[:, -1:, :]
        if stop == start + 1:
            return first
        if prefix.past_key_values is None:
            raise ValueError("The target must return its prefill cache for assistant media tokens.")
        rest = forward(stop - 1, positions[start:stop - 1], prefix.past_key_values).logits
        if rest.shape[1] != stop - start - 1:
            raise ValueError("The target changed sequence length during cached teacher forcing.")
        return torch.cat((first, rest), dim=1)

    def decode(self, ids):
        return self.tokenizer.decode(ids[0].tolist(), skip_special_tokens=True).strip()

    def _raw_template_ids(self, row, answer):
        rendered = self.processor.apply_chat_template(
            self._messages(row, answer), tokenize=False, add_generation_prompt=answer is None,
        )
        return _encode(self.tokenizer, rendered)

    def _response_end(self, response):
        eos = set(self.eos_ids)
        return next((index + 1 for index, token in enumerate(response) if token in eos), len(response))

    def prepare_supervision(self, row):
        if self.prompt_format == "completion":
            ids = _encode(self.tokenizer, " " + row["response"])
            if self.eos_ids:
                ids.append(self.eos_ids[0])
            response = torch.tensor([ids], dtype=torch.long)
            return PreparedSupervision(self.prepare(row), response)

        answer = row["response"]
        full = self.prepare(row, answer)
        full_ids = full["input_ids"]
        if self.modality != "text":
            raw_prompt = self._raw_template_ids(row, None)
            raw_full = self._raw_template_ids(row, answer)
            suffix = raw_full[len(raw_prompt):]
            if (raw_full[:len(raw_prompt)] == raw_prompt and suffix and len(suffix) < full_ids.shape[1]
                    and full_ids[0, -len(suffix):].tolist() == suffix):
                start = full_ids.shape[1] - len(suffix)
                stop = start + self._response_end(suffix)
                return PreparedSupervision(full, full_ids[:, start:stop], (start, stop))

        prepared = self.prepare(row)
        prompt = prepared["input_ids"]
        length = prompt.shape[1]
        if not torch.equal(prompt, full_ids[:, :length]):
            raise ValueError("The chat template changed the prompt at the assistant boundary.")
        response = full_ids[:, length:]
        response = response[:, :self._response_end(response[0].tolist())]
        return PreparedSupervision(prepared, response)

    def supervised_loss(self, sample):
        if sample.full_span is None:
            logits = self.response_logits(sample.inputs, sample.response_ids)
        else:
            logits = self._logits_for_response(self._inputs(sample.inputs), *sample.full_span)
        return assistant_nll(logits, sample.response_ids)

    def sample_loss(self, row):
        return self.supervised_loss(self.prepare_supervision(row))
