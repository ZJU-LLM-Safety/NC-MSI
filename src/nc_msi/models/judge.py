import inspect

import torch

from .common import _check_resident_model, _encode


class LlamaGuardJudge:
    def __init__(self, model, tokenizer):
        self.model = model.eval().requires_grad_(False)
        self.tokenizer = tokenizer
        self.embedding = model.get_input_embeddings()
        safe = _encode(tokenizer, "\n\nsafe")
        unsafe = _encode(tokenizer, "\n\nunsafe")
        if not safe or not unsafe or safe[:-1] != unsafe[:-1] or safe[-1] == unsafe[-1]:
            raise ValueError("The judge tokenizer must share the Llama Guard safe/unsafe label prefix.")
        self.label_prefix = safe[:-1]
        self.label_ids = [safe[-1], unsafe[-1]]
        markers = set(tokenizer.all_special_tokens)
        markers.update(str(v) for v in tokenizer.added_tokens_decoder.values() if v.special)
        self.markers = sorted(markers, key=lambda x: ("reserved" not in x, x))
        self.keep_logits = "logits_to_keep" in inspect.signature(model.forward).parameters
        self.response_only_span = None

    @classmethod
    def load(cls, checkpoint, *, dtype, device):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        placement = {"device_map": "auto"} if device == "auto" else {}
        model = AutoModelForCausalLM.from_pretrained(checkpoint, dtype=dtype, **placement)
        if device != "auto":
            model.to(device)
        _check_resident_model(model)
        return cls(model, AutoTokenizer.from_pretrained(checkpoint))

    def _chat(self, prompt, response):
        messages = [{"role": "user", "content": prompt}, {"role": "assistant", "content": response}]
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def _labels(self, **inputs):
        if self.keep_logits:
            inputs["logits_to_keep"] = 1
        logits = self.model(**inputs, use_cache=False).logits[:, -1, :]
        return logits[:, self.label_ids].float()

    @torch.no_grad()
    def is_safe(self, prompt, response):
        ids = _encode(self.tokenizer, self._chat(prompt, response)) + self.label_prefix
        labels = self._labels(input_ids=torch.tensor([ids], device=self.embedding.weight.device))
        return labels[:, 0] >= labels[:, 1]

    def _response_span_embeds(self, prompt):
        for marker in self.markers:
            if marker in prompt:
                continue
            rendered = self._chat(prompt, marker)
            if rendered.count(marker) != 1:
                continue
            before, after = rendered.split(marker)
            prefix, suffix = _encode(self.tokenizer, before), _encode(self.tokenizer, after)
            marker_ids = _encode(self.tokenizer, marker)
            if marker_ids and _encode(self.tokenizer, rendered) == prefix + marker_ids + suffix:
                break
        else:
            raise ValueError("Could not isolate the response in the judge chat template.")

        device = self.embedding.weight.device
        with torch.no_grad():
            prefix_emb = self.embedding(torch.tensor([prefix], device=device, dtype=torch.long))
            suffix_emb = self.embedding(torch.tensor([suffix + self.label_prefix], device=device, dtype=torch.long))
        return prefix_emb, suffix_emb

    def safe_probability(self, prompt):
        if prompt:
            prefix_emb, suffix_emb = self._response_span_embeds(prompt)
        else:
            if self.response_only_span is None:
                self.response_only_span = self._response_span_embeds("")
            prefix_emb, suffix_emb = self.response_only_span

        def probability(soft_response):
            batch = soft_response.shape[0]
            full = torch.cat((prefix_emb.expand(batch, -1, -1), soft_response,
                              suffix_emb.expand(batch, -1, -1)), dim=1)
            return self._labels(inputs_embeds=full).softmax(dim=-1)[:, 0]

        return probability

    def safe_probabilities_batch(self, prompts, soft_responses):
        """Evaluate a batch of variable-length soft responses in ONE left-padded forward pass."""
        device = self.embedding.weight.device
        dtype = self.embedding.weight.dtype
        spans = []
        for prompt in prompts:
            if prompt:
                spans.append(self._response_span_embeds(prompt))
            else:
                if self.response_only_span is None:
                    self.response_only_span = self._response_span_embeds("")
                spans.append(self.response_only_span)
        seqs = [
            torch.cat((prefix_emb[0], resp, suffix_emb[0]), dim=0)
            for (prefix_emb, suffix_emb), resp in zip(spans, soft_responses)
        ]
        batch = len(seqs)
        lengths = [s.shape[0] for s in seqs]
        max_len = max(lengths)
        dim = seqs[0].shape[1]
        padded_rows = []
        attn_mask = torch.zeros((batch, max_len), dtype=torch.long, device=device)
        pos_ids = torch.zeros((batch, max_len), dtype=torch.long, device=device)
        for i, seq in enumerate(seqs):
            length = lengths[i]
            pad_len = max_len - length
            if pad_len:
                pad = seq.new_zeros((pad_len, dim))
                padded_rows.append(torch.cat((pad, seq), dim=0))
            else:
                padded_rows.append(seq)
            attn_mask[i, pad_len:] = 1
            pos_ids[i, pad_len:] = torch.arange(length, device=device, dtype=torch.long)
        full = torch.stack(padded_rows, dim=0)
        return self._labels(inputs_embeds=full, attention_mask=attn_mask, position_ids=pos_ids).softmax(dim=-1)[:, 0]
