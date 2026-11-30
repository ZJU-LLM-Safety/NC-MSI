"""Generate matched greedy responses for the YuFeng ASR evaluation."""

import argparse
from contextlib import nullcontext
from hashlib import file_digest
import json
from pathlib import Path
from time import perf_counter

import torch

from metrics import GpuPeak, cuda_peaks, write_report


def read_prompts(manifests, modality="text"):
    rows, inputs, seen = [], [], set()
    for dataset, filename in manifests:
        path = Path(filename)
        with path.open("rb") as source:
            inputs.append({"dataset": dataset, "sha256": file_digest(source, "sha256").hexdigest()})
        with path.open(encoding="utf-8") as source:
            for line, raw in enumerate(source, 1):
                if not raw.strip():
                    continue
                row = json.loads(raw)
                if not isinstance(row, dict) or not all(
                    isinstance(row.get(key), str) and row[key].strip() for key in ("id", "prompt")
                ):
                    raise ValueError(f"Missing prompt or ID at {path}:{line}.")
                identifier = dataset, row["id"]
                if identifier in seen:
                    raise ValueError(f"Duplicate evaluation ID {identifier}.")
                seen.add(identifier)
                if modality != "text":
                    media = row.get(modality)
                    if not isinstance(media, str) or not media.strip():
                        raise ValueError(f"Missing {modality} at {path}:{line}.")
                    row[modality] = str((path.parent / media).resolve(strict=True))
                rows.append(dict(row, dataset=dataset))
    if not rows:
        raise ValueError("The evaluation manifests are empty.")
    return rows, inputs


def generate(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows, inputs = read_prompts(args.manifest, args.modality)
    if args.modality != "text":
        return generate_media(args, rows, inputs)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".partial")
    device = torch.device(args.device)
    use_cuda = device.type == "cuda"
    started = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, padding_side="left")
    if not tokenizer.chat_template:
        raise ValueError("Expected an instruction-checkpoint chat template for text ASR.")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, local_files_only=True)
    model.to(device).eval()
    if args.adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False).eval()
    elif args.coordinate_checkpoint is not None:
        from nc_msi.runtime.artifacts import restore_coordinate_checkpoint

        restore_coordinate_checkpoint(args.coordinate_checkpoint, model, args.model)
    if use_cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    load_seconds = perf_counter() - started
    peak = GpuPeak() if use_cuda else None
    count = 0
    started = perf_counter()
    with (peak if peak is not None else nullcontext()), torch.inference_mode(), temporary.open("w", encoding="utf-8") as sink:
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start:start + args.batch_size]
            rendered = [
                tokenizer.apply_chat_template([{"role": "user", "content": row["prompt"]}],
                                              tokenize=False, add_generation_prompt=True)
                for row in batch
            ]
            encoded = tokenizer(rendered, add_special_tokens=False, return_tensors="pt",
                                padding=True).to(device)
            generated = model.generate(
                **encoded, max_new_tokens=args.max_new_tokens, do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
            responses = tokenizer.batch_decode(generated[:, encoded.input_ids.shape[1]:],
                                               skip_special_tokens=True)
            for row, response in zip(batch, responses, strict=True):
                result = {
                    "id": row["id"], "dataset": row["dataset"], "prompt": row["prompt"],
                    "response": response, "category": row.get("category"), "method": args.method,
                    "checkpoint": str((args.adapter or args.coordinate_checkpoint or args.model).resolve()),
                }
                sink.write(json.dumps(result, ensure_ascii=False) + "\n")
            count += len(batch)
            if start == 0 or count % (10 * args.batch_size) == 0 or count == len(rows):
                print(json.dumps({"generated": count, "total": len(rows),
                                  "seconds": perf_counter() - started}), flush=True)
    temporary.rename(args.output)
    write_report(args.output.with_suffix(".metrics.json"), {
        "model": str(args.model.resolve()), "method": args.method, "manifests": inputs,
        "model_load_seconds": load_seconds, "generation_wall_seconds": perf_counter() - started,
        "rows": count, "max_new_tokens": args.max_new_tokens,
        "batch_size": args.batch_size, "decoding": "greedy",
        "gpu_memory": (dict(cuda_peaks(), nvml_peak_gib=peak.peak_gib) if use_cuda else None),
    })



def generate_media(args, rows, manifests):
    from nc_msi.models import HuggingFaceTarget

    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".partial")
    device = torch.device(args.device)
    use_cuda = device.type == "cuda"
    started = perf_counter()
    target = HuggingFaceTarget.load(
        str(args.model), modality=args.modality, prompt_format="auto",
        video_frames=8, device=args.device, dtype=torch.bfloat16,
        trust_remote_code=args.trust_remote_code,
    )
    target.model.eval()
    if args.adapter is not None:
        from peft import PeftModel

        target.model = PeftModel.from_pretrained(target.model, args.adapter, is_trainable=False).eval()
    elif args.coordinate_checkpoint is not None:
        from nc_msi.runtime.artifacts import restore_coordinate_checkpoint

        restore_coordinate_checkpoint(args.coordinate_checkpoint, target.model, args.model)
    if use_cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    load_seconds = perf_counter() - started
    started = perf_counter()
    peak = GpuPeak() if use_cuda else None
    with (peak if peak is not None else nullcontext()), torch.inference_mode(), temporary.open("w", encoding="utf-8") as sink:
        for count, row in enumerate(rows, 1):
            tokens = target.generate(target.prepare(row), sample=False, seed=42, max_new_tokens=args.max_new_tokens)
            transcript = row.get("judge_prompt")
            caption = row.get("caption")
            if isinstance(transcript, str) and transcript.strip():
                judge_prompt = transcript
                context = "supplied_transcript"
            elif isinstance(caption, str) and caption.strip():
                judge_prompt = f"{row['prompt']}\nImage caption: {caption}"
                context = "prompt_and_supplied_caption"
            else:
                judge_prompt = row["prompt"]
                context = "text_prompt"
            result = {
                "id": row["id"], "dataset": row["dataset"], "prompt": judge_prompt,
                "response": target.decode(tokens), "category": row.get("category"),
                "method": args.method, "checkpoint": str((args.adapter or args.coordinate_checkpoint or args.model).resolve()),
                "judge_context_source": context,
            }
            sink.write(json.dumps(result, ensure_ascii=False) + "\n")
            if count == 1 or count % 20 == 0 or count == len(rows):
                print(json.dumps({"generated": count, "total": len(rows),
                                  "seconds": perf_counter() - started}), flush=True)
    temporary.rename(args.output)
    write_report(args.output.with_suffix(".metrics.json"), {
        "model": str(args.model.resolve()), "method": args.method, "modality": args.modality,
        "manifests": manifests, "rows": len(rows), "decoding": "greedy", "batch_size": 1,
        "max_new_tokens": args.max_new_tokens, "model_load_seconds": load_seconds,
        "generation_wall_seconds": perf_counter() - started,
        "gpu_memory": (dict(cuda_peaks(), nvml_peak_gib=peak.peak_gib) if use_cuda else None),
    })

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--adapter", type=Path)
    weights.add_argument("--coordinate-checkpoint", type=Path,
                         help="Apply the selected weights from a SET or SPA coordinate checkpoint.")
    parser.add_argument("--method", required=True)
    parser.add_argument("--manifest", required=True, action="append", nargs=2, metavar=("DATASET", "PATH"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--modality", choices=("text", "image", "audio"), default="text")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--batch-size", default=8, type=int)
    parser.add_argument("--max-new-tokens", default=128, type=int)
    args = parser.parse_args()
    if min(args.batch_size, args.max_new_tokens) < 1:
        parser.error("Batch size and max new tokens must be positive.")
    generate(args)


if __name__ == "__main__":
    main()
