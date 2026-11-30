"""Time the released SN-Tune trainer with local data and pinned dependencies."""

from argparse import ArgumentParser
import json
from math import isfinite
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import torch

from metrics import GpuPeak, cuda_peaks, write_report
from nc_msi.runtime.artifacts import file_sha256
from nc_msi.runtime.data import read_rows
from rsn_tune_bank import subtract_foundation
from sn_attribution import COMPONENTS, SOURCE_REVISION, load_released_runtime


TRAINER_PATCH = {"transformers.trainer": ("trainer.py", "2e9c50bff29b089e5d2d545c2009abed6832b3c7")}


def read_mask(path, model, role):
    artifact = json.loads(path.read_text())
    if (artifact.get("source_revision") != SOURCE_REVISION
            or artifact.get("corpus_role") != role
            or artifact.get("processed_prompts", 0) < 200
            or artifact.get("processed_prompts") != artifact.get("configured_corpus_samples")
            or Path(artifact["model"]).resolve() != model.resolve()
            or artifact.get("checkpoint_index_sha256") != file_sha256(model / "model.safetensors.index.json")):
        raise ValueError(f"Expected complete released {role} PLND for the same local checkpoint.")
    return artifact["components"]


def run(args):
    if args.checkpoint and args.checkpoint.exists():
        raise FileExistsError(args.checkpoint)
    safety = read_mask(args.safety_mask, args.model, "safety")
    if args.foundation_mask is not None:
        foundation = read_mask(args.foundation_mask, args.model, "foundation")
        safety = subtract_foundation(safety, foundation)
    neurons = [{layer: set(safety[component].get(str(layer), ())) for layer in range(32)}
               for component in COMPONENTS]
    count = (args.warmup + args.steps) * args.batch_size * args.grad_accum
    rows = read_rows(args.data, "text", training=True, limit=count, sample_seed=42)
    sys.path.insert(0, str(args.dependencies.resolve()))
    transformers = load_released_runtime(args.runtime, args.patches, TRAINER_PATCH)
    from peft import prepare_model_for_kbit_training

    class StepTiming(transformers.TrainerCallback):
        def on_step_begin(self, *unused, **kwargs):
            torch.cuda.synchronize()
            self.started = perf_counter()

        def on_step_end(self, training_args, state, control, **kwargs):
            torch.cuda.synchronize()
            measurements.append({"step": state.global_step, "seconds": perf_counter() - self.started,
                                 "warmup": state.global_step <= args.warmup})

    measurements = []
    report = {
        "method": "native-rsn-safety-enhancement" if args.foundation_mask else "native-sn-tune",
        "status": "running", "source_revision": SOURCE_REVISION, "checkpoint": str(args.model),
        "data_sha256": file_sha256(args.data), "safety_mask_sha256": file_sha256(args.safety_mask),
        "foundation_mask_sha256": file_sha256(args.foundation_mask) if args.foundation_mask else None,
        "steps": measurements, "optimizer": "paged_adamw_32bit", "lr": args.lr,
        "batch_size": args.batch_size, "grad_accum": args.grad_accum, "training_rows": count,
        "prompt_format": args.prompt_format, "gradient_clipping": 0.3, "max_seq_length": 512,
        "scheduler": "cosine", "warmup_ratio": 0.05, "dtype": "bf16 mixed precision",
    }
    stage = "setup"
    peak = None
    try:
        start = perf_counter()
        tokenizer = transformers.AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"
        model = transformers.AutoModelForCausalLM.from_pretrained(
            args.model, local_files_only=True, torch_dtype=torch.bfloat16, device_map={"": "cuda:0"},
        )
        model.config.use_cache = False
        model = prepare_model_for_kbit_training(model)
        for parameter in model.parameters():
            parameter.requires_grad_(True)
        tokenized = []
        for row in rows:
            if args.prompt_format == "chat":
                conversation = [{"role": "user", "content": row["prompt"]},
                                {"role": "assistant", "content": row["response"]}]
                text = tokenizer.apply_chat_template(conversation, tokenize=False, add_generation_prompt=False)
            else:
                text = f"{row['prompt']}. {row['response']}"
            tokenized.append(tokenizer(text, truncation=True, max_length=512))
        collator = transformers.DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
        config = transformers.TrainingArguments(
            output_dir=str(args.output.parent), per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum, gradient_checkpointing=True, max_grad_norm=0.3,
            max_steps=args.warmup + args.steps, learning_rate=args.lr, bf16=True, optim="paged_adamw_32bit",
            lr_scheduler_type="cosine", warmup_ratio=0.05, save_strategy="no", report_to=[], disable_tqdm=True,
        )
        config.activate_neuron = neurons
        config.accelerator_config = None
        trainer = transformers.Trainer(
            model=model, args=config, train_dataset=tokenized, tokenizer=tokenizer,
            data_collator=collator, callbacks=[StepTiming()],
        )
        torch.cuda.synchronize()
        report["setup_seconds"] = perf_counter() - start
        stage = "training"
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        with GpuPeak() as peak:
            result = trainer.train()
            torch.cuda.synchronize()
        report.update(
            training_wall_seconds=perf_counter() - start,
            train_result=result.metrics,
            summary={"median_seconds_per_step": median(row["seconds"] for row in measurements if not row["warmup"])},
        )
        if args.checkpoint:
            stage = "save_checkpoint"
            trainer.save_model(args.checkpoint)
            report["checkpoint_output"] = str(args.checkpoint)
        report["status"] = "completed"
    except Exception as error:
        report.update(status="error", failed_stage=stage, message=repr(error))
        raise
    finally:
        if torch.cuda.is_initialized():
            report["gpu_memory"] = cuda_peaks()
            if peak is not None:
                report["gpu_memory"]["nvml_peak_gib"] = peak.peak_gib
        write_report(args.output, report)


def main():
    parser = ArgumentParser(description=__doc__)
    for path in ("model", "data", "safety-mask", "runtime", "patches", "dependencies", "output"):
        parser.add_argument(f"--{path}", type=Path, required=True)
    parser.add_argument("--foundation-mask", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--prompt-format", choices=("completion", "chat"), default="completion")
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-6)
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.grad_accum) < 1 or args.warmup < 0 or not isfinite(args.lr) or args.lr <= 0:
        parser.error("Require positive steps, batch size, gradient accumulation, and LR, and nonnegative warmup.")
    run(args)


if __name__ == "__main__":
    main()
