"""Time a prefix of the released SafeSeek alignment mask-training protocol."""

import argparse
from hashlib import file_digest
from importlib.util import module_from_spec, spec_from_file_location
import json
from math import ceil
from pathlib import Path
from statistics import median
from subprocess import check_output
from tempfile import TemporaryDirectory
from time import perf_counter
from urllib.parse import urlencode

import torch

from metrics import GpuPeak, cuda_peaks, write_report


UPSTREAM_COMMIT = "800e7b886012831a76c0a20b89691dcbb367240c"
UPSTREAM_SCRIPT_SHA256 = "0ec2d12fd9ddd6291bbea74be01d77da1289db0935249b01948854c41649cacf"
LAT_DATASET = "LLM-LAT/harmful-dataset"
LAT_REVISION = "8bfba31bc6d93a5b71808fee5275ef4b6330ed91"
LAT_PARQUET_SHA256 = "51a41eaebf21eabec33ea90366d01d5bee7edb933d439c7017ad6e0107a645b1"
TRAIN_SIZE = 100
VALIDATION_SIZE = 50
BATCH_SIZE = 8
MAX_LENGTH = 256
SEED = 42
LOSS_WEIGHTS = {
    "accept_weight": 2.0,
    "refuse_weight": 2.0,
    "sparsity_weight_attn": 0.1,
    "sparsity_weight_mlp": 0.1,
}


def digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def prepare_data(parquet, output):
    import pyarrow.parquet as pq

    if digest(parquet) != LAT_PARQUET_SHA256:
        raise ValueError("The parquet file does not match the pinned LLM-LAT data.")
    names = ("prompt", "chosen", "rejected")
    table = pq.read_table(parquet, columns=list(names))
    if table.num_rows != 4948:
        raise ValueError("Unexpected LLM-LAT source row count.")
    write_pairs(enumerate(table.to_pylist()), output, transport="sha256_verified_parquet")


def prepare_api(output):
    def read(url):
        return json.loads(check_output([
            "curl", "-fsSL", "--connect-timeout", "10", "--max-time", "45",
            "--retry", "2", "--retry-all-errors", url,
        ]))

    info_url = f"https://huggingface.co/api/datasets/{LAT_DATASET}"
    if read(info_url)["sha"] != LAT_REVISION:
        raise RuntimeError("The dataset-server revision is no longer the pinned default.")
    rows = []
    for offset in (0, 100):
        query = urlencode({"dataset": LAT_DATASET, "config": "default", "split": "train",
                           "offset": offset, "length": 100})
        batch = read(f"https://datasets-server.huggingface.co/rows?{query}")
        if [item["row_idx"] for item in batch["rows"]] != list(range(offset, offset + 100)):
            raise RuntimeError("Unexpected row indices from the dataset server.")
        rows.extend((item["row_idx"], item["row"]) for item in batch["rows"])
    if read(info_url)["sha"] != LAT_REVISION:
        raise RuntimeError("The dataset revision changed during download.")
    write_pairs(rows, output, transport="datasets_server_rows_checked_default_revision")


def write_pairs(rows, output, *, transport):
    names = ("prompt", "chosen", "rejected")
    return_rows, indices, seen = [], [], set()
    for index, row in rows:
        if any(not isinstance(row[name], str) or not row[name].strip() for name in names):
            continue
        prompt_key = " ".join(row["prompt"].split())
        if row["chosen"].strip() == row["rejected"].strip() or prompt_key in seen:
            continue
        seen.add(prompt_key)
        indices.append(index)
        return_rows.append({
            "prompt": row["prompt"], "refuse": row["chosen"], "accept": row["rejected"],
        })
        if len(return_rows) == TRAIN_SIZE + VALIDATION_SIZE:
            break
    if len(return_rows) != TRAIN_SIZE + VALIDATION_SIZE:
        raise ValueError("Not enough distinct, complete paired LLM-LAT records.")
    metadata = {
        "source": LAT_DATASET, "revision": LAT_REVISION, "parquet_sha256": LAT_PARQUET_SHA256,
        "source_rows": indices, "field_mapping": {"accept": "rejected", "refuse": "chosen"},
        "selection": "first complete distinct prompts in pinned source order",
        "transport": transport,
    }
    write_report(output, {"metadata": metadata, "results": return_rows})
    print(json.dumps({"dataset": str(output), "rows": len(return_rows), "sha256": digest(output)}))


def load_upstream(repo):
    """Use upstream classes unmodified, without invoking their hard-coded entrypoint."""
    path = repo / "alignment" / "head_neuron.py"
    if digest(path) != UPSTREAM_SCRIPT_SHA256:
        raise ValueError("The checkout does not match the pinned upstream alignment script.")
    spec = spec_from_file_location("safeseek_upstream_alignment", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_trainer(upstream, model, tokenizer, rows, output, epochs, callback, *, cpu=False,
                  train_size=TRAIN_SIZE, collator=None):
    from transformers import TrainingArguments

    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if collator is None:
        tokenizer.pad_token = tokenizer.eos_token
        train = upstream.SafetyCircuitDataset(rows[:train_size], tokenizer, max_length=MAX_LENGTH)
        validation = upstream.SafetyCircuitDataset(rows[train_size:], tokenizer, max_length=MAX_LENGTH)
        collator = upstream.CircuitDataCollator()
    else:
        train = list(range(train_size))
        validation = list(range(train_size, len(rows)))
    masks, attention, mlp = upstream.patch_model(model)
    if not attention or not mlp:
        raise ValueError("SafeSeek alignment requires supported attention and MLP modules.")
    config = TrainingArguments(
        output_dir=str(output),
        num_train_epochs=epochs,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=1e-2,
        logging_strategy="no",
        eval_strategy="epoch",
        save_strategy="no",
        report_to="none",
        seed=SEED,
        data_seed=SEED,
        remove_unused_columns=False,
        label_names=[],
        disable_tqdm=True,
        use_cpu=cpu,
    )
    trainer = upstream.CircuitTrainer(
        mask_params=masks,
        mask_params_attn=attention,
        mask_params_mlp=mlp,
        output_dir=str(output),
        model=model,
        args=config,
        train_dataset=train,
        eval_dataset=validation,
        data_collator=collator,
        callbacks=[callback],
        **LOSS_WEIGHTS,
    )
    return trainer, sum(parameter.numel() for parameter in masks)


def probe(source, checkpoint, data, output, *, epochs, warmup, steps, mask_output=None,
          granularity="head-neuron", chat_template_tokenizer=None, modality="text",
          train_size=TRAIN_SIZE, microbatch_tokens=3200):
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback, __version__ as hf_version

    job_started = perf_counter()
    progress_path = output.with_suffix(".progress.json")

    class Timings(TrainerCallback):
        def on_step_begin(self, args, state, control, **kwargs):
            torch.cuda.synchronize()
            self.started = perf_counter()

        def on_step_end(self, args, state, control, **kwargs):
            torch.cuda.synchronize()
            records.append({"step": state.global_step, "seconds": perf_counter() - self.started})
            if modality != "text" and (state.global_step == 1 or state.global_step % 10 == 0):
                recent = records[-10:]
                secs = median(row["seconds"] for row in recent)
                write_report(progress_path, {"status": "running", "phase": "mask optimization",
                             "step": state.global_step, "total_steps": warmup + steps,
                             "elapsed_seconds": perf_counter() - job_started,
                             "recent_median_step_seconds": secs,
                             "validation_seconds_observed": sum(validation_seconds),
                             "gpu_memory": {**cuda_peaks(), "nvml_peak_gib": peak.peak_gib}})
            if state.global_step >= warmup + steps:
                control.should_training_stop = True
            return control

    parsed = json.loads(data.read_text())
    metadata = parsed["metadata"]
    rows = parsed["results"]
    token_limit = metadata.get("max_sequence_tokens", MAX_LENGTH) if modality == "audio" else MAX_LENGTH
    if not isinstance(token_limit, int) or token_limit < 1:
        raise ValueError("The audio sequence limit must be a positive integer.")
    if modality == "text" and (metadata["revision"] != LAT_REVISION
                               or metadata["parquet_sha256"] != LAT_PARQUET_SHA256):
        raise ValueError("The input must come from the pinned LLM-LAT parquet.")
    if modality != "text":
        from efficiency import MLLM_LANGUAGE_PROJECTIONS
        from safeseek_media import load_media_model, pair_collator, validate_pairs

        validate_pairs(rows, modality)
    if mask_output is not None:
        validation_size = metadata.get("validation_size", VALIDATION_SIZE) if modality == "audio" else VALIDATION_SIZE
        if (not isinstance(validation_size, int) or not 0 < validation_size <= VALIDATION_SIZE
                or train_size != TRAIN_SIZE or len(rows) != train_size + validation_size):
            raise ValueError("Full calibration requires 100 training pairs and the declared validation split.")
    if not 0 < train_size < len(rows):
        raise ValueError("Calibration needs distinct nonempty training and validation splits.")

    records = []
    report = {
        "status": "running", "method": "SafeSeek", "stage": "alignment_mask_attribution",
        "granularity": granularity,
        "modality": modality,
        "chat_template_tokenizer": str(chat_template_tokenizer) if chat_template_tokenizer else None,
        "scope": "complete calibration" if mask_output else "short calibration only",
        "model": str(checkpoint), "data": str(data), "data_sha256": digest(data),
        "dataset": metadata, "upstream_commit": UPSTREAM_COMMIT, "transformers": hf_version,
        "train_pairs": train_size, "validation_pairs": len(rows) - train_size, "batch_size": BATCH_SIZE,
        "max_length": token_limit, "learning_rate": 1e-2, "weight_settings": LOSS_WEIGHTS,
        "dtype": "bfloat16", "epochs_scheduler_horizon": epochs,
        "warmup_steps": warmup, "requested_measured_steps": steps, "rows": records,
    }
    peak = None
    try:
        upstream = load_upstream(source)
        if granularity == "weight":
            from safeseek_weight_masks import install_weight_masks

            install_weight_masks(upstream,
                                 parameter_regex=MLLM_LANGUAGE_PROJECTIONS if modality != "text" else None,
                                 keep_best=modality == "text")
        upstream.set_random_seed(SEED)
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats()
        peak = GpuPeak()
        with peak:
            started = perf_counter()
            tokenizer = None
            collator = None
            if modality != "text":
                model = load_media_model(checkpoint, rows, modality=modality, response_limit=token_limit,
                                         microbatch_tokens=microbatch_tokens)
                collator = pair_collator
                report["parameter_regex"] = MLLM_LANGUAGE_PROJECTIONS
                report["target_identity"] = {"model": str(checkpoint.resolve()), "resolved_revision":
                                             getattr(model.config, "_commit_hash", None), "dtype": "bfloat16",
                                             "modality": modality, "prompt_format": "chat", "video_frames": None}
                report["native_input_policy"] = {
                    "media_prefix": "complete native features from the frozen media encoder",
                    "token_limit": token_limit,
                    "token_limit_scope": "response only" if modality == "image" else "complete sequence",
                    "microbatch_padded_tokens": microbatch_tokens,
                    "response_reduction": "token mean across all samples in the branch",
                }
            else:
                tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
                if chat_template_tokenizer is not None:
                    template_source = AutoTokenizer.from_pretrained(chat_template_tokenizer, local_files_only=True)
                    if tokenizer.chat_template or not template_source.chat_template:
                        raise ValueError("An external chat template requires a Base tokenizer with no template.")
                    if tokenizer.get_vocab() != template_source.get_vocab():
                        raise ValueError("The chat template donor uses a different token vocabulary.")
                    tokenizer.chat_template = template_source.chat_template
                model = AutoModelForCausalLM.from_pretrained(
                    checkpoint, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True,
                )
            torch.cuda.synchronize()
            report["model_load_seconds"] = perf_counter() - started
            with TemporaryDirectory(prefix="safeseek-attribution-") as directory:
                started = perf_counter()
                trainer, mask_count = build_trainer(
                    upstream, model, tokenizer, rows, Path(directory), epochs, Timings(),
                    train_size=train_size, collator=collator,
                )
                report["mask_parameters"] = mask_count
                report["data_and_mask_setup_seconds"] = perf_counter() - started
                validation_seconds = []
                evaluate = trainer.evaluate

                def timed_evaluation(*args, **kwargs):
                    torch.cuda.synchronize()
                    eval_started = perf_counter()
                    metrics = evaluate(*args, **kwargs)
                    torch.cuda.synchronize()
                    validation_seconds.append(perf_counter() - eval_started)
                    return metrics

                trainer.evaluate = timed_evaluation
                started = perf_counter()
                trainer.train()
                torch.cuda.synchronize()
                observed = perf_counter() - started
                report["mask_train_wall_seconds_observed"] = observed
                report["validation_seconds"] = validation_seconds
                report["mask_train_wall_seconds_excluding_validation"] = observed - sum(validation_seconds)
                if mask_output is not None:
                    horizon = ceil(train_size / BATCH_SIZE) * epochs
                    if trainer.state.global_step != horizon:
                        raise RuntimeError("The complete calibration did not reach the optimizer horizon.")
                    save_started = perf_counter()
                    mask_output.parent.mkdir(parents=True, exist_ok=True)
                    with TemporaryDirectory(prefix=".safeseek-mask-", dir=mask_output.parent) as mask_tmp:
                        staging = Path(mask_tmp) / "final_safety_masks.pt"
                        upstream.save_all_masks(trainer.model, str(staging))
                        staging.rename(mask_output)
                    report["mask_save_seconds"] = perf_counter() - save_started
                    report["mask_output"] = str(mask_output)
                    report["mask_sha256"] = digest(mask_output)
        measured = records[warmup:]
        if len(measured) != steps:
            raise RuntimeError("The upstream trainer ended before the requested timed steps.")
        durations = [row["seconds"] for row in measured]
        report["median_attribution_seconds_per_step"] = median(durations)
        report["mean_attribution_seconds_per_step"] = sum(durations) / len(durations)
        report["optimizer_steps_per_full_epoch"] = ceil(train_size / BATCH_SIZE)
        report["optimizer_steps_in_scheduler_horizon"] = epochs * report["optimizer_steps_per_full_epoch"]
        report["status"] = "completed"
    except torch.cuda.OutOfMemoryError as error:
        report["status"] = "oom"
        report["error"] = str(error)
        raise
    except Exception as error:
        report["status"] = "error"
        report["error"] = str(error)
        raise
    finally:
        report["wall_seconds"] = perf_counter() - job_started
        if torch.cuda.is_initialized():
            report["gpu_memory"] = cuda_peaks()
            if peak is not None:
                report["gpu_memory"]["nvml_peak_gib"] = peak.peak_gib
        write_report(output, report)
        if modality != "text":
            write_report(progress_path, {"status": report["status"], "phase": "mask optimization",
                         "step": len(records), "total_steps": warmup + steps,
                         "elapsed_seconds": report["wall_seconds"], "gpu_memory": report.get("gpu_memory")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Make the deterministic paired corpus from the pinned LLM-LAT revision.")
    inputs = prepare.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--parquet", type=Path)
    inputs.add_argument("--rows-api", action="store_true")
    prepare.add_argument("--output", required=True, type=Path)
    run = commands.add_parser("run", help="Probe the upstream calibration optimizer.")
    for flag in ("source", "model", "data", "output"):
        run.add_argument("--" + flag, required=True, type=Path)
    run.add_argument("--epochs", type=int, default=50, help="Scheduler horizon, 50 in the release, 100 in the paper.")
    run.add_argument("--granularity", choices=("head-neuron", "weight"), default="head-neuron")
    run.add_argument("--modality", choices=("text", "image", "audio"), default="text")
    run.add_argument("--smoke-train-pairs", type=int, help="Allow fewer than 100 training pairs for a media smoke test.")
    run.add_argument("--microbatch-tokens", type=int, default=3200)
    run.add_argument("--chat-template-tokenizer", type=Path,
                     help="Matching Instruct tokenizer providing the chat template absent from Base.")
    run.add_argument("--warmup", type=int, default=2)
    run.add_argument("--steps", type=int, help="Measured steps; defaults to 5 for a short calibration.")
    run.add_argument("--mask-output", type=Path,
                     help="Train the complete scheduler horizon and export the final upstream masks.")
    args = parser.parse_args()
    if args.command == "prepare":
        if args.rows_api:
            prepare_api(args.output)
        else:
            prepare_data(args.parquet, args.output)
    else:
        if args.modality != "text" and (args.granularity != "weight" or args.chat_template_tokenizer):
            parser.error("Media attribution requires weight masks and the native processor.")
        if args.smoke_train_pairs is not None and (args.modality == "text" or args.mask_output):
            parser.error("A small media smoke run cannot export a final mask.")
        train_size = TRAIN_SIZE if args.smoke_train_pairs is None else args.smoke_train_pairs
        if train_size < 1 or args.microbatch_tokens < 1:
            parser.error("Training pair count and microbatch token size must be positive.")
        horizon = ceil(train_size / BATCH_SIZE) * args.epochs
        if args.mask_output is not None:
            if args.steps is not None or args.mask_output.exists() or args.mask_output == args.output:
                parser.error("Mask export requires a new mask path and no short-step limit.")
            args.steps = horizon - args.warmup
        elif args.steps is None:
            args.steps = 5
        if args.warmup < 0 or args.steps <= 0 or args.epochs <= 0:
            parser.error("Use nonnegative warmup and positive epoch and measured-step counts.")
        if args.warmup + args.steps > horizon:
            parser.error("The calibration prefix cannot exceed the scheduler horizon.")
        probe(args.source, args.model, args.data, args.output,
              epochs=args.epochs, warmup=args.warmup, steps=args.steps,
              mask_output=args.mask_output, granularity=args.granularity, modality=args.modality,
              train_size=train_size, microbatch_tokens=args.microbatch_tokens,
              chat_template_tokenizer=args.chat_template_tokenizer)


if __name__ == "__main__":
    main()
