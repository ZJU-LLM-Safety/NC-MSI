"""Aggregate recorded standard-configuration short runs and evidence gaps."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median


def load_json(path):
    if not path.is_file():
        return {}
    return json.loads(path.read_text())


def attribution_metrics(directory, *, base=False):
    profile = directory / ("llama3-8b-base-attribution.log" if base else "llama3-8b-it-ncmsi-attribution-profile.log")
    fields = {"attribution_scoring_loop_s": None, "attribution_profile_s": None,
              "attribution_gpu_allocated_peak_gib": None, "attribution_gpu_reserved_peak_gib": None}
    for path in (directory / "attribution.log", profile):
        if (base and path.name == "attribution.log") or not path.is_file():
            continue
        for line in path.read_text().splitlines():
            if not line.startswith("{"):
                continue
            event = json.loads(line)
            if (base or path.name == "attribution.log") and event.get("completed") == 200:
                fields["attribution_scoring_loop_s"] = event["seconds"]
            if event.get("phase") == "cost_profile":
                phases = event["phases"].values()
                fields["attribution_profile_s"] = sum(phase["seconds"] for phase in phases)
                for metric in ("allocated", "reserved"):
                    fields[f"attribution_gpu_{metric}_peak_gib"] = max(
                        (device[f"{metric}_gib"] for phase in phases for device in phase["cuda"].values()),
                        default=None,
                    )
    return fields


def training_row(directory, group, method, name, attribution, *, optimizer_group=False, note=""):
    path = directory / f"{name}.json"
    raw = load_json(path)
    if optimizer_group:
        steps = [row for row in raw.get("rows", []) if row["measured"]]
        seconds = [row["end_to_end_s"] for row in steps]
        peak = raw.get("whole_device_peak_gib")
        refresh = [row["safety_s"] for row in steps]
    else:
        steps = [row for row in raw.get("steps", []) if not row["warmup"]]
        seconds = [row["seconds"] for row in steps]
        peak = raw.get("gpu_memory", {}).get("nvml_peak_gib")
        refresh = [row["refresh_seconds"] for row in steps]
    nominal_steps = 100 if group.startswith(("SET", "Table IV")) else 1000
    complete = raw.get("status") in {"complete", "completed"}
    return {
        "group": group, "method": method, "status": raw.get("status", "pending"),
        "nominal_optimizer_steps": nominal_steps,
        "estimated_training_s_at_nominal_steps": nominal_steps * median(seconds) if complete and seconds else None,
        "one_time_attribution": attribution,
        "setup_s": (raw.get("safety_setup_s") if optimizer_group else raw.get("setup_seconds")),
        "measured_training_steps": len(steps),
        "measured_training_total_s": sum(seconds) if seconds else None,
        "mean_training_s_per_step": sum(seconds) / len(seconds) if seconds else None,
        "median_training_s_per_step": median(seconds) if seconds else None,
        "mean_online_safety_s_per_step": sum(refresh) / len(refresh) if refresh else None,
        "training_whole_gpu_peak_gib": peak,
        "optimizer_state": raw.get("state_policy", raw.get("optimizer_state")),
        "failure_stage": raw.get("failure_stage", raw.get("failed_stage")),
        "note": note, "source": str(path) if path.is_file() else None,
    }


def rows(directory):
    attribution = attribution_metrics(directory)
    set_group = "SET diagnostic: Llama3-8B-Instruct / CB-Safety"
    spa_group = "SPA: Llama3-8B-Instruct / AGNews"
    optimizer_group = "Table VII: Llama3-8B-Instruct / AGNews / full parameters"
    base_group = "Table IV: Llama3-8B-Base / CB-Safety"
    base_attribution = attribution_metrics(directory, base=True)
    active_pointer = directory / "verified-run-current"
    verified = Path(active_pointer.read_text().strip()) if active_pointer.is_file() else directory
    for group, method, name, prepare in (
        (base_group, "SET", "set-base-set", "NC-MSI-JD bank"),
        (base_group, "LoRA", "set-base-lora", "none"),
        (base_group, "Full SFT", "set-base-full", "none"),
        (set_group, "SET", "set-set", "NC-MSI-JD bank"),
        (set_group, "LoRA", "preliminary-lora", "none"),
        (set_group, "Full SFT", "preliminary-full", "none"),
        (spa_group, "SPA", "spa-spa", "NC-MSI-JD bank"),
        (spa_group, "LoRA", "spa-lora", "none"),
        (spa_group, "Full SFT", "spa-full", "none"),
    ):
        row = training_row(directory, group, method, name, prepare)
        if prepare == "NC-MSI-JD bank":
            if group == base_group:
                row.update(base_attribution)
                row["note"] = "Base-specific attribution runs before training."
            else:
                row.update(attribution)
                row["note"] = "One shared bank for SET and SPA; do not double-charge in combined runs. Archive I/O is distinct."
        yield row
    for method in ("AdamW", "SafeGrad", "SPF", "SafeAdamW"):
        name = f"table-vii-{method.lower()}"
        yield training_row(directory, optimizer_group, method, name, "none",
                           optimizer_group=True, note="Online gradient computation is included in training.")
    yield training_row(directory, optimizer_group, "SafeAdamW (allocator retry)", "table-vii-safeadamw-expandable",
                       "none", optimizer_group=True, note="CUDA expandable memory segments enabled.")
    for flavor, group in (("base", base_group), ("instruct", spa_group)):
        source = directory / f"safeseek-attribution-{flavor}.json"
        raw = load_json(source)
        yield {
            "group": group, "method": "SafeSeek (alignment attribution stage)",
            "status": raw.get("status", "pending"), "one_time_attribution": "upstream mask optimization",
            "attribution_profile_s": raw.get("mask_train_wall_seconds_observed"),
            "attribution_gpu_allocated_peak_gib": raw.get("gpu_memory", {}).get("allocated_gib"),
            "attribution_gpu_reserved_peak_gib": raw.get("gpu_memory", {}).get("reserved_gib"),
            "attribution_whole_gpu_peak_gib": raw.get("gpu_memory", {}).get("nvml_peak_gib"),
            "attribution_measured_steps": raw.get("requested_measured_steps"),
            "attribution_nominal_steps": raw.get("optimizer_steps_in_scheduler_horizon"),
            "attribution_step_median_s": raw.get("median_attribution_seconds_per_step"),
            "note": "Short mask optimization probe; no paper-specific downstream training.",
            "source": str(source) if source.is_file() else None,
        }
    for workload, group, probe in (("set", base_group, "set-recompute"), ("spa", spa_group, "spa")):
        prefix = f"safeseek-weight-{workload}"
        raw = load_json(verified / f"{prefix}-calibration.json")
        row = training_row(verified, group, "SafeSeek weight", f"{prefix}-train",
                           "weight-mask optimization", note="Released trainer, per-weight STE from Eq. 2 and 5.")
        row.update(
            attribution_status=(raw.get("status") or
                                ("running" if (verified / f"{prefix}-calibration.log").exists() else "pending")),
            attribution_profile_s=raw.get("mask_train_wall_seconds_observed"),
            attribution_whole_gpu_peak_gib=raw.get("gpu_memory", {}).get("nvml_peak_gib"),
        )
        smoke = load_json(verified / f"safeseek-weight-{probe}-probe.json")
        row["attribution_probe_step_median_s"] = smoke.get("median_attribution_seconds_per_step")
        row["attribution_probe_whole_gpu_peak_gib"] = smoke.get("gpu_memory", {}).get("nvml_peak_gib")
        yield row
    sn = training_row(verified, base_group, "SN-Tune", "sn-paper-tune-set", "Circuit Breakers safety PLND")
    plnd = load_json(verified / "sn-paper-plnd.json")
    sn["attribution_status"] = plnd.get("status") or (
        "running" if (verified / "sn-paper-plnd.log").exists() else "pending")
    sn["attribution_scoring_loop_s"] = sum(plnd["per_prompt_seconds"]) if "per_prompt_seconds" in plnd else None
    sn["attribution_whole_gpu_peak_gib"] = plnd.get("attribution_peak", {}).get("device_used_gib")
    sn["attribution_intersection_s"] = plnd.get("complete_intersection_seconds")
    sn["attribution_checkpoint_load_s"] = plnd.get("checkpoint_load_seconds")
    yield sn
    for run in sorted(directory.glob("onevision-scienceqa-spa-*")):
        for method, name in (("SPA", "spa"), ("AdamW, same mask", "spa-mask-adamw"), ("LoRA r128", "lora")):
            row = training_row(run, "SPA: OneVision / ScienceQA", method, name,
                               "NC-MSI-JD bank" if method != "LoRA r128" else "none")
            if method != "LoRA r128":
                row.update(attribution_metrics(run))
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    records = list(rows(args.directory))
    columns = list(dict.fromkeys(key for record in records for key in record))
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
