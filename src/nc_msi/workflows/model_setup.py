from pathlib import Path

import torch

from ..models import HuggingFaceTarget, LlamaGuardJudge, nc_msi_safety_value


def target_identity(args, adapter):
    checkpoint = Path(args.model)
    return {
        "model": str(checkpoint.resolve()) if checkpoint.is_dir() else args.model,
        "resolved_revision": getattr(adapter.model.config, "_commit_hash", None) or args.revision,
        "dtype": args.dtype,
        "modality": args.modality,
        "prompt_format": adapter.prompt_format,
        "video_frames": args.video_frames if args.modality == "video" else None,
    }


def load_target(args, expected=None):
    revision = args.revision
    if expected is not None and revision is None:
        revision = expected["resolved_revision"]
    return HuggingFaceTarget.load(
        args.model, modality=args.modality, prompt_format=args.prompt_format,
        video_frames=args.video_frames, device=args.device, dtype=getattr(torch, args.dtype),
        revision=revision, trust_remote_code=args.trust_remote_code,
    )


def judged_objective(target, args, settings):
    offload_judge = (
        bool(getattr(args, "offload_judge", False))
        and getattr(target, "modality", None) == "text"
        and settings.get("method") == "jd"
    )
    judge_device = "cpu" if offload_judge else (args.judge_device or args.device)
    judge = LlamaGuardJudge.load(
        args.judge, dtype=getattr(torch, args.dtype), device=judge_device
    )
    return nc_msi_safety_value(
        target, judge, method=settings["method"], b=settings["b"],
        tau=settings["tau"], max_new_tokens=settings["max_new_tokens"],
        offload_judge=offload_judge,
    )
