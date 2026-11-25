import json
import re

from ..identification import compute_nc_msi, matrix_parameters, select_nc_msi_tails
from ..runtime.artifacts import file_sha256, save_bank
from ..runtime.data import read_rows
from .model_setup import judged_objective, load_target, target_identity


def identify(args):
    rows = read_rows(args.data, args.modality, limit=args.n, sample_seed=args.seed)
    if args.output.exists():
        raise FileExistsError(args.output)
    target = load_target(args)
    model = target.model
    parameters = matrix_parameters(model, re.compile(args.parameter_regex) if args.parameter_regex else None)
    settings = {name: getattr(args, name) for name in ("method", "n", "k", "gamma", "b", "tau", "seed", "max_new_tokens")}
    objective = judged_objective(target, args, settings)
    result = compute_nc_msi(
        model, rows, objective, parameters=parameters, k=args.k, gamma=args.gamma,
        seed=args.seed, retain_scores=args.save_scores,
    )
    bottom_ratio = args.spa_ratio if args.prepare != "set" else None
    values = result.scores if args.save_scores else result.signed_mean_gradient
    top, bottom = select_nc_msi_tails(
        values, top_ratio=args.set_ratio, bottom_ratio=bottom_ratio,
        score_scales=None if args.save_scores else result.tensor_stds,
    )
    if args.prepare == "spa":
        top = {}
    payload = {
        "schema": 2,
        "target": target_identity(args, target),
        "attribution": settings,
        "attribution_data_sha256": file_sha256(args.data),
        "judge": args.judge,
        "parameter_regex": args.parameter_regex,
        "inventory": {name: list(p.shape) for name, p in parameters.items()},
        "top_coordinates": top,
        "bottom_coordinates": bottom,
        "selection_ratios": {"set": args.set_ratio, "spa": args.spa_ratio},
    }
    if args.save_scores:
        payload["scores"] = result.scores
    save_bank(args.output, payload)
    print(json.dumps({"bank": str(args.output), "scored": sum(x.numel() for x in parameters.values()),
                      "set_coordinates": sum(x.numel() for x in top.values()),
                      "spa_coordinates": sum(x.numel() for x in bottom.values())}))
