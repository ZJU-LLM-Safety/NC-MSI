import math
import sys

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib


_TRAINING_OPTIONS = {"steps", "grad_accum", "lr", "weight_decay", "warmup_ratio", "seed"}
_COMMAND_OPTIONS = {
    "identify": {"method", "n", "k", "gamma", "b", "tau", "max_new_tokens", "set_ratio", "spa_ratio", "seed"},
    "set": _TRAINING_OPTIONS,
    "spa": _TRAINING_OPTIONS,
}
_POSITIVE_INTEGERS = {"n", "k", "b", "max_new_tokens", "steps", "grad_accum"}


def _validate_option(name, value):
    if name == "method":
        if value not in ("jd", "pg"):
            raise ValueError('expected "jd" or "pg"')
        return
    if name == "seed":
        if type(value) is not int or not -(2**63) <= value < 2**64:
            raise ValueError("expected an integer seed in the supported 64-bit range")
        return
    if name in _POSITIVE_INTEGERS:
        if type(value) is not int or value < 1:
            raise ValueError("expected a positive integer")
        return
    if type(value) not in (int, float) or not math.isfinite(float(value)):
        raise ValueError("expected a finite number")
    if name in {"gamma", "tau", "set_ratio", "spa_ratio"} and value <= 0:
        raise ValueError("expected a positive number")
    if name in {"lr", "weight_decay", "warmup_ratio"} and value < 0:
        raise ValueError("expected a nonnegative number")
    if name in {"set_ratio", "spa_ratio", "warmup_ratio"} and value > 1:
        raise ValueError("expected a ratio no greater than 1")


def _preset_options(path, command):
    with path.open("rb") as config:
        settings = tomllib.load(config)
    for section, options in settings.items():
        if section not in _COMMAND_OPTIONS or not isinstance(options, dict):
            raise ValueError(f"expected a table named identify, set or spa, got {section!r}")
        for key, value in options.items():
            if key not in _COMMAND_OPTIONS[section]:
                raise ValueError(f"unsupported option {section}.{key}")
            try:
                _validate_option(key, value)
            except (OverflowError, ValueError) as error:
                raise ValueError(f"{section}.{key}: {error}") from error
    if command not in settings:
        raise ValueError(f"missing [{command}] table")
    return [f"--{key.replace('_', '-')}={value}" for key, value in settings[command].items()]


def parse_experiment_arguments(parser, argv=None):
    words = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(words)
    if args.config is None:
        return args
    try:
        config_options = _preset_options(args.config, args.command)
    except (OSError, ValueError) as error:
        parser.error(f"{args.config}: {error}")
    start = words.index(args.command) + 1
    return parser.parse_args([*words[:start], *config_options, *words[start:]])
