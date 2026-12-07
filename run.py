"""Single entry point for the EB-Gen reproducibility experiments.

Examples
--------
Continual learning (split MNIST, EB-Gen):
    python run.py --config etc/split_mnist_eb-gen.json --seed 0 --output runs/mnist_ebgen_s0

Offline / joint training (teacher):
    python run.py --config etc/joint_mnist.json --seed 0 --output runs/teacher_mnist

Self-knowledge distillation:
    python run.py --config etc/offline_hybrid_mnist.json \
        --restore runs/teacher_mnist --seed 0 --output runs/distill_mnist

Use ``--dry-run`` to resolve and print the full config without training.
"""

import argparse
import json
from dataclasses import fields

from lib.utils import set_seed


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return json.load(f)


def infer_mode(cfg: dict) -> str:
    if "mode" in cfg:
        return cfg["mode"]
    if "restore_dir" in cfg or "distil_epochs" in cfg:
        return "distill"
    return "cl"


def allowed_keys(classes) -> set[str]:
    keys = set()
    for cls in classes:
        keys.update(f.name for f in fields(cls))
    return keys


def validate_keys(cfg: dict, allowed: set[str], path: str) -> None:
    unknown = sorted(set(cfg) - allowed - {"_comment", "mode"})
    if unknown:
        raise ValueError(
            f"Unknown config key(s) in {path}: {unknown}. "
            "Add them to the appropriate config dataclass or remove them from the config."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run an EB-Gen experiment from a JSON config.")
    parser.add_argument("--config", required=True, help="Path to a JSON config file.")
    parser.add_argument(
        "--mode",
        choices=["cl", "offline", "distill"],
        default=None,
        help="Experiment mode. Inferred from the config when omitted.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed (default: 0).")
    parser.add_argument("--output", default=None, help="Output directory for configs, logs and checkpoints.")
    parser.add_argument("--restore", default=None, help="Teacher checkpoint directory (distillation only).")
    parser.add_argument("--quick", action="store_true", help="Run a short smoke-test configuration.")
    parser.add_argument("--wandb", action="store_true", help="Log to Weights & Biases.")
    parser.add_argument("--dry-run", action="store_true", help="Resolve and print the config without training.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    mode = args.mode or infer_mode(cfg)

    cfg["seed"] = args.seed
    if args.quick:
        cfg["quick_exec"] = True
    if args.wandb:
        cfg["wandb_log"] = True
    if args.restore is not None:
        cfg["restore_dir"] = args.restore
    if args.output is not None:
        cfg["save_model"] = args.output

    if mode == "distill":
        import eqprop_self_knowledge_distillation as exp

        allowed = allowed_keys([
            exp.WandBConfig,
            exp.RunConfig,
            exp.DatasetConfig,
            exp.TrainingConfig,
            exp.ExpCarvedEBMConfig,
            exp.InputRegenConfig,
            exp.LocalConfig,
        ])
    else:
        import eqprop_continual_learning as exp

        allowed = allowed_keys([
            exp.WandBConfig,
            exp.RunConfig,
            exp.DataStreamConfig,
            exp.EqPropConfig,
            exp.ExpCarvedEBMConfig,
            exp.ContinualLearnerConfig,
            exp.InputRegenConfig,
            exp.SDistConfig,
            exp.LocalConfig,
        ])

    validate_keys(cfg, allowed, args.config)
    set_seed(args.seed)

    print(f"Running mode={mode} config={args.config} seed={args.seed}")
    exp.run_from_dict(cfg, output_dir=args.output, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
