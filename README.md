# EB-Gen: Energy-Based Generative Replay for Continual Learning

Minimal reproducibility code for the EB-Gen experiments. The repository contains
the two experiment entry points, a shared `lib/` package, and one JSON config per
reported experiment.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# optional: wandb, ray, visualization
pip install -r requirements-optional.txt
```

Run everything from the repository root so that `lib` resolves to the local
package. If an old editable install of this project exists (for example
`ep-continual-learning` pointing at another checkout), remove it first:

```bash
pip uninstall -y ep-continual-learning
```

## Data and pretrained weights

- Datasets are read from `data/` in the repository root (see `DATA_PATH` in
  `lib/data/vars.py`). MNIST and CIFAR-10 are downloaded automatically by
  torchvision/avalanche if missing.
- CIFAR-10 experiments use a pretrained ResNet-18 feature extractor. Weights are
  cached under `models/` in the repository root (see `lib/feature_extraction.py`).

## Quick start

Resolve a config without training:

```bash
python run.py --config etc/smoke_mnist.json --dry-run
```

Run a tiny end-to-end smoke test (1% of split-MNIST, 16 hidden units):

```bash
python run.py --config etc/smoke_mnist.json --seed 0 --output runs/smoke
```

## Reproducing the experiments

All experiments use the same entry point:

```bash
python run.py --config <config> --seed <seed> --output <run-dir>
```

| Experiment | Config | Command |
| --- | --- | --- |
| Offline / joint MNIST (teacher) | `etc/joint_mnist.json` | `python run.py --config etc/joint_mnist.json --seed 0 --output runs/teacher_mnist` |
| Offline / joint CIFAR-10 (teacher) | `etc/joint_cifar10.json` | `python run.py --config etc/joint_cifar10.json --seed 0 --output runs/teacher_cifar10` |
| Split MNIST, fine-tuning | `etc/split_mnist_ft.json` | `python run.py --config etc/split_mnist_ft.json --seed 0 --output runs/mnist_ft_s0` |
| Split MNIST, experience replay | `etc/split_mnist_er.json` | `python run.py --config etc/split_mnist_er.json --seed 0 --output runs/mnist_er_s0` |
| Split MNIST, generative replay | `etc/split_mnist_gen.json` | `python run.py --config etc/split_mnist_gen.json --seed 0 --output runs/mnist_gen_s0` |
| Split MNIST, EB-Gen | `etc/split_mnist_eb-gen.json` | `python run.py --config etc/split_mnist_eb-gen.json --seed 0 --output runs/mnist_ebgen_s0` |
| Split CIFAR-10, fine-tuning | `etc/split_cifar10_ft.json` | `python run.py --config etc/split_cifar10_ft.json --seed 0 --output runs/cifar10_ft_s0` |
| Split CIFAR-10, experience replay | `etc/split_cifar10_er.json` | `python run.py --config etc/split_cifar10_er.json --seed 0 --output runs/cifar10_er_s0` |
| Split CIFAR-10, generative replay | `etc/split_cifar10_gen.json` | `python run.py --config etc/split_cifar10_gen.json --seed 0 --output runs/cifar10_gen_s0` |
| Split CIFAR-10, EB-Gen | `etc/split_cifar10_eb-gen.json` | `python run.py --config etc/split_cifar10_eb-gen.json --seed 0 --output runs/cifar10_ebgen_s0` |

The self-knowledge distillation entry point is available via
`etc/offline_hybrid_*.json` and `--restore <teacher-run-dir>`, but it is not part
of the validated smoke path yet.

## Outputs

Each run writes to the directory passed with `--output`:

```
<run-dir>/
  resolved_config.json   # fully resolved config (defaults + overrides)
  configs/               # per-component configs saved by the experiment
  metrics.jsonl          # one JSON object per logged metric
  stdout.log             # captured stdout
  _task*/                # model checkpoints (when save_model is set)
```

`metrics.jsonl` is written by the local logger and does not require wandb.
Pass `--wandb` to additionally log to Weights & Biases.

## Configs

- `etc/*.json` are the source of truth. `run.py` rejects unknown keys, so a typo
  or a stale parameter fails loudly instead of being silently ignored.
- `dimensions` must be a list, e.g. `[125]` for MNIST and `[512]` for CIFAR-10.
- `save_at` controls checkpoint granularity (`x_times_every_ep`, `every_x_batch`,
  `epoch_end`, `task_end`). The offline configs use `task_end`, which produces a
  stable `_task0` checkpoint directory.
- `seed` defaults to `0`; pass `--seed` to override it.

## Determinism

`run.py` seeds Python, NumPy and PyTorch (including CUDA) from `--seed`. Exact
bitwise reproducibility is not guaranteed on GPU because cuDNN/cuBLAS kernels
can be non-deterministic; use the same hardware and software versions for the
closest match.

## Repository layout

```
run.py                              # single config-driven entry point
eqprop_continual_learning.py        # continual-learning / offline experiments
eqprop_self_knowledge_distillation.py  # self-knowledge distillation
lib/                                # shared models, trainer, metrics, data
etc/                                # one JSON config per experiment
tests/test_smoke.py                 # config-resolution smoke tests
```

## Notes

- The `GEN` configs use the EBM itself as the generator (the current
  `GEN_REPLAY` branch). The separate-generator keys from older sweeps
  (`g_fc_lay`, `g_z_dim`, `gen_loss`, ...) were removed because the current code
  does not consume them.
- `paper_prep/` is excluded from the reproducibility tree via `.gitignore`.
