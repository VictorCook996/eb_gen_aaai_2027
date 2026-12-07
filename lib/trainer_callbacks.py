"""Callbacks shared by the equilibrium-propagation and implicit trainers.

These observers depend only on the common trainer surface: ``trainer.state``,
``trainer.model``, ``trainer.train_output``, and a batch result exposing
``metrics``, ``output``, ``y_batch``, and ``x_batch``. Phase-aware EP metrics
remain in :mod:`lib.ep_trainer`.
"""

from __future__ import annotations

from collections.abc import Callable
import math
from numbers import Real

import torch


__all__ = [
    "TrainerCallback", "LoggerCallback", "ClassificationMetrics",
    "ReconstructionMetrics", "scalars",
]


class TrainerCallback:
    """Base observer contract shared by all trainers.

    Hooks run in registration order. Treat the trainer, model, and
    algorithm-owned result fields as read-only; put observations in
    ``result.metrics`` and detach any tensors you retain.
    """

    def on_fit_start(self, trainer):
        pass

    def on_fit_end(self, trainer):
        pass

    def on_epoch_start(self, trainer):
        pass

    def on_epoch_end(self, trainer):
        pass

    def on_batch_start(self, trainer, result):
        pass

    def on_before_optimizer_step(self, trainer, result):
        pass

    def on_after_optimizer_step(self, trainer, result):
        pass

    def on_batch_end(self, trainer, result):
        pass


class ClassificationMetrics(TrainerCallback):
    """Record batch accuracy from the pre-update prediction.

    EP measures the free phase; trainers without phases measure at batch end.
    """

    @torch.no_grad()
    def on_phase_end(self, trainer, phase):
        if phase.name == "free":
            self._record(trainer, phase.output, trainer.state.result)

    @torch.no_grad()
    def on_batch_end(self, trainer, result):
        if not hasattr(result, "phases"):
            self._record(trainer, result.output, result)

    @staticmethod
    def _record(trainer, output, result):
        assert result is not None, "Classification measurements require an active batch"
        accuracy = None
        if trainer.train_output and result.y_batch is not None:
            labels = result.y_batch.argmax(dim=1) if result.y_batch.ndim > 1 else result.y_batch
            accuracy = output.argmax(dim=1).eq(labels).float().mean()
        result.metrics["batch_acc"] = accuracy


class ReconstructionMetrics(TrainerCallback):
    """Record the free-equilibrium input reconstruction error.

    EP measures the free phase, before nudging changes the input state;
    trainers without phases measure at batch end.
    """

    @torch.no_grad()
    def on_phase_end(self, trainer, phase):
        if phase.name == "free":
            self._record(trainer, trainer.state.result)

    @torch.no_grad()
    def on_batch_end(self, trainer, result):
        if not hasattr(result, "phases"):
            self._record(trainer, result)

    @staticmethod
    def _record(trainer, result):
        assert result is not None, "Reconstruction measurements require an active batch"
        model = trainer.model
        if hasattr(model, "get_nb_free_input"):
            count = model.get_nb_free_input()
        else:
            count = torch.isnan(model.get_input_mask()).sum().item()
        error = model.get_input_state().flatten(1) - result.x_batch.flatten(1)
        result.metrics["input_error"] = error.square().sum().item() / max(count, 1)


class LoggerCallback(TrainerCallback):
    """Send scalar measurements to a callable, e.g. logger.dict_ or wandb.log."""

    def __init__(self, log: Callable[[dict], None], every_n_batches: int = 1):
        if every_n_batches < 1:
            raise ValueError("every_n_batches must be positive")
        self.log = log
        self.every_n_batches = every_n_batches

    def on_batch_end(self, trainer, result):
        if trainer.state.global_step % self.every_n_batches == 0:
            values = scalars(result.metrics)
            phases = getattr(result, "phases", None)
            if phases:
                values.update(free_relax_time=phases["free"].relax_time,
                              nudged_relax_time=phases["positive"].relax_time)
            self.log({"step": trainer.state.global_step, **{f"train/{k}": v for k, v in values.items()}})

    def on_epoch_end(self, trainer):
        self.log({"epoch": trainer.state.epoch, **{f"epoch/{k}": v for k, v in trainer.state.epoch_metrics.items()}})


def scalars(metrics):
    values = {}
    for key, value in metrics.items():
        if isinstance(value, torch.Tensor):
            if value.numel() != 1:
                continue
            value = value.detach().item()
        if isinstance(value, Real) and math.isfinite(value):
            values[key] = float(value)
    return values
