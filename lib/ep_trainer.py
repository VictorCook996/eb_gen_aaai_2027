"""Equilibrium propagation with phase-aware, opt-in measurement callbacks.

This module deliberately does not import concrete models, global configuration,
Avalanche, or logging backends. See lib/README.md for usage and hook ordering.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sized
from dataclasses import dataclass, field
import math
from typing import TYPE_CHECKING, Any

import torch

from lib.flags_dataclass import EnergyElem
from lib.relax_time import RelaxTimes
from lib.trainer_callbacks import (
    ClassificationMetrics, LoggerCallback, ReconstructionMetrics, TrainerCallback,
    scalars as _scalars,
)

if TYPE_CHECKING:
    from lib.ebm_template import IEnergyBasedModel


__all__ = [
    "EqPropTrainer", "EqPropCallback", "EqPropState", "PhaseResult", "BatchResult",
    "EqPropMetrics", "EnergyMetrics", "ClassificationMetrics", "ReconstructionMetrics",
    "GradientMetrics", "LoggerCallback",
]


def _snapshot(value: Any) -> Any:
    """Copy states without keeping storage aliases or autograd graphs."""
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, (list, tuple)):
        return type(value)(_snapshot(item) for item in value)
    if isinstance(value, dict):
        return {key: _snapshot(item) for key, item in value.items()}
    return value


@dataclass
class PhaseResult:
    name: str
    output: torch.Tensor
    energy_diff: torch.Tensor | float
    relax_time: int
    gradients: tuple[torch.Tensor, ...]
    output_beta: float
    input_beta: float
    measurements: dict[str, Any] = field(default_factory=dict)


@dataclass
class BatchResult:
    x_batch: torch.Tensor
    y_batch: torch.Tensor | None
    phases: dict[str, PhaseResult] = field(default_factory=dict)
    gradients: tuple[torch.Tensor, ...] = ()
    beta_difference: float = 0.0
    metrics: dict[str, Any] = field(default_factory=dict)

    @property
    def output(self):
        """Predictions from the free equilibrium, before any weight update."""
        return self.phases["free"].output

    @property
    def batch_size(self):
        return self.x_batch.shape[0]

    @property
    def relax_times(self) -> RelaxTimes:
        free, positive = self.phases["free"].relax_time, self.phases["positive"].relax_time
        return RelaxTimes(forward=free, free=free, nudge=positive)

    def as_dict(self):
        """Adapt to the dictionary consumed by the legacy Avalanche plugins."""
        free, positive = self.phases["free"], self.phases["positive"]
        negative = self.phases.get("negative")
        return {
            "free_E_diff": free.energy_diff,
            "neg_E_diff": negative.energy_diff if negative else None,
            "pos_E_diff": positive.energy_diff,

            "free_relax_time": free.relax_time,
            "nudged_relax_time": positive.relax_time,
            "output": self.output,
            "true": self.y_batch,
            **self.metrics,
        }


@dataclass
class EqPropState:
    epoch: int = 0
    batch_idx: int = 0
    global_step: int = 0
    num_batches: int | None = None
    result: BatchResult | None = None
    phase: PhaseResult | None = None
    epoch_metrics: dict[str, float] = field(default_factory=dict)


class EqPropCallback(TrainerCallback):
    """Observers run in registration order; default metrics run before users.

    Phase hooks see the current equilibrium and pre-update parameters. Treat the
    model and algorithm-owned result fields as read-only; put custom observations
    in phase.measurements or result.metrics. Do not retain live state views.
    """

    def on_phase_end(self, trainer: EqPropTrainer, phase: PhaseResult):
        pass


class EnergyMetrics(EqPropCallback):
    @torch.no_grad()
    def on_phase_end(self, trainer, phase):
        # Cached-energy models only honor a new component flag on refresh. Read
        # total energy last so subsequent observers see the normal phase cache.
        for name, flag in (("output_energy", EnergyElem.OUTCOST), ("param_energy", EnergyElem.PARAM),
                           ("energy", trainer.e_flag)):
            phase.measurements[name] = _snapshot(trainer.model.get_E(
                return_components=False, batched=False, e_flag=flag, update=True,
            ))

    @torch.no_grad()
    def on_batch_end(self, trainer, result):
        free, positive = result.phases["free"], result.phases["positive"]
        negative = result.phases.get("negative", free)
        pos, neg = positive.measurements, negative.measurements
        result.metrics.update({
            "free_E": free.measurements["energy"], "pos_E": pos["energy"], "neg_E": neg["energy"],
            "pos_output_E": pos["output_energy"], "neg_output_E": neg["output_energy"],
            "loss": ((pos["energy"] - neg["energy"]) / result.beta_difference).mean().item(),
            "true_loss": ((pos["param_energy"] - neg["param_energy"]) / result.beta_difference).mean().item(),
        })


class GradientMetrics(EqPropCallback):
    @torch.no_grad()
    def on_batch_end(self, trainer, result):
        def mean_square(gradients):
            return torch.stack([gradient.square().mean() for gradient in gradients]).mean().item()

        free, positive = result.phases["free"], result.phases["positive"]
        negative = result.phases.get("negative", free)
        result.metrics.update({
            # Preserve the legacy statistic: the unscaled contrast, not the EP gradient.
            "avg_w_grad": mean_square([p - n for p, n in zip(positive.gradients, negative.gradients)]),
            "avg_neg_grad": mean_square(negative.gradients) if "negative" in result.phases else None,
            "avg_pos_grad": mean_square(positive.gradients),
            "avg_free_grad": mean_square(free.gradients),
        })


class EqPropMetrics(EqPropCallback):
    """Default measurements, including all legacy train_batch dictionary keys."""

    def __init__(self):
        self.callbacks = (EnergyMetrics(), ClassificationMetrics(), ReconstructionMetrics(), GradientMetrics())

    def on_phase_end(self, trainer, phase):
        for callback in self.callbacks:
            callback.on_phase_end(trainer, phase)

    def on_batch_end(self, trainer, result):
        for callback in self.callbacks:
            callback.on_batch_end(trainer, result)


class EqPropTrainer:
    """Train compatible EBMs using one-sided or symmetric equilibrium propagation.

    train_batch returns a BatchResult; fit is an optional standalone epoch loop.
    Set metrics=False to replace the default measurements with selected callbacks.
    Dynamics overrides are merged with model.dynamics afresh for every phase.
    The model is never moved: device controls batch transfer only. Relaxation and
    weight derivatives need autograd, even when the outer caller uses no_grad.
    """

    def __init__(self, model: IEnergyBasedModel, w_optimizer: torch.optim.Optimizer,
                dynamics: dict | None = None, *, device=None, train_input: bool = False,
                train_output: bool = True, clamp: str = "hard", damage_func: Callable | None = None,
                e_flag: EnergyElem = EnergyElem.NEWFULL, reduced_bias: bool = False,
                neg_input_beta: bool = False, free_verbose: int = 0, infer_verbose: int = 0,
                scheduler=None, metrics: bool = True, callbacks: Iterable[EqPropCallback] | None = None):
        self.model = model
        self.w_optimizer = w_optimizer
        self.dynamics = dict(dynamics) if dynamics is not None else {}
        self.scheduler = scheduler
        self.device = torch.device(device) if device is not None else None
        self.callbacks = ([EqPropMetrics()] if metrics else []) + list(callbacks or ())
        self.damage_func = damage_func if damage_func is not None else lambda x: x
        if clamp not in ("hard", "soft", "soft_joint", "init"):
            raise ValueError(f"Unsupported clamp: {clamp!r}")
        self.clamp, self.e_flag = clamp, e_flag
        self.reduced_bias, self.neg_input_beta = reduced_bias, neg_input_beta
        self.train_input, self.train_output = train_input, train_output
        self.free_verbose, self.infer_verbose = free_verbose, infer_verbose
        self.state = EqPropState()
        self.stop_training = False
        self._in_fit = False
        self._epochs_completed = 0

    def _emit(self, event, *args):
        for callback in self.callbacks:
            hook = getattr(callback, event, None)
            if hook is not None:
                hook(self, *args)

    def _device(self):
        if self.device is not None:
            return self.device
        parameter = next(iter(self.model.parameters()), None)
        return parameter.device if parameter is not None else None

    def _prepare_batch(self, x_batch, y_batch, damaged_input):
        if self.train_output and y_batch is None:
            raise ValueError("y_batch is required when train_output=True")
        device = self._device()
        x_batch = x_batch.detach().to(device=device)
        if y_batch is not None:
            y_batch = y_batch.detach().to(device=device)
        if hasattr(self.model, "prepare_batch"):
            x_batch, y_batch = self.model.prepare_batch(x_batch, y_batch)
        else:
            if x_batch.ndim > 2:
                x_batch = x_batch.reshape(-1, self.model.get_input_dim())
            if y_batch is not None and y_batch.ndim == 1:
                y_batch = torch.nn.functional.one_hot(y_batch, num_classes=self.model.get_output_dim()).float()
        if x_batch.shape[0] == 0:
            raise ValueError("Cannot train on an empty batch")
        if y_batch is not None and y_batch.shape[0] != x_batch.shape[0]:
            raise ValueError("Inputs and labels must have the same batch size")
        if damaged_input is None:
            damaged_input = self.damage_func(x_batch.clone())
        else:
            damaged_input = damaged_input.detach().to(device=x_batch.device)
            if damaged_input.shape != x_batch.shape:
                if damaged_input.shape[0] != x_batch.shape[0] or damaged_input.numel() != x_batch.numel():
                    raise ValueError("damaged_input must match the prepared input shape")
                damaged_input = damaged_input.reshape_as(x_batch)
        if damaged_input.shape != x_batch.shape:
            raise ValueError("damage_func must preserve the prepared input shape")
        return x_batch.detach(), y_batch.detach() if y_batch is not None else None, damaged_input.detach()

    def _betas(self):
        original_output, original_input = self.model.get_output_beta(), self.model.get_in_beta()
        output = float(original_output) if original_output is not None else 0.0
        input_ = float(original_input) if original_input is not None else 0.0
        if not math.isfinite(output) or not math.isfinite(input_):
            raise ValueError("Nudging betas must be finite")
        output = abs(output) if self.train_output else output
        input_ = abs(input_) if self.train_input or self.clamp == "soft_joint" else input_
        if self.train_output and output != 0:
            difference = output * (2 if self.reduced_bias else 1)
        elif (self.train_input or self.clamp == "soft_joint") and input_ != 0:
            if self.reduced_bias and not self.neg_input_beta:
                raise ValueError("Input-only symmetric EP requires neg_input_beta=True")
            difference = input_ * (2 if self.reduced_bias else 1)
        else:
            raise ValueError("EP needs at least one active, nonzero nudging beta")
        if not math.isfinite(difference) or difference == 0:
            raise ValueError("The EP beta difference must be finite and nonzero")
        return original_output, original_input, output, input_, difference

    def _run_phase(self, name):
        dynamics = {**getattr(self.model, "dynamics", {}), **self.dynamics}
        if name != "free":
            dynamics["n_relax"] = self.model.nudge_n_relax
        output, energy_diff = self.model(None, "dE", dynamics=dynamics, e_flag=self.e_flag,
                                         verbose=self.free_verbose if name == "free" else self.infer_verbose)
        phase = PhaseResult(
            name=name, output=_snapshot(output), energy_diff=_snapshot(energy_diff),
            relax_time=self.model.relax_time, gradients=tuple(_snapshot(self.model.w_get_gradients())),
            output_beta=self.model.get_output_beta(), input_beta=self.model.get_in_beta(),
        )
        result = self.state.result
        assert result is not None, "Relaxation requires an active batch"
        result.phases[name] = phase
        self.state.phase = phase
        self._emit("on_phase_end", phase)
        return phase

    @torch.enable_grad()
    def train_batch(self, x_batch: torch.Tensor, y_batch: torch.Tensor | None = None,
                    *, damaged_input: torch.Tensor | None = None) -> BatchResult:
        x_batch, y_batch, input_ = self._prepare_batch(x_batch, y_batch, damaged_input)
        original_output, original_input, output_beta, input_beta, difference = self._betas()
        result = BatchResult(x_batch, y_batch, beta_difference=difference)
        self.state.result, self.state.phase = result, None
        if not self._in_fit:
            self.state.batch_idx = self.state.global_step
        try:
            self._emit("on_batch_start", result)
            self.model.train()
            self.model.reset_state()
            self.model.set_input_target(None)
            self.model.set_output_target(None)
            self.model.set_output_beta(output_beta)
            self.model.set_input_beta(input_beta)
            if self.clamp == "soft_joint":
                self.model.set_input(torch.full_like(input_, float("nan")), clamp="hard")
            else:
                self.model.set_input(input_, clamp=self.clamp)
            free = self._run_phase("free")
            saved_state = saved_input = None
            if self.reduced_bias:
                saved_state = _snapshot(self.model.get_state())
                saved_input = _snapshot(self.model.get_input_state())
            if self.train_input or self.clamp == "soft_joint":
                self.model.set_input_target(x_batch)
            if self.train_output:
                self.model.set_output_target(y_batch)
            positive = self._run_phase("positive")
            negative = free
            if self.reduced_bias:
                assert saved_state is not None and saved_input is not None, "Missing free equilibrium snapshot"
                self.model.set_state(saved_state)
                self.model.reset_input_state(saved_input)
                self.model.set_output_beta(-output_beta if self.train_output else output_beta)
                if self.neg_input_beta:
                    self.model.set_input_beta(-input_beta)
                negative = self._run_phase("negative")
            if not positive.gradients or len(positive.gradients) != len(negative.gradients):
                raise ValueError("EP phases must return matching, nonempty parameter gradients")
            result.gradients = tuple((p - n) / difference for p, n in zip(positive.gradients, negative.gradients))
            self._emit("on_before_optimizer_step", result)
            self.model.w_optimize(result.gradients, self.w_optimizer)
            self.state.global_step += 1
            self._emit("on_after_optimizer_step", result)
        finally:
            self.model.set_output_beta(original_output)
            self.model.set_input_beta(original_input)
        self._emit("on_batch_end", result)
        return result

    def fit(self, train_loader: Iterable, nb_epochs: int = 1) -> list[dict[str, float]]:
        """Return scalar epoch summaries, never a history of state/gradient tensors.

        Epoch and global-step counters persist across calls. stop_training is reset
        at fit start and honored at batch boundaries; incomplete epochs do not step
        the scheduler. Relaxation times are batch means; other scalars are weighted
        by the number of examples. Nonfinite/nonscalar metrics are not aggregated.
        """
        if nb_epochs < 0:
            raise ValueError("nb_epochs must be nonnegative")
        if self._in_fit:
            raise RuntimeError("fit cannot be called recursively")
        self.state.num_batches = None
        if isinstance(train_loader, Sized):
            try:
                self.state.num_batches = len(train_loader)
            except TypeError:
                # DataLoader defines __len__ even for unsized IterableDatasets.
                pass
        self.stop_training, self._in_fit = False, True
        history = []
        try:
            self._emit("on_fit_start")
            for _ in range(nb_epochs):
                if self.stop_training:
                    break
                self.state.epoch = self._epochs_completed
                self.state.epoch_metrics = {}
                self.state.result, self.state.phase = None, None
                self._emit("on_epoch_start")
                sums, weights = {}, {}
                count = 0
                iterator = iter(train_loader)
                # Check the stop flag before next(): streams must not lose an
                # untrained batch when an observer requests early stopping.
                while not self.stop_training:
                    try:
                        batch = next(iterator)
                    except StopIteration:
                        break
                    self.state.batch_idx = count
                    if isinstance(batch, torch.Tensor):
                        x_batch, y_batch = batch, None
                    else:
                        x_batch, *remaining = batch
                        y_batch = remaining[0] if remaining else None
                    result = self.train_batch(x_batch, y_batch)
                    values = _scalars(result.metrics)
                    values.update(free_relax_time=result.phases["free"].relax_time,
                                  nudged_relax_time=result.phases["positive"].relax_time)
                    for key, value in values.items():
                        weight = 1 if key in ("free_relax_time", "nudged_relax_time") else result.batch_size
                        sums[key] = sums.get(key, 0.0) + value * weight
                        weights[key] = weights.get(key, 0) + weight
                    count += 1
                if count == 0:
                    if self.stop_training:
                        break
                    raise ValueError("train_loader yielded no batches")
                self.state.epoch_metrics = {key: value / weights[key] for key, value in sums.items()}
                completed = not self.stop_training or count == self.state.num_batches
                if completed and self.scheduler is not None:
                    self.scheduler.step()
                self._emit("on_epoch_end")
                history.append(dict(self.state.epoch_metrics))
                self._epochs_completed += 1
            self._emit("on_fit_end")
        finally:
            self._in_fit = False
        return history
