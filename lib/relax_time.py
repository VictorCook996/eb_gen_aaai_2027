"""Relaxation-time records shared by trainers, the strategy and metrics.

A relaxation time is the number of model steps a phase needed to reach
equilibrium. Trainers report the phases they ran; the strategy accumulates them
(generation runs outside train_batch) and metrics consume them once per batch.
"""

from __future__ import annotations

from dataclasses import dataclass

PHASES = ("forward", "free", "nudge", "gen")


@dataclass
class RelaxTimes:
    """Steps per phase. None means the phase was not recorded since the last take().

    forward: relaxation that produces the predictions (EqProp's free phase, Implicit's only phase)
    free: EqProp free phase; equal to forward for EqProp
    nudge: EqProp nudged (positive) phase
    gen: sampling relaxation from generate()
    """

    forward: int | None = None
    free: int | None = None
    nudge: int | None = None
    gen: int | None = None

    def record(self, phase: str, steps: int) -> None:
        if phase not in PHASES:
            raise ValueError(f"Unknown relaxation phase {phase!r}; expected one of {PHASES}")
        setattr(self, phase, steps)

    def merge(self, other: RelaxTimes) -> None:
        """Overwrite the phases recorded in other; leave the others untouched."""
        for phase, steps in other.recorded().items():
            setattr(self, phase, steps)

    def recorded(self) -> dict[str, int]:
        return {phase: getattr(self, phase) for phase in PHASES if getattr(self, phase) is not None}

    def take(self) -> dict[str, int]:
        """Return the recorded phases and clear them."""
        values = self.recorded()
        for phase in values:
            setattr(self, phase, None)
        return values
