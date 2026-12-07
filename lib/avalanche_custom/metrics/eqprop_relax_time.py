import torch

from avalanche.evaluation import Metric, PluginMetric

from lib.logger import Logger
from lib.relax_time import PHASES

from lib.avalanche_custom.eqprop_strategy import EqPropStrategy


class EqPropRelaxTimeMetric(Metric[dict]):
    """
    Relaxation times collected per batch, keyed by phase (see lib.relax_time).
    """

    def __init__(self):
        self.reset()

    @torch.no_grad()
    def update(self, relax_times: dict) -> dict:
        """
        Append the relax times of the current batch.

        Args:
            relax_times: phase -> steps, as returned by RelaxTimes.take()

        Returns:
            The values recorded by this call.
        """
        for phase, steps in relax_times.items():
            self._values[phase].append(steps)
        return relax_times

    def result(self) -> dict:
        """
        Returns:
            Copies of the relax times recorded since the last reset, keyed by phase.
        """
        return {phase: list(values) for phase, values in self._values.items()}

    def reset(self) -> None:
        """
        Reset the metric to its initial state.
        """
        self._values = {phase: [] for phase in PHASES}


class EqPropRelaxTimePlugin(PluginMetric[dict]):
    """
    Plugin metric that integrates with Avalanche's training loop.
    This handles when and how the metric is computed and logged.
    """

    def __init__(self, update_every:int=1, logg:Logger=None, save_epoch_avg:bool=False):
        """
        Initialize the plugin metric.

        Args:
            update_every: log every N training iterations
            logg: Logger instance; a default one is created if None
            save_epoch_avg: reserved for logging epoch averages
        """

        self._eptt = EqPropRelaxTimeMetric()

        self.update_every = update_every
        self.batch_index = 0
        if logg is None:
            logg = Logger()
        self.logg = logg
        self.save_epoch_avg = save_epoch_avg

        super().__init__()


    def after_training_iteration(self, strategy:EqPropStrategy):
        # Consume every iteration so generation times are recorded exactly once,
        # independent of how often they are logged.
        recorded = self._eptt.update(strategy.relax_times.take())
        if strategy.clock.train_exp_iterations % max(self.update_every,1) == 0 and recorded:
            self.logg.dict_({f"internals/training/{phase}_relax_time": steps
                             for phase, steps in recorded.items()}, commit=False)

        self.batch_index += 1

    def after_training_epoch(self, strategy: EqPropStrategy, **kwargs):
        ep_relax_times = self._eptt.result()
        print("epoch batch relax times:", ep_relax_times)
        self._eptt.reset()

    def after_training_exp(self, strategy: EqPropStrategy, **kwargs):
        self.batch_index = 0

    def after_training(self, strategy: EqPropStrategy, **kwargs):
        pass

    def result(self) -> dict:
        """
        Returns:
            Relax times recorded since the last epoch boundary, keyed by phase.
        """
        return self._eptt.result()

    def reset(self) -> None:
        """
        Reset the metric to its initial state.
        """
        self._eptt.reset()


    def __str__(self):
        return "EqPropRelaxTime"
