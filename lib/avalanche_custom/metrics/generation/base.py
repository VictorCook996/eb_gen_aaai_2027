
import torch

from avalanche.evaluation import PluginMetric

from lib.avalanche_custom import EqPropStrategy

class GenerationMetricPlugin(PluginMetric[float]):
    """
    Interface for plugins that will be called during the before_training_iteration method.
    """
    def on_generated_data(self, strategy: EqPropStrategy, gen_data: torch.Tensor, gen_data_bis: torch.Tensor, gen_output: torch.Tensor, gen_pred: torch.Tensor) -> None:
        """
        Method to be called after generating data.
        """
        raise NotImplementedError
