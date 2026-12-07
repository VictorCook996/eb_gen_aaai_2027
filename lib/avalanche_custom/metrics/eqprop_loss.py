import torch

from avalanche.evaluation import Metric, PluginMetric

from lib.logger import Logger

from lib.avalanche_custom.eqprop_strategy import EqPropStrategy



class EqPropLossMetric(Metric[float]):
    """
    Eq Prop loss metric that can be computed at any point during training.
    """

    def __init__(self):
        """
        Initialize the metric.
        """
        self.loss_list = []
        self.ep_loss_list = []
    
    @torch.no_grad()
    def update(self, loss:float) -> None:
        """
        Update the sample list with free equilibrium state from the model
        
        Args:
            loss (float): current loss value
        """
        self.ep_loss_list.append(loss)
        return loss
    
    def result(self) -> float:
        """
        Compute and return the final metric value.
        
        Returns:
            Accuracy as a float between 0 and 1
        """
        
        self.loss_list+=self.ep_loss_list
            
        save_ep_loss_list = self.ep_loss_list
        
        self.ep_loss_list = []
        return save_ep_loss_list
    
    def reset(self) -> None:
        """
        Reset the metric to its initial state.
        """
        self.loss_list = []
        self.ep_loss_list = []

class EqPropLossPlugin(PluginMetric[float]):
    """
    Plugin metric that integrates with Avalanche's training loop.
    This handles when and how the metric is computed and logged.
    """
    
    def __init__(self, update_every:int=1, logg:Logger=None, save_epoch_avg:bool=False):
        """
        Initialize the plugin metric.
        
        Args:
            reset_at: When to reset the metric ('stream', 'experience', 'epoch', 'iteration')
            emit_at: When to emit the metric ('stream', 'experience', 'epoch', 'iteration')  
            mode: When to compute metric ('eval', 'train', 'both')
        """
        
        self._eploss = EqPropLossMetric()
        
        self.update_every = update_every
        self.batch_index = 0
        if logg is None:
            logg = Logger()
        self.logg = logg
        self.save_epoch_avg = save_epoch_avg
        
        super().__init__()
        
    
    def after_training_iteration(self, strategy):
        if strategy.clock.train_exp_iterations % max(self.update_every,1) == 0:
            loss = strategy.loss
            if loss is not None:
                ep_loss = self._eploss.update(loss=loss)
                loss_key = "implicit_loss" if getattr(strategy, "training_method", "ep") == "implicit" else "ep_loss"
                metrics = {f"internals/training/{loss_key}":ep_loss}
                if getattr(strategy, "training_method", "ep") == "implicit":
                    for name in ("equilibrium_residual", "equilibrium_converged", "adjoint_residual",
                                 "adjoint_iterations", "adjoint_converged", "cg_residual",
                                 "cg_iterations", "cg_converged"):
                        value = strategy.batch_metrics.get(name)
                        if value is not None:
                            metrics[f"internals/training/{name}"] = value
                self.logg.dict_(metrics, commit=False)
    
        self.batch_index += 1

    def after_training_epoch(self, strategy: EqPropStrategy, **kwargs):
        ep_loss_list = self._eploss.result()
        print("epoch batch EqProp loss:", ep_loss_list)

        # if self.save_epoch_avg:
        #     self.logg.dict_({"internals/training/epoch_ep_loss":np.mean(ep_loss_list)})

        self.batch_index = 0
        
            
    def after_training_exp(self, strategy: EqPropStrategy, **kwargs):
        self.batch_index = 0

    def after_training(self, strategy: EqPropStrategy, **kwargs):
        pass
    
    def result(self) -> float:
        """
        Compute and return the final metric value.
        
        Returns:
            
        """
        return self._eploss.result()
    
    def reset(self) -> None:
        """
        Reset the metric to its initial state.
        """
        self._eploss.reset()

    def __str__(self):
        return "EqPropLoss"