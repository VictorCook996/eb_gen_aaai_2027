from lib.avalanche_custom.metrics.generation.base import GenerationMetricPlugin
from lib.avalanche_custom.eqprop_strategy import EqPropStrategy

from lib.logger import Logger
from lib.metrics.rdi import calculate_relative_rdi

from avalanche.evaluation import Metric

import torch
import numpy as np
from lib.data.utils import _one_hot


class ClassProportions(Metric[float]):
    """
    Computes class proportions for each batch.
    """
    def __init__(self, n_classes):
        """
        Initialize the metric.
        """
        self.unique_classes = list(range(n_classes))
        self.proportions_dict = {c:[] for c in self.unique_classes}
        self.ep_proportions_dict = {c:[] for c in self.unique_classes}


    @torch.no_grad()
    def update(self, gen_labels: torch.Tensor) -> dict:
        """
        Update the metric with new labels.
        """

        if gen_labels.numel() == 0:
            return {}

        gen_labels = gen_labels.squeeze()

        if len(gen_labels.shape) == 2:
            gen_labels = gen_labels.argmax(dim=1)

        assert len(gen_labels.shape) <= 2

        unique_labels, counts = gen_labels.unique(return_counts=True)
        total = gen_labels.size(0)
        proportions = {int(label.item()): float(count.item() / total) for label, count in zip(unique_labels, counts)}
        for c in self.unique_classes:
            if c not in proportions:
                proportions[c] = 0.0
            self.ep_proportions_dict[c].append(proportions[c])
        return proportions

    def result(self) -> dict[int,list[float]]:
        """
        Compute and return the epoch results.
        """
        self.proportions_dict = {c: self.proportions_dict[c] + self.ep_proportions_dict[c] for c in self.unique_classes}
        save_ep_dict = self.ep_proportions_dict
        self.ep_proportions_dict = {c:[] for c in self.unique_classes}
        return save_ep_dict

    def reset(self) -> None:
        """
        Reset the metric to its initial state.
        """
        self.proportions_list = {c:[] for c in self.unique_classes}
        self.ep_proportions_dict = {c:[] for c in self.unique_classes}

class GenReplayClassProportionsPlugin(GenerationMetricPlugin):
    """
    Plugin metric that integrates with Avalanche's training loop.
    This handles when and how the metric is computed and logged.
    """

    def __init__(self, n_classes:int, update_every:int=1, logg:Logger=None, save_epoch_avg:bool=False):
        """
        Initialize the plugin metric.

        Args:
            reset_at: When to reset the metric ('stream', 'experience', 'epoch', 'iteration')
            emit_at: When to emit the metric ('stream', 'experience', 'epoch', 'iteration')
            mode: When to compute metric ('eval', 'train', 'both')
        """

        self.output_cprop = ClassProportions(n_classes)
        self.pred_cprop = ClassProportions(n_classes)

        self.update_every = update_every
        self.batch_index = 0
        if logg is None:
            logg = Logger()
        self.logg = logg
        self.save_epoch_avg = save_epoch_avg

        super().__init__()

    def before_training(self, strategy: EqPropStrategy, **kwargs):
        self.output_cprop.reset()
        self.pred_cprop.reset()

        self.task_index = 0
        self.epoch_index = 0
        self.batch_index = 0

    def on_generated_data(self, strategy, gen_data, gen_data_bis, gen_output, gen_pred):


        if strategy.clock.train_exp_iterations % max(self.update_every,1) == 0:
            output_cprop = self.output_cprop.update(gen_labels=gen_output.argmax(1))
            pred_cprop = self.pred_cprop.update(gen_labels=gen_pred.argmax(1))
            for c in output_cprop.keys():

                self.logg.dict_({"gen_c_prop/output_c-{}".format(c): output_cprop[c],
                                "gen_c_prop/pred_c-{}".format(c): pred_cprop[c]},
                            commit=False)

            if self.logg.mode == "none":
                print("pseudo batch: ", self.batch_index,
                      ", output class proportions:", output_cprop,
                      ", prediction class proportions:", pred_cprop)
        self.batch_index += 1

    def after_training_epoch(self, strategy: EqPropStrategy, **kwargs):
        ep_output_cprop_dict = self.output_cprop.result()
        ep_pred_cprop_dict = self.pred_cprop.result()

        ep_output_cprop_dict = {np.mean(ep_output_cprop_dict[c]) for c in self.output_cprop.unique_classes}

        ep_pred_cprop_dict = {np.mean(ep_pred_cprop_dict[c]) for c in self.pred_cprop.unique_classes}


        if len(ep_output_cprop_dict)!=0:
            print("epoch batch generative replay output diversity:", ep_output_cprop_dict)
        if len(ep_pred_cprop_dict)!=0:
            print("epoch batch generative replay prediction diversity:", ep_pred_cprop_dict)

        if self.save_epoch_avg:
            self.logg.dict_(
                {f"gen_c_prop/avg_output_c-{c}": v for c,v in ep_output_cprop_dict.items()}.update(
                {f"gen_c_prop/avg_pred_c-{c}": v for c,v in ep_pred_cprop_dict.items()}
                )
            )

        self.batch_index = 0


    def after_training_exp(self, strategy: EqPropStrategy, **kwargs):
        self.task_index += 1
        self.epoch_index = 0
        self.batch_index = 0

    def after_training(self, strategy: EqPropStrategy, **kwargs):
        pass

    def result(self) -> float:
        """
        Compute and return the final metric value.

        Returns:

        """
        return self.output_cprop.result(), self.pred_cprop.result()

    def reset(self) -> None:
        """
        Reset the metric to its initial state.
        """
        self.output_cprop.reset()
        self.pred_cprop.reset()

    def __str__(self):
        return "GenReplayClassProportionsPlugin"





class ClassCertainties(Metric[float]):
    """Measures the class certainty of generated outputs for each class
    """
    def __init__(self, n_classes):
        """
        Initialize the metric.
        """
        self.unique_classes = list(range(n_classes))
        self.certainty_dict = {c:[] for c in self.unique_classes}
        self.ep_certainty_dict = {c:[] for c in self.unique_classes}

    @torch.no_grad()
    def update(self, gen_logits: torch.Tensor) -> dict:
        """
        Update the metric with new logits.
        """
        if gen_logits.numel() == 0:
            return {}

        # Preds
        preds = gen_logits.argmax(dim=1)

        # Entropy calculation
        probs = torch.softmax(gen_logits, dim=1)
        entropies = -torch.sum(probs * torch.log(probs + 1e-8), dim=1)

        certainties = {}
        for c in self.unique_classes:
            class_mask = (preds == c)
            if class_mask.any():
                certainties[c] = float(entropies[class_mask].mean().item())
            else:
                certainties[c] = None
            self.ep_certainty_dict[c].append(certainties[c])
        return certainties

    def result(self) -> dict[int,list[float]]:
        """
        Compute and return the epoch results.
        """
        self.certainty_dict = {c: self.certainty_dict[c] + self.ep_certainty_dict[c] for c in self.unique_classes}
        save_ep_dict = self.ep_certainty_dict
        self.ep_certainty_dict = {c:[] for c in self.unique_classes}
        return save_ep_dict

    def reset(self) -> None:
        """
        Reset the metric to its initial state.
        """
        self.certainty_dict = {c:[] for c in self.unique_classes}
        self.ep_certainty_dict = {c:[] for c in self.unique_classes}




class GenReplayClassCertaintiesPlugin(GenerationMetricPlugin):
    """
    Plugin metric that integrates with Avalanche's training loop.
    This handles when and how the metric is computed and logged.
    """

    def __init__(self, n_classes:int, update_every:int=1, logg:Logger=None, save_epoch_avg:bool=False):
        """
        Initialize the plugin metric.

        Args:
            reset_at: When to reset the metric ('stream', 'experience', 'epoch', 'iteration')
            emit_at: When to emit the metric ('stream', 'experience', 'epoch', 'iteration')
            mode: When to compute metric ('eval', 'train', 'both')
        """

        self.output_certain = ClassCertainties(n_classes)
        self.pred_certain = ClassCertainties(n_classes)

        self.update_every = update_every
        self.batch_index = 0
        if logg is None:
            logg = Logger()
        self.logg = logg
        self.save_epoch_avg = save_epoch_avg

        super().__init__()

    def before_training(self, strategy: EqPropStrategy, **kwargs):
        self.output_certain.reset()
        self.pred_certain.reset()

        self.task_index = 0
        self.epoch_index = 0
        self.batch_index = 0

    def on_generated_data(self, strategy, gen_data, gen_data_bis, gen_output, gen_pred):


        if strategy.clock.train_exp_iterations % max(self.update_every,1) == 0:
            output_certain = self.output_certain.update(gen_logits=gen_output)
            pred_certain = self.pred_certain.update(gen_logits=gen_pred)
            for c in output_certain.keys():

                self.logg.dict_({"gen_certainty/output_c-{}".format(c): output_certain[c],
                                "gen_certainty/pred_c-{}".format(c): pred_certain[c]},
                            commit=False)

            if self.logg.mode == "none":
                print("pseudo batch: ", self.batch_index,
                      ", output class certainties:", output_certain,
                      ", prediction class certainties:", pred_certain)
        self.batch_index += 1

    def after_training_epoch(self, strategy: EqPropStrategy, **kwargs):
        ep_output_certain_dict = self.output_certain.result()
        ep_pred_certain_dict = self.pred_certain.result()

        ep_output_certain_dict = {c: np.mean([v for v in ep_output_certain_dict[c] if v is not None])
                                  for c in self.output_certain.unique_classes}

        ep_pred_certain_dict = {c: np.mean([v for v in ep_pred_certain_dict[c] if v is not None])
                                for c in self.pred_certain.unique_classes}


        if len(ep_output_certain_dict)!=0:
            print("epoch batch generative replay output certainty:", ep_output_certain_dict)
        if len(ep_pred_certain_dict)!=0:
            print("epoch batch generative replay prediction certainty:", ep_pred_certain_dict)

        if self.save_epoch_avg:
            self.logg.dict_(
                {f"gen_certainty/avg_output_c-{c}": v for c,v in ep_output_certain_dict.items()}.update(
                {f"gen_certainty/avg_pred_c-{c}": v for c,v in ep_pred_certain_dict.items()}
                )
            )

        self.batch_index = 0


    def after_training_exp(self, strategy: EqPropStrategy, **kwargs):
        self.task_index += 1
        self.epoch_index = 0
        self.batch_index = 0

    def after_training(self, strategy: EqPropStrategy, **kwargs):
        pass

    def result(self) -> float:
        """
        Compute and return the final metric value.

        Returns:

        """
        return self.output_certain.result(), self.pred_certain.result()

    def reset(self) -> None:
        """
        Reset the metric to its initial state.
        """
        self.output_certain.reset()
        self.pred_certain.reset()

    def __str__(self):
        return "GenReplayClassCertaintiesPlugin"




class LabelDiversityIndexMetric(Metric[float]):

    def __init__(self):
        """
        Initialize the metric.
        """
        self.rdi_list = []
        self.ep_rdi_list = []

    @torch.no_grad()
    def update(self, gen_labels:torch.Tensor, nb_classes:int) -> None:
        """
        """
        rdi = calculate_relative_rdi(gen_labels, nb_classes)
        self.ep_rdi_list.append(rdi)
        return rdi

    def result(self) -> float:
        """
        Compute and return the epoch .

        Returns:
            Accuracy as a float between 0 and 1
        """

        self.rdi_list+=self.ep_rdi_list

        save_ep_rdi_list = self.ep_rdi_list

        self.ep_rdi_list = []
        return save_ep_rdi_list

    def reset(self) -> None:
        """
        Reset the metric to its initial state.
        """
        self.rdi_list = []
        self.ep_rdi_list = []


class GenReplayDiversityIndexPlugin(GenerationMetricPlugin):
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

        self.output_rdi = LabelDiversityIndexMetric()
        self.pred_rdi = LabelDiversityIndexMetric()

        self.update_every = update_every
        self.batch_index = 0
        if logg is None:
            logg = Logger()
        self.logg = logg
        self.save_epoch_avg = save_epoch_avg

        super().__init__()

    def before_training(self, strategy: EqPropStrategy, **kwargs):
        self.output_rdi.reset()
        self.pred_rdi.reset()

        self.task_index = 0
        self.epoch_index = 0
        self.batch_index = 0

    def on_generated_data(self, strategy, gen_data, gen_data_bis, gen_output, gen_pred):


        if strategy.clock.train_exp_iterations % max(self.update_every,1) == 0:
            output_rdi = self.output_rdi.update(gen_labels=gen_output.argmax(1), nb_classes=strategy.nb_seen_classes)
            pred_rdi = self.pred_rdi.update(gen_labels=gen_pred.argmax(1), nb_classes=strategy.nb_seen_classes)
            self.logg.dict_({"generation/output_class_div": output_rdi,
                             "generation/pred_class_div": pred_rdi},
                          commit=False)
            if self.logg.mode == "none":
                print("pseudo batch: ", self.batch_index,
                      ", output class diversity:", output_rdi,
                      ", prediction class diversity:", pred_rdi)
        self.batch_index += 1

    def after_training_epoch(self, strategy: EqPropStrategy, **kwargs):
        ep_output_rdi_list = self.output_rdi.result()
        ep_pred_rdi_list = self.pred_rdi.result()

        if len(ep_output_rdi_list)!=0:
            print("epoch batch generative replay output diversity:", ep_output_rdi_list)
        if len(ep_pred_rdi_list)!=0:
            print("epoch batch generative replay prediction diversity:", ep_pred_rdi_list)

        # if self.save_epoch_avg:
        #     self.logg.dict_({"internals/training/epoch_ep_rdi":np.mean(ep_rdi_list)})

        self.batch_index = 0


    def after_training_exp(self, strategy: EqPropStrategy, **kwargs):
        self.task_index += 1
        self.epoch_index = 0
        self.batch_index = 0

    def after_training(self, strategy: EqPropStrategy, **kwargs):
        pass

    def result(self) -> float:
        """
        Compute and return the final metric value.

        Returns:

        """
        return self.output_rdi.result(), self.pred_rdi.result()

    def reset(self) -> None:
        """
        Reset the metric to its initial state.
        """
        self.output_rdi.reset()
        self.pred_rdi.reset()

    def __str__(self):
        return "GenReplayDiversityIndexPlugin"
