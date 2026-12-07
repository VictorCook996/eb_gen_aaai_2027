#%% Custom Generative Replay

from copy import deepcopy
from typing import Optional, Any, List
from avalanche.core import SupervisedPlugin, Template
import torch
import torch.nn.functional as F

from typing import Optional, TYPE_CHECKING

from packaging.version import parse

from avalanche.benchmarks.utils.data_loader import ReplayDataLoader
from avalanche.training.storage_policy import (
    ExemplarsBuffer,
    ExperienceBalancedBuffer,
)
if TYPE_CHECKING:
    from avalanche.training.templates import SupervisedTemplate

from lib.avalanche_custom import EqPropStrategy

from lib.avalanche_custom.metrics.generation.replay_diversity import GenerationMetricPlugin, GenReplayDiversityIndexPlugin

from lib.utils import input_damage_func

class CustomGenerativeReplayPlugin(SupervisedPlugin, supports_distributed=True):
    """
    Common parameters

    Experience generative replay plugin.

    Updates the current mbatch of a strategy before training an experience
    by sampling a generator model and concatenating the replay data to the
    current batch.

    In this version of the plugin the number of replay samples is
    increased with each new experience. Another way to implement
    the algorithm is by weighting the loss function and give more
    importance to the replayed data as the number of experiences
    increases. This will be implemented as an option for the user soon.

    :param generator_strategy: In case the plugin is applied to a non-generative
     model (e.g. a simple classifier), this should contain an Avalanche strategy
     for a model that implements a 'generate' method
     (see avalanche.models.generator.Generator). Defaults to None.

    :param batch_size: the size of the data batch.
        If None and replay_bs is also None, it will be set to the strategy's batch size.
        If None and replay_bs is not None, it will be set to replay_bs / replay_size_ratio.

    :param replay_size_increase: Factor by which the amount of replay data added to each data batch will be increased for each experience.
        The effect will be that the older experiences will gradually increase in importance to the final loss.
        Defaults to 1 (no increase).
    :param replay_size_ratio: The user can specify the initial replay-to-current size ratio.
        The default is 1 (i.e., the number of replay samples will be equal to the number of current data samples).
    :param replay_bs: The user can specify the batch size of replays that
        should be added to each data batch.
        If None and batch_size is also None, it will be set to the strategy's batch size.
        If None and batch_size is not None, it will be set to batch_size * replay_size_ratio.
    :param weight_replay_loss_factor: The user can specify a factor the weight will be multiplied by in each iteration to give it increasing importance,
        the default is 1.0, meaning that the replay term's influence on the loss will stay the same through learning.
    :param weight_replay_loss: The user can specify the initial weight of the loss for
        the replay data. The default is 0.0001
    :param untrained_solver: if True we assume this is the beginning of
        a continual learning task and add replay data only from the second
        experience onwards, otherwise we sample and add generative replay data
        before training the first experience. Default to True.
    :param plugins: List of plugins to be called during the before_training_iteration method.
    """

    def __init__(
        self,
        replay_size_increase: float = 1.0,
        replay_size_ratio: float|list = 1.0,
        replay_size_ratio_list: list = [],
        batch_size: Optional[int] = None,
        replay_bs: Optional[int] = None,
        is_weighted_replay: bool = True,
        weight_replay_loss_factor: float = 1.0,
        weight_replay_loss: float = 1.0,
        untrained_solver: bool = True,
        gen_eq_pred_ratio: float = 0.0,
        plugins: Optional[List[GenerationMetricPlugin]] = None,
        delay: int = 0,
    ):
        """
        Init.
        """
        super().__init__()

        #%% Common Parameters
        self.replay_size_increase = replay_size_increase

        if (len(replay_size_ratio_list)!=0):

            self.replay_size_ratio = replay_size_ratio_list[0]
            self.replay_size_ratio_list = replay_size_ratio_list
        elif isinstance(replay_size_ratio, list):
            # assert len(replay_size_ratio) == 1, "List of replay size ratios not yet supported."

            self.replay_size_ratio = replay_size_ratio[0]
            self.replay_size_ratio_list = replay_size_ratio
        else:
            self.replay_size_ratio = replay_size_ratio
            self.replay_size_ratio_list = None

        self.replay_size_index = 0

        if (batch_size is not None) ^ (replay_bs is not None):
            if batch_size is None:
                batch_size = max(1, int(replay_bs / self.replay_size_ratio))
            self.curr_bs = batch_size

            if replay_bs is None:
                replay_bs = max(1, int(batch_size * self.replay_size_ratio))
            self.replay_bs = replay_bs
        else:
            self.curr_bs = batch_size
            self.replay_bs = replay_bs

        print("self.curr_bs: ", self.curr_bs, " self.replay_bs: ", self.replay_bs)

        self.is_weighted_replay = is_weighted_replay
        self.weight_replay_loss_factor = weight_replay_loss_factor
        self.weight_replay_loss = weight_replay_loss

        self.gen_eq_pred_ratio = gen_eq_pred_ratio

        #%% Generative replay parameters
        self.generator = None

        self.untrained_solver = untrained_solver
        self.first_replay_run = True
        self.model_is_generator = True

        # Initialize plugins
        self.plugins = plugins if plugins is not None else []

        self.delay = delay


    def register_plugin(self, plugin: GenerationMetricPlugin) -> None:
        """
        Register a plugin to be called during the before_training_iteration method.
        """
        self.plugins.append(plugin)

    def get_memory_footprint(self) -> int:
        return 0

    def before_training(self, strategy:EqPropStrategy, *args, **kwargs):
        """Checks whether we are using a user defined external generator
        or we use the strategy's model as the generator.
        If the generator is None after initialization
        we assume that strategy.model is the generator."""
        # print("CustomGenerativeReplayPlugin before_training called.")
        self.generator = strategy
        self.model_is_generator = True

    def before_training_exp(
        self,
        strategy: EqPropStrategy,
        num_workers: int = 0,
        shuffle: bool = True,
        drop_last: bool = False,
        **kwargs
    ):
        # print("CustomGenerativeReplayPlugin before_training_exp called.")

        """
        Make deep copies of generator and solver before training new experience.
        """
        if self.untrained_solver:
            # The solver needs to be trained before labelling generated data and
            # the generator needs to be trained before we can sample.
            return

        # print("new training experience, strategy beta:{}, in_beta:{}".format(strategy.model.get_output_beta(), strategy.model.get_in_beta()))
        self.old_generator = self.generator.copy()

        # print("CustomGenerativeReplayPlugin after_training_exp called.")

        if self.replay_size_ratio_list is not None and len(self.replay_size_ratio_list) > 1:
            if not self.untrained_solver:
                self.replay_size_ratio = self.replay_size_ratio_list[self.replay_size_index]
                self.replay_size_index += 1
                # print("=======================\nSetting replay size ratio to:{}\n=======================".format(self.replay_size_ratio))
                self.replay_bs = int(strategy.train_mb_size * self.replay_size_ratio)
            else:
                self.replay_bs = int(self.replay_bs * self.replay_size_ratio_list[0])
        else:
            self.replay_bs = int(self.replay_bs * self.replay_size_increase)

        print("replay_batch_size: ", self.replay_bs)

    def after_training_exp(
        self, strategy: EqPropStrategy, num_workers: int = 0, shuffle: bool = True, **kwargs
    ):
        """
        Set untrained_solver boolean to False after (the first) experience,
        in order to start training with replay data from the second experience.
        """

        if not self.first_replay_run: # The comming run won't be the first replay run
            # apply replay weight increase
            self.weight_replay_loss *= self.weight_replay_loss_factor
            # self.replay_bs = int(self.replay_bs * self.replay_size_increase)

        if not self.untrained_solver and self.first_replay_run: # replay has already ran only once
            # No longer the first replay run
            self.first_replay_run = False

        self.untrained_solver = False

    def before_backward(self, strategy: EqPropStrategy, *args, **kwargs) -> Any:
        """
        Generate replay data and calculate the loss on the replay data.
        Add weighted loss to the total loss if the user has set the weight_replay_loss
        """
        raise NotImplementedError("CustomGenerativeReplayPlugin before_backward isn't usable for EBMs, use before_training_iteration instead.")
        super().before_backward(strategy, *args, **kwargs)

        print("==============================================\n" +
              "CustomGenerativeReplayPlugin before_backward called.\n" +
              "==============================================")

        if not self.is_weighted_replay:
            # If we are not using weighted loss, ignore this method
            return

        if self.untrained_solver:
            # do not generate on the first experience
            return

        # determine how many replay data points to generate
        if self.replay_bs:
            number_replays_to_generate = self.replay_bs
        else:
            number_replays_to_generate = len(strategy.mbatch[0])
        print("Generating {} replay samples.".format(number_replays_to_generate))

        gen_data, gen_output = self.old_generator.generate(number_replays_to_generate).to(
            strategy.device
        )

        gen_data, gen_output = \
            gen_data[:number_replays_to_generate].to(strategy.device), \
            gen_output[:number_replays_to_generate].to(strategy.device)
        replay_data = gen_data

        # # get labels for replay data
        # replay_output = gen_output
        # if not self.soft_labels:
        replay_output = gen_output

        replay_labels = gen_output.argmax(dim=-1)

        # make copy of mbatch
        mbatch = deepcopy(strategy.mbatch)
        # replace mbatch with replay data, calculate loss and add to strategy.loss
        strategy.mbatch = [replay_data, replay_output, strategy.mbatch[-1]]
        strategy.forward()
        strategy.loss += self.weight_replay_loss * strategy.criterion()
        self.weight_replay_loss *= self.weight_replay_loss_factor
        # restore mbatch
        strategy.mbatch = mbatch

    def before_training_iteration(self, strategy:EqPropStrategy, **kwargs):
        """
        Generating and appending replay data to current minibatch before
        each training iteration.
        """

        # print("----------------------------------------------\n" +
        #       "CustomGenerativeReplayPlugin before_training_iteration called.\n" +
        #       "----------------------------------------------")

        if self.is_weighted_replay:
            # When using weighted loss, do not add replay data to the current minibatch
            return

        if self.untrained_solver:
            # The solver needs to be trained before labelling generated data and
            # the generator needs to be trained before we can sample.
            return

        if self.delay > strategy.clock.train_exp_iterations:
            return

        # determine how many replay data points to generate
        if self.replay_bs is not None:
            number_replays_to_generate = self.replay_bs
        else:
            number_replays_to_generate = len(strategy.mbatch[0])

        # extend X with replay data
        gen_data, gen_output, gen_data_bis, gen_pred = self.old_generator.generate(batch_size = number_replays_to_generate)

        gen_data, gen_output, gen_data_bis, gen_pred = \
            gen_data[:number_replays_to_generate].to(strategy.device), \
            gen_output[:number_replays_to_generate].to(strategy.device), \
            gen_data_bis[:number_replays_to_generate].to(strategy.device), \
            gen_pred[:number_replays_to_generate].to(strategy.device)

        strategy.loss += self.weight_replay_loss


        assert gen_data.shape[0] == gen_output.shape[0] == gen_data_bis.shape[0] == gen_pred.shape[0], (
            gen_data.shape, gen_output.shape, gen_data_bis.shape, gen_pred.shape, number_replays_to_generate
        )


        # strategy.mbatch[0] = gen_data

        # extend y with predicted labels (or mock labels if model==generator)

        if self.gen_eq_pred_ratio>0.0:
            num_lines = gen_output.shape[0]
            # round instead of int() to avoid float truncation errors (e.g. int(0.7 * 10) == 7 but int((1 - 0.3) * 10) == 6)
            num_lines_from_raw_outputs = min(
                num_lines, max(0, round((1 - self.gen_eq_pred_ratio) * num_lines))
            )

            # Random permutation of line indices, created on the data's device
            perm = torch.randperm(num_lines, device=gen_data.device)

            # Lines taken from the generator's raw (data, output) vs. from the (data_bis, pred) pairs
            output_indices = perm[:num_lines_from_raw_outputs]
            pred_indices = perm[num_lines_from_raw_outputs:]

            # Build the replay batch by mixing both sources (row order is irrelevant)
            replay_input = torch.cat(
                [gen_data[output_indices], gen_data_bis[pred_indices]], dim=0
            )
            replay_output = torch.cat(
                [gen_output[output_indices], gen_pred[pred_indices]], dim=0
            )
        else:
            replay_input = gen_data
            replay_output = gen_output


        strategy.mbatch[0] = torch.cat([strategy.mbatch[0].view(-1, strategy.model.get_input_dim()), replay_input.to(strategy.device)], dim=0)

        strategy.mbatch[1] = torch.cat(
            [strategy.mbatch[1], replay_output.to(strategy.device)], dim=0
        #     [strategy.mbatch[1], torch.argmax(replay_output.to(strategy.device), dim=1)], dim=0
        )
        # strategy.mbatch[1] = replay_output.to(strategy.device)

        # extend task id batch (we implicitley assume a task-free case)
        strategy.mbatch[-1] = torch.cat(
            [
                strategy.mbatch[-1],
                torch.ones(replay_input.shape[0]).to(strategy.device)
                * strategy.mbatch[-1][0],
            ],
            dim=0,
        )
        #TOREMOVE
        # strategy.mbatch[-1] = torch.ones(gen_data.shape[0]).to(strategy.device) * strategy.mbatch[-1][0]

        self.weight_replay_loss
        self.weight_replay_loss *= self.weight_replay_loss_factor

        # Call plugins
        for plugin in self.plugins:
            plugin.on_generated_data(strategy, gen_data, gen_data_bis, gen_output, gen_pred)



class KnowledgeDistillationPlugin(SupervisedPlugin, supports_distributed=True):
    """
    Common parameters

    Experience generative replay plugin.

    Updates the current mbatch of a strategy before training an experience
    by sampling a generator model and concatenating the replay data to the
    current batch.

    In this version of the plugin the number of replay samples is
    increased with each new experience. Another way to implement
    the algorithm is by weighting the loss function and give more
    importance to the replayed data as the number of experiences
    increases. This will be implemented as an option for the user soon.

    :param generator_strategy: In case the plugin is applied to a non-generative
     model (e.g. a simple classifier), this should contain an Avalanche strategy
     for a model that implements a 'generate' method
     (see avalanche.models.generator.Generator). Defaults to None.

    :param batch_size: the size of the data batch.
        If None and replay_bs is also None, it will be set to the strategy's batch size.
        If None and replay_bs is not None, it will be set to replay_bs / replay_size_ratio.

    :param replay_size_increase: Factor by which the amount of replay data added to each data batch will be increased for each experience.
        The effect will be that the older experiences will gradually increase in importance to the final loss.
        Defaults to 1 (no increase).
    :param replay_size_ratio: The user can specify the initial replay-to-current size ratio.
        The default is 1 (i.e., the number of replay samples will be equal to the number of current data samples).
    :param replay_bs: The user can specify the batch size of replays that
        should be added to each data batch.
        If None and batch_size is also None, it will be set to the strategy's batch size.
        If None and batch_size is not None, it will be set to batch_size * replay_size_ratio.
    :param weight_replay_loss_factor: The user can specify a factor the weight will be multiplied by in each iteration to give it increasing importance,
        the default is 1.0, meaning that the replay term's influence on the loss will stay the same through learning.
    :param weight_replay_loss: The user can specify the initial weight of the loss for
        the replay data. The default is 0.0001
    :param untrained_solver: if True we assume this is the beginning of
        a continual learning task and add replay data only from the second
        experience onwards, otherwise we sample and add generative replay data
        before training the first experience. Default to True.
    :param plugins: List of plugins to be called during the before_training_iteration method.
    """

    def __init__(
        self,
        generator_strategy: EqPropStrategy,
        replay_size_increase: float = 1.0,
        replay_size_ratio: float|list = 1.0,
        replay_size_ratio_list: list = [],
        batch_size: Optional[int] = None,
        replay_bs: Optional[int] = None,
        is_weighted_replay: bool = True,
        weight_replay_loss_factor: float = 1.0,
        weight_replay_loss: float = 1.0,
        untrained_solver: bool = True,
        gen_eq_pred_ratio: float = 0.0,
        plugins: Optional[List[GenerationMetricPlugin]] = None,
        delay: int = 0,
    ):
        """
        Init.
        """
        super().__init__()

        #%% Common Parameters
        self.replay_size_increase = replay_size_increase

        if (len(replay_size_ratio_list)!=0):

            self.replay_size_ratio = replay_size_ratio_list[0]
            self.replay_size_ratio_list = replay_size_ratio_list
        elif isinstance(replay_size_ratio, list):
            # assert len(replay_size_ratio) == 1, "List of replay size ratios not yet supported."

            self.replay_size_ratio = replay_size_ratio[0]
            self.replay_size_ratio_list = replay_size_ratio
        else:
            self.replay_size_ratio = replay_size_ratio
            self.replay_size_ratio_list = None

        self.replay_size_index = 0

        if (batch_size is not None) ^ (replay_bs is not None):
            if batch_size is None:
                batch_size = max(1, int(replay_bs / self.replay_size_ratio))
            self.curr_bs = batch_size

            if replay_bs is None:
                replay_bs = max(1, int(batch_size * self.replay_size_ratio))
            self.replay_bs = replay_bs
        else:
            self.curr_bs = batch_size
            self.replay_bs = replay_bs

        print("self.curr_bs: ", self.curr_bs, " self.replay_bs: ", self.replay_bs)

        self.is_weighted_replay = is_weighted_replay
        self.weight_replay_loss_factor = weight_replay_loss_factor
        self.weight_replay_loss = weight_replay_loss

        self.gen_eq_pred_ratio = gen_eq_pred_ratio

        #%% Generative replay parameters
        self.generator = generator_strategy
        self.model_is_generator = False

        self.untrained_solver = untrained_solver
        self.first_replay_run = True
        self.model_is_generator = True

        # Initialize plugins
        self.plugins = plugins if plugins is not None else []

        self.delay = delay


    def register_plugin(self, plugin: GenerationMetricPlugin) -> None:
        """
        Register a plugin to be called during the before_training_iteration method.
        """
        self.plugins.append(plugin)

    def get_memory_footprint(self) -> int:
        return 0

    def before_training(self, strategy:EqPropStrategy, *args, **kwargs):
        """Checks whether we are using a user defined external generator
        or we use the strategy's model as the generator.
        If the generator is None after initialization
        we assume that strategy.model is the generator."""
        self.model_is_generator = False

    def before_training_exp(
        self,
        strategy: EqPropStrategy,
        num_workers: int = 0,
        shuffle: bool = True,
        drop_last: bool = False,
        **kwargs
    ):
        # print("CustomGenerativeReplayPlugin before_training_exp called.")

        """
        Make deep copies of generator and solver before training new experience.
        """
        if self.untrained_solver:
            # The solver needs to be trained before labelling generated data and
            # the generator needs to be trained before we can sample.
            return

        # print("CustomGenerativeReplayPlugin after_training_exp called.")

        if self.replay_size_ratio_list is not None and len(self.replay_size_ratio_list) > 1:
            if not self.untrained_solver:
                self.replay_size_ratio = self.replay_size_ratio_list[self.replay_size_index]
                self.replay_size_index += 1
                # print("=======================\nSetting replay size ratio to:{}\n=======================".format(self.replay_size_ratio))
                self.replay_bs = int(strategy.train_mb_size * self.replay_size_ratio)
            else:
                self.replay_bs = int(self.replay_bs * self.replay_size_ratio_list[0])
        else:
            self.replay_bs = int(self.replay_bs * self.replay_size_increase)

        print("replay_batch_size: ", self.replay_bs)

    def after_training_exp(
        self, strategy: EqPropStrategy, num_workers: int = 0, shuffle: bool = True, **kwargs
    ):
        """
        Set untrained_solver boolean to False after (the first) experience,
        in order to start training with replay data from the second experience.
        """

        if not self.first_replay_run: # The comming run won't be the first replay run
            # apply replay weight increase
            self.weight_replay_loss *= self.weight_replay_loss_factor
            # self.replay_bs = int(self.replay_bs * self.replay_size_increase)

        if not self.untrained_solver and self.first_replay_run: # replay has already ran only once
            # No longer the first replay run
            self.first_replay_run = False

        self.untrained_solver = False

    def before_backward(self, strategy: EqPropStrategy, *args, **kwargs) -> Any:
        """
        Generate replay data and calculate the loss on the replay data.
        Add weighted loss to the total loss if the user has set the weight_replay_loss
        """
        raise NotImplementedError("CustomGenerativeReplayPlugin before_backward isn't usable for EBMs, use before_training_iteration instead.")
        super().before_backward(strategy, *args, **kwargs)

        print("==============================================\n" +
              "CustomGenerativeReplayPlugin before_backward called.\n" +
              "==============================================")

        if not self.is_weighted_replay:
            # If we are not using weighted loss, ignore this method
            return

        if self.untrained_solver:
            # do not generate on the first experience
            return

        # determine how many replay data points to generate
        if self.replay_bs:
            number_replays_to_generate = self.replay_bs
        else:
            number_replays_to_generate = len(strategy.mbatch[0])
        print("Generating {} replay samples.".format(number_replays_to_generate))

        gen_data, gen_output = self.old_generator.generate(number_replays_to_generate).to(
            strategy.device
        )

        gen_data, gen_output = \
            gen_data[:number_replays_to_generate].to(strategy.device), \
            gen_output[:number_replays_to_generate].to(strategy.device)
        replay_data = gen_data

        # # get labels for replay data
        # replay_output = gen_output
        # if not self.soft_labels:
        replay_output = gen_output

        replay_labels = gen_output.argmax(dim=-1)

        # make copy of mbatch
        mbatch = deepcopy(strategy.mbatch)
        # replace mbatch with replay data, calculate loss and add to strategy.loss
        strategy.mbatch = [replay_data, replay_output, strategy.mbatch[-1]]
        strategy.forward()
        strategy.loss += self.weight_replay_loss * strategy.criterion()
        self.weight_replay_loss *= self.weight_replay_loss_factor
        # restore mbatch
        strategy.mbatch = mbatch

    def before_training_iteration(self, strategy:EqPropStrategy, **kwargs):
        """
        Generating and appending replay data to current minibatch before
        each training iteration.
        """

        # print("----------------------------------------------\n" +
        #       "CustomGenerativeReplayPlugin before_training_iteration called.\n" +
        #       "----------------------------------------------")

        if self.is_weighted_replay:
            # When using weighted loss, do not add replay data to the current minibatch
            return

        if self.untrained_solver:
            # The solver needs to be trained before labelling generated data and
            # the generator needs to be trained before we can sample.
            return

        if self.delay > strategy.clock.train_exp_iterations:
            return

        # determine how many replay data points to generate
        if self.replay_bs is not None:
            number_replays_to_generate = self.replay_bs
        else:
            number_replays_to_generate = len(strategy.mbatch[0])

        # extend X with replay data
        gen_data, gen_output, gen_data_bis, gen_pred = self.generator.generate(batch_size = number_replays_to_generate)

        gen_data, gen_output, gen_data_bis, gen_pred = \
            gen_data[:number_replays_to_generate].to(strategy.device), \
            gen_output[:number_replays_to_generate].to(strategy.device), \
            gen_data_bis[:number_replays_to_generate].to(strategy.device), \
            gen_pred[:number_replays_to_generate].to(strategy.device)

        strategy.loss += self.weight_replay_loss
        # strategy.mbatch[0] = gen_data
        # extend y with predicted labels (or mock labels if model==generator)

        if self.gen_eq_pred_ratio>0.0:
            num_lines = gen_output.shape[0]
            num_lines_from_raw_outputs = int((1-self.gen_eq_pred_ratio) * num_lines)

            # print("num_lines: {}, num_lines_from_raw_outputs: {}".format(num_lines, num_lines_from_raw_outputs))


            # Generate a random permutation of line (output vector) indices
            perm = torch.randperm(num_lines)

            # Select indices for lines from A and B
            output_indices = perm[:num_lines_from_raw_outputs]
            pred_indices = perm[num_lines_from_raw_outputs:]
            # print("output_indices: {}".format(output_indices))
            # print("pred_indices: {}".format(pred_indices))

            # Create tensor C by combining columns from A and B
            replay_input = torch.zeros_like(gen_data)
            replay_output = torch.zeros_like(gen_output)

            replay_input[output_indices,:] = gen_data[output_indices, :]
            replay_input[pred_indices,:] = gen_data_bis[pred_indices, :]
            replay_output[output_indices,:] = gen_output[output_indices, :]
            replay_output[pred_indices,:] = gen_pred[pred_indices, :]
        else:
            replay_input = gen_data
            replay_output = gen_output


        strategy.mbatch[0] = torch.cat([
            # strategy.mbatch[0].view(-1, strategy.model.get_input_dim()),
            replay_input.to(strategy.device)
        ], dim=0)

        strategy.mbatch[1] = torch.cat([
            # strategy.mbatch[1],
            replay_output.to(strategy.device)
        ], dim=0)
        # strategy.mbatch[1] = replay_output.to(strategy.device)

        # extend task id batch (we implicitley assume a task-free case)
        strategy.mbatch[-1] = torch.cat(
            [
                # strategy.mbatch[-1],
                torch.ones(gen_data.shape[0]).to(strategy.device)
                * strategy.mbatch[-1][0],
            ],
            dim=0,
        )
        #TOREMOVE
        # strategy.mbatch[-1] = torch.ones(gen_data.shape[0]).to(strategy.device) * strategy.mbatch[-1][0]

        self.weight_replay_loss
        self.weight_replay_loss *= self.weight_replay_loss_factor

        # Call plugins
        for plugin in self.plugins:
            plugin.on_generated_data(strategy, gen_data, gen_data_bis, gen_output, gen_pred)
