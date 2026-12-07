from copy import deepcopy
import numpy as np
import torch

from typing import TypeVar, Union, Iterable

from lib import config
from lib.ep_trainer import BatchResult, EqPropTrainer
from lib.relax_time import RelaxTimes

from avalanche.training import Naive
from avalanche.core import BasePlugin

from avalanche.training.templates.base import _experiences_parameter_as_iterable

from lib.flags_dataclass import EnergyElem

from avalanche.benchmarks import CLExperience, CLStream

from lib.sparse_mat_hopfield_model import SparseMatHopNetAvl

from lib.logger import Logger

from avalanche.training.templates.base import _group_experiences_by_stream


from typing import Tuple

from lib.data.utils import _one_hot

from lib.sample_selection import (
    ClassBalancedSelector, FitnessBasedCBSelector, EnergyBasedCBSelector, CertaintyBasedCBSelector, NaiveSelector, \
    EnergyBasedSelector, CertaintyBasedSelector
    )

import time

from lib.sample_generation import gen_ps

TExperienceType = TypeVar("TExperienceType", bound=CLExperience)
TPluginType = TypeVar("TPluginType", bound=BasePlugin, contravariant=True)


class EqPropStrategy(Naive):
    """Avalanche outer loop with EP or implicit minibatch updates.

    The supplied trainer owns the model, optimizer, and batch-training settings.
    Avalanche retains experiences, epochs, replay, and evaluation.
    Standard loss/backward-modifying Avalanche plugins are not supported here.
    """

    def __init__(
        self,
        *,
        trainer: EqPropTrainer,
        criterion,
        train_mb_size: int = 256,
        eval_mb_size: int = 256,
        device=config.device,
        train_epochs: int = 1,
        langevin_noise: float = 0.0,
        gen_chain_len: int = 1,
        gen_relax_tol: float = -1.0,
        gen_n_relax: int = 500,
        gen_in_beta_ratio: float = 1.0,
        logg: Logger = None,
        update_every=10,
        dyn_beta_mode="none",
        dyn_beta_factor=None,
        feature_extractor: torch.nn.Module = None,
        gen_eq_outputs=False,
        sample_selector="class_balanced",
        dl_params,
        seen_classes=[],
        nb_seen_classes=0,
        hard_label_prop=0.0,
        prob_label_prop=0.0,
        class_prototypes=None,
        **kwargs,
    ):
        if not isinstance(trainer, EqPropTrainer):
            raise TypeError("trainer must be an EqPropTrainer instance")
        if trainer.scheduler is not None:
            raise ValueError("Use an Avalanche scheduler plugin; the trainer's fit() loop is not used")
        self.trainer = trainer
        self.training_method = "ep" if isinstance(trainer, EqPropTrainer) else "implicit"
        self.batch_result = None
        self.batch_metrics = {}
        super().__init__(
            model=trainer.model,
            train_mb_size=train_mb_size,
            eval_mb_size=eval_mb_size,
            optimizer=trainer.w_optimizer,
            criterion=criterion,
            train_epochs=train_epochs,
            **kwargs,
        )

        self.dl_params = dl_params

        self.model: SparseMatHopNetAvl

        self.feature_extractor = feature_extractor

        self.dyn_beta_mode = dyn_beta_mode
        self.dyn_beta_factor = dyn_beta_factor


        if logg is None:
            logg = Logger()

        self.logg = logg

        self.update_every = update_every

        self.device = device

        self.relax_times = RelaxTimes()

        self.neg_E_diff, self.free_E_diff, self.pos_E_diff = None, None, None

        self.free_E, self.pos_E, self.neg_E = None, None, None

        self.avg_w_grad, self.avg_neg_grad, self.avg_pos_grad, self.avg_free_grad = (None,None,None,None,)

        self.batch_acc = None
        self.batch_in_error = None
        self.batch_loss = None
        self.batch_true_loss = None


        self.langevin_noise = langevin_noise
        self.gen_chain_len = gen_chain_len
        self.gen_relax_tol = gen_relax_tol
        self.gen_eq_outputs = gen_eq_outputs
        self.gen_in_beta_ratio = gen_in_beta_ratio
        self.sample_selector = sample_selector

        self.gen_n_relax = gen_n_relax

        self.device = config.device

        self.seen_classes = seen_classes
        self.nb_seen_classes = nb_seen_classes

        self.hard_label_prop = hard_label_prop
        self.prob_label_prop = prob_label_prop

        self.class_prototypes = class_prototypes

    def make_train_dataloader(self, **kwargs):
        # We ignore the incoming kwargs that might be bleeding from the template
        # and use our stored clean parameters.
        super().make_train_dataloader(**self.dl_params, **kwargs)

    def _unpack_minibatch(self):
        """Check if the current mini-batch has 3 components."""
        mbatch = self.mbatch
        assert mbatch is not None

        if isinstance(mbatch, tuple):
            mbatch = list(mbatch)
            self.mbatch = mbatch

        # for i in range(len(mbatch)):
        #     mbatch[i] = mbatch[i].to(self.device, non_blocking=True)  # type: ignore
        mbatch[0], mbatch[1], mbatch[2] = (
            mbatch[0].to(self.device),
            mbatch[1].to(self.device),
            mbatch[2].to(self.device),
        )

        with torch.no_grad():
            if self.feature_extractor is not None:
                mbatch[0] = self.feature_extractor(mbatch[0])

            if len(mbatch[1].shape) == 1:
                mbatch[1] = torch.nn.functional.one_hot(
                    mbatch[1], num_classes=self.model.get_output_dim()
                )

    def copy(self):
        model_copy = self.model.copy()
        optimizer_copy = type(self.optimizer)(
            model_copy.static_parameters(), **self.optimizer.defaults
        )
        trainer_copy = deepcopy(self.trainer, memo={
            id(self.trainer.model): model_copy,
            id(self.trainer.w_optimizer): optimizer_copy,
            id(self.trainer.state): type(self.trainer.state)(),
        })
        trainer_copy.stop_training = trainer_copy._in_fit = False
        trainer_copy._epochs_completed = 0
        criterion_copy = deepcopy(self._criterion)
        return self.__class__(
            trainer=trainer_copy,
            criterion=criterion_copy,
            train_mb_size=self.train_mb_size,
            eval_mb_size=self.eval_mb_size,
            device=self.device,

            train_epochs=self.train_epochs,

            langevin_noise=self.langevin_noise,
            gen_chain_len=self.gen_chain_len,
            gen_relax_tol=self.gen_relax_tol,
            gen_n_relax=self.gen_n_relax,
            gen_in_beta_ratio=self.gen_in_beta_ratio,

            logg=self.logg,
            update_every=self.update_every,

            dyn_beta_mode=self.dyn_beta_mode,
            dyn_beta_factor=self.dyn_beta_factor,
            feature_extractor=deepcopy(self.feature_extractor),
            gen_eq_outputs=self.gen_eq_outputs,
            sample_selector=self.sample_selector,
            dl_params=self.dl_params,
            seen_classes=self.seen_classes,
            nb_seen_classes=self.nb_seen_classes,
            hard_label_prop=self.hard_label_prop,
            prob_label_prop=self.prob_label_prop,
            class_prototypes=self.class_prototypes,

        )

    def make_class_prototypes(self, experiences):
        # make class prototypes
        labels = []
        for experience in experiences:
            labels += [int(label) for label in torch.tensor(experience.classes_in_this_experience).unique()]

        num_classes = len(labels)
        with torch.no_grad():
            dataloaders = [torch.utils.data.DataLoader(exp.dataset, batch_size=self.model.get_batch_size(), shuffle=False) for exp in experiences]

            if self.feature_extractor is not None:
                data_input_example = self.feature_extractor(next(iter(dataloaders[0]))[0].to(config.device))
            else:
                data_input_example = next(iter(dataloaders[0]))[0].flatten(1).to(config.device)
            self.class_prototypes = {i: torch.zeros_like(data_input_example, device=config.device) for i in range(num_classes)}
            class_counts = {i: 0 for i in range(num_classes)}

            for i, dataloader in enumerate(dataloaders):
                print("Computing Experience ", i, " prototype")

                # Compute mean for each class
                for images, labels, *_ in dataloader:
                    if self.feature_extractor is not None:
                        features = self.feature_extractor(images.to(config.device))
                    else:
                        features = images.flatten(1).to(config.device)
                    for feat, label in zip(features, labels):
                        label = torch.argmax(label)
                        # print(label.item())
                        # print("feat nan:", torch.isnan(feat).any())
                        self.class_prototypes[label.item()] += feat.squeeze()  # Remove channel dim if needed
                        class_counts[label.item()] += 1

        # Normalize by class counts
        for label in self.class_prototypes:
            self.class_prototypes[label] /= class_counts[label]
            self.class_prototypes[label] = self.class_prototypes[label].to(config.device)

    def train(self, experiences, eval_streams=None):
        print("Starting EqPropStrategy training...")
        self.is_training = True
        self._stop_training = False

        self.model.train()
        self.model.to(self.device)

        # Normalize training and eval data.
        experiences_list: Iterable[TExperienceType] = (
            _experiences_parameter_as_iterable(experiences)
        )

        if eval_streams is None:
            eval_streams = [experiences_list]

        self._eval_streams = _group_experiences_by_stream(eval_streams)
        print("before training")
        self._before_training()
        self.logg.dict_({}, commit=True)
        # print(len(experiences))

        if self.gen_in_beta_ratio != 0:
            self.make_class_prototypes(experiences)

        self.seen_classes = []
        self.nb_seen_classes = 0

        for i, self.experience in enumerate(experiences):
            print("before training exp")
            self._before_training_exp()

            self.logg.dict_({}, commit=True)
            self.seen_classes += [int(label) for label in torch.tensor(self.experience.classes_in_this_experience).unique()]
            self.nb_seen_classes = len(self.seen_classes)
            self._train_exp(self.experience, eval_streams)
            self._after_training_exp()
            self.logg.dict_({}, commit=True)


        self._after_training()

        self.replay_size_index = 0

        self.logg.dict_({}, commit=True)
        self._train_cleanup()
        self.is_training = False

    def _train_exp(self, experience: CLExperience, eval_streams=None, **kwargs):
        """Training loop over a single Experience object.

        :param experience: CL experience information.
        :param eval_streams: list of streams for evaluation.
            If None: use the training experience for evaluation.
            Use [] if you do not want to evaluate during training.
        :param kwargs: custom arguments.
        """
        print(f"Training on {experience.current_experience}th experience...")
        if eval_streams is None:
            eval_streams = [experience]
        for i, exp in enumerate(eval_streams):
            if not isinstance(exp, Iterable):
                eval_streams[i] = [exp]
        for i in range(self.train_epochs):
            self._before_training_epoch(**kwargs)
            self.logg.dict_({}, commit=True)

            if self._stop_training:  # Early stopping
                self._stop_training = False
                break

            print(f"  Epoch {i + 1}/{self.train_epochs}")
            self.training_epoch(**kwargs)

            self._after_training_epoch(**kwargs)
            self.logg.dict_({}, commit=True)

    def training_epoch(self, **kwargs):
        self.model.train(True)
        print("  Training epoch...")
        for batch_idx, self.mbatch in enumerate(self.dataloader):
            if self._stop_training:
                break

            self._unpack_minibatch()
            self._before_training_iteration(**kwargs)

            self.loss = self._make_empty_loss()
            # print("in EqPropStrategy strategy.mbatch[0].shape before:", self.mbatch[0].shape)
            self.loss = self.training_step(self.mbatch, **kwargs)

            # if self.loss is not None:

            # 🔑 Call after-training-iteration so metrics get updated
            # print("\n self.mb_output{}\n".format(self.mb_output))
            self._after_training_iteration(**kwargs)

            if self.clock.train_exp_iterations % max(self.update_every, 1) == 0:
                self.logg.dict_({}, commit=True)

    @property
    def forward_relax_time(self):
        return self.relax_times.forward

    @property
    def free_relax_time(self):
        return self.relax_times.free

    @property
    def nudge_relax_time(self):
        return self.relax_times.nudge

    @property
    def gen_relax_time(self):
        return self.relax_times.gen

    def training_step(self, batch, **kwargs):
        x, y, t = batch
        # Avalanche may adapt/replace the model or optimizer between experiences.
        self.trainer.model = self.model
        self.trainer.w_optimizer = self.optimizer
        self.batch_result = self.trainer.train_batch(x, y)
        self._publish_batch_result(self.batch_result)
        return self.loss

    @torch.no_grad()
    def _publish_batch_result(self, result):
        output = result.output
        if output is None:
            raise RuntimeError("The trainer did not return minibatch predictions")
        self.mb_output = output
        if isinstance(result, BatchResult):
            values = result.as_dict()
        else:
            values = {**result.metrics, "loss": result.loss.item()}
            if self.trainer.train_output and result.y_batch is not None:
                labels = result.y_batch.argmax(dim=1) if result.y_batch.ndim > 1 else result.y_batch
                values["batch_acc"] = result.output.argmax(dim=1).eq(labels).float().mean().item()
            error = self.model.get_input_state() - result.x_batch
            values["input_error"] = error.square().sum().item() / max(self.model.get_nb_free_input(), 1)

        self.batch_metrics = {key: value for key, value in values.items() if key not in ("output", "true")}
        # Missing phase measurements are cleared, never copied from another batch
        # or fabricated for a trainer that has no nudged phase.
        for attribute, key in (

            ("neg_E_diff", "neg_E_diff"), ("free_E_diff", "free_E_diff"), ("pos_E_diff", "pos_E_diff"),
            ("free_E", "free_E"), ("pos_E", "pos_E"), ("neg_E", "neg_E"),
            ("avg_w_grad", "avg_w_grad"), ("avg_neg_grad", "avg_neg_grad"),
            ("avg_pos_grad", "avg_pos_grad"), ("avg_free_grad", "avg_free_grad"),
            ("batch_acc", "batch_acc"), ("batch_in_error", "input_error"),
            ("batch_loss", "loss"), ("batch_true_loss", "true_loss"),
        ):
            setattr(self, attribute, values.get(key))
        self.relax_times.merge(result.relax_times)
        # Observation only: trainers have already computed and applied gradients.
        if self.batch_loss is None:
            raise ValueError("The trainer must provide a loss metric; enable EP metrics or supply a loss callback")
        self.loss = torch.as_tensor(self.batch_loss, device=output.device).detach()

    def _eval_exp(self, **kwargs):
        """Override to remove torch.no_grad"""
        self.model.eval()  # still set eval mode (BN, dropout, etc.)
        dataloader = torch.utils.data.DataLoader(
            self.experience.dataset,
            batch_size=self.eval_mb_size,
            shuffle=False,
        )
        self.model.set_input_target(None)
        self.model.set_output_target(None)
        for self.mbatch in dataloader:  # Use self.mbatch directly
            self._unpack_minibatch()  # This sets mb_x, mb_y, mb_task_id
            self._before_eval_iteration(**kwargs)

            x, y = self.mb_x, self.mb_y
            x, y = x.to(self.device), y.to(self.device)

            self.mb_output = self.model(x)

            # ⚡ NOTE: no `torch.no_grad()` here!
            # self.mb_output = self.model.forward(self.mb_x)

            self.evaluator.after_eval_iteration(strat=self)

    def eval(self, experiences: Union[TExperienceType, CLStream[TExperienceType]], **kwargs):
        """
        Evaluate the current model on a series of experiences and
        returns the last recorded value for each metric.

        :param exp_list: CL experience information.
        :param kwargs: custom arguments.

        :return: dictionary containing last recorded value for
            each metric name
        """
        if not self._distributed_check:
            # Checks if the strategy elements are compatible with
            # distributed training
            self._check_distributed_training_compatibility()
            self._distributed_check = True

        # eval can be called inside the train method.
        # Save the shared state here to restore before returning.
        prev_train_state = self._save_train_state()
        self.is_training = False
        self.model.eval()

        experiences_list: Iterable[TExperienceType] = (
            _experiences_parameter_as_iterable(experiences)
        )

        self.current_eval_stream = experiences_list

        self._before_eval(**kwargs)
        for self.experience in experiences_list:
            self._before_eval_exp(**kwargs)
            self._eval_exp(**kwargs)
            self._after_eval_exp(**kwargs)

        self._after_eval(**kwargs)
        self._eval_cleanup()

        # restore previous shared state.
        self._load_train_state(prev_train_state)

    def generate(self, batch_size, condition=None):
        """
        Lets the generator sample random samples.
        Output is either a single sample or, if provided,
        a batch of samples of size "batch_size"

        :param batch_size: Number of samples to generate
        :param condition: Possible condition for a conditional generator
                          (e.g. a class label)
        """

        # Calculate number of relaxations needed to reach batch_size with gen_chain_len samples taken per relaxation
        nb_relaxations = (batch_size // self.gen_chain_len) + 1

        # nb_relaxations = self.model.get_batch_size()
        # print("nb_relaxations 2: ", nb_relaxations)

        output_clamp = ["soft", "hard"][1]

        if condition is not None:
            raise NotImplementedError("Conditional generation not implemented yet.")

        if self.class_prototypes is not None:
            proto_vec_list = []
            vec_per_class = nb_relaxations // max(self.nb_seen_classes, 1) + 1

            for c in self.seen_classes:
                proto_vec_list.append(self.class_prototypes[c][0].broadcast_to(vec_per_class, *self.class_prototypes[c][0].shape))

            indices = torch.randperm(nb_relaxations)
            input_target = torch.cat(proto_vec_list)[indices]
        else:
            input_target = None

        # input_vec = torch.full((batch_size, self.model.get_input_dim()), float('nan'), device=config.device)
        input_vec = torch.full(
            (nb_relaxations, self.model.get_input_dim()),
            float("nan"),
            device=config.device,
        )

        saved_in_beta = self.model.get_in_beta()

        self.model.set_input_beta((saved_in_beta or 1.0) * self.gen_in_beta_ratio)

        # if self.clock.train_exp_counter == 1:
        #     print("self.clock.train_exp_counter: ",self.clock.train_exp_counter, "self.seen_classes[2:]: ", self.seen_classes[2:])
        #     selector_classes = self.seen_classes[2:]
        selector_classes = self.seen_classes

        if self.sample_selector == "naive":
            selector = NaiveSelector(
                list(range(self.model.get_output_state().shape[1])),
                final_sample_size=batch_size,
            )
        elif self.sample_selector == "energy_min":
            selector = EnergyBasedSelector(
                list(range(self.model.get_output_state().shape[1])),
                final_sample_size=batch_size,
                mode="min",
            )
        elif self.sample_selector == "energy_max":
            selector = EnergyBasedSelector(
                list(range(self.model.get_output_state().shape[1])),
                final_sample_size=batch_size,
                mode="max",
            )
        elif self.sample_selector == "certainty_min":
            selector = CertaintyBasedSelector(
                selector_classes,
                final_sample_size=batch_size // len(selector_classes),
                mode="min",
            )
        elif self.sample_selector == "certainty_max":
            selector = CertaintyBasedSelector(
                selector_classes,
                final_sample_size=batch_size // len(selector_classes),
                mode="max",
            )
        elif self.sample_selector == "class_balanced":
            selector = ClassBalancedSelector(
                selector_classes,
                max_pile_size=batch_size // len(selector_classes),
            )
        elif self.sample_selector == "energy_min_cb":
            selector = EnergyBasedCBSelector(
                selector_classes,
                max_pile_size=batch_size // len(selector_classes),
                mode="min",
            )
        elif self.sample_selector == "energy_max_cb":
            selector = EnergyBasedCBSelector(
                selector_classes,
                max_pile_size=batch_size // len(selector_classes),
                mode="max",
            )
        elif self.sample_selector == "certainty_min_cb":
            selector = CertaintyBasedCBSelector(
                selector_classes,
                max_pile_size=batch_size // len(selector_classes),
                mode="min",
            )
        elif self.sample_selector == "certainty_max_cb":
            selector = CertaintyBasedCBSelector(
                selector_classes,
                max_pile_size=batch_size // len(selector_classes),
                mode="max",
            )
        else:
            raise ValueError(f"Unknown sample selector: {self.sample_selector}")

        # print("gen_ps start")
        E_mat_dict, _, gen_data, gen_output, gen_data_bis, gen_preds, _ = gen_ps(
            self.model,
            state_range=self.model.get_state_range(),
            input_vec=input_vec,
            input_target=input_target,
            e_flag=EnergyElem.NEWFULL,
            output_target=None,
            verbose=0,
            noise_sigma=self.langevin_noise,
            nb_save_per_run=self.gen_chain_len,
            tol=self.gen_relax_tol,
            n_relax=self.gen_n_relax,
            selector=selector,
            # selector_args={"debug":True}
        )

        if self.clock.train_exp_iterations % max(self.update_every, 1) == 0:
            self.logg.dict_(
                {"internals/training/gen_relax_time": self.model.relax_time},
                commit=False,
            )

        self.relax_times.record("gen", self.model.relax_time)

        # print("gen_ps end")

        self.model.set_input_target(None)

        self.model.set_input_beta(saved_in_beta)

        if self.clock.train_exp_iterations % max(self.update_every, 1) == 0:
            self.logg.dict_(
                {"internals/training/gen_relax_time": self.model.relax_time},
                commit=False,
            )

        self.relax_times.record("gen", self.model.relax_time)



        perm = torch.randperm(len(gen_data))
        gen_data = gen_data[perm]
        gen_output = gen_output[perm]

        perm = torch.randperm(len(gen_data_bis))
        gen_data_bis = gen_data_bis[perm]
        gen_preds = gen_preds[perm]

        num_classes = gen_output.shape[1]

        gen_probs = torch.nn.functional.softmax(gen_output, dim=-1)
        gen_pred_probs = torch.nn.functional.softmax(gen_preds, dim=-1)

        gen_label = _one_hot(gen_output.argmax(1), num_classes=num_classes)
        gen_pred_label = _one_hot(gen_preds.argmax(1), num_classes=num_classes)


        rand_mat = torch.rand((gen_output.shape[0], 1), device=config.device).broadcast_to((gen_output.shape[0], num_classes))
        rand_mat_preds = torch.rand((gen_preds.shape[0], 1), device=config.device).broadcast_to((gen_preds.shape[0], num_classes))

        if self.hard_label_prop > 0.0:
            gen_output = torch.where(rand_mat > self.hard_label_prop, gen_output, gen_label)
            gen_preds = torch.where(rand_mat_preds > self.hard_label_prop, gen_preds, gen_pred_label)
        elif self.prob_label_prop > 0.0:
            print(self.prob_label_prop)
            gen_output = torch.where(rand_mat > self.prob_label_prop, gen_output, gen_probs)
            gen_preds = torch.where(rand_mat_preds > self.prob_label_prop, gen_preds, gen_pred_probs)

        return gen_data, gen_output, gen_data_bis, gen_preds
