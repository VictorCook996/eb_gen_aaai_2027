import numpy as np
import torch

from typing import (
    Optional,
    Callable
)

from avalanche.evaluation import Metric, PluginMetric

from lib import config, CL_metrics, data
from lib.sparse_mat_hopfield_model import SparseMatHopNetAvl
from lib.logger import Logger

from lib.avalanche_custom.eqprop_strategy import EqPropStrategy
from lib import test

#%% accuracy metrics

class TaskBatchAccuracyMetric(Metric[float]):
    """
    Custom accuracy metric that can be computed at any point during training.
    This is the base metric computation class.
    """

    def __init__(self, test_stream, nb_batches=10, batch_size=256):
        """
        Initialize the metric.
        """
        self.test_task_list = []
        for experience in test_stream:
            dataloader = torch.utils.data.DataLoader(
                experience.dataset,
                batch_size=batch_size,
                shuffle=False,
                **data.DL_KWARGS
            )
            # print("len(test_loader): ", len(dataloader))
            self.test_task_list.append(dataloader)
        self.nb_batches = nb_batches
        self.nb_tasks = len(test_stream)
        self.ep_acc_lists = [[] for _ in range(self.nb_tasks)]
        self.acc_lists = [[] for _ in range(self.nb_tasks)]

    @torch.no_grad()
    def update(self, model:SparseMatHopNetAvl) -> None:
        """
        Update the metric with new predictions and ground truth.
        """
        break_i = 0
        with torch.enable_grad():
            for i, test_task in enumerate(self.test_task_list):
                correct_predictions = 0
                total_predictions = 0
                for x,y,t in test_task:
                    # print("x.shape 2: ", x.shape)

                    if break_i:=break_i+1 > self.nb_batches:
                        break_i = 0
                        break

                    model.set_C_target(None)
                    predicted_y = torch.argmax(test.predict_batch(model, x, model.dynamics), dim=1)
                    true_y = y.to(config.device)

                    correct_predictions += (predicted_y == true_y).sum().item()
                    # print("true_y.shape: ", true_y.shape)
                    total_predictions += x.shape[0]
                self.ep_acc_lists[i].append(correct_predictions / total_predictions)
        return [self.ep_acc_lists[i][-1] for i in range(self.nb_tasks)]

    def result(self) -> None:
        """
        compute the metric with new predictions and ground truth.

        Args:
            model:
        """
        for i, row in enumerate(self.ep_acc_lists):
            self.acc_lists[i] += row
        save_ep_acc_lists = self.ep_acc_lists
        self.ep_acc_lists = [[] for _ in range(self.nb_tasks)]
        return save_ep_acc_lists

    def reset(self) -> None:
        """
        Reset the metric to its initial state.
        """
        self.acc_lists = [[] for _ in range(self.nb_tasks)]

class TaskBatchAccuracyPlugin(PluginMetric[float]):
    """
    Plugin metric that integrates with Avalanche's training loop.
    This handles when and how the metric is computed and logged.
    """

    def __init__(self, test_stream, nb_batches=10, batch_size=256, update_every=4, logg:Logger=None):
        """
        Initialize the plugin metric.

        Args:
            reset_at: When to reset the metric ('stream', 'experience', 'epoch', 'iteration')
            emit_at: When to emit the metric ('stream', 'experience', 'epoch', 'iteration')
            mode: When to compute metric ('eval', 'train', 'both')
        """
        self._accuracy = TaskBatchAccuracyMetric(test_stream=test_stream, nb_batches=nb_batches, batch_size=batch_size)
        self.update_every = update_every
        self.task_index = 0
        self.epoch_index = 0
        self.batch_index = 0
        if logg is None:
            logg = Logger()
        self.logg = logg
        super().__init__()


    def before_training(self, strategy: EqPropStrategy, **kwargs):
        self._accuracy.reset()
        self.task_index = 0
        self.epoch_index = 0
        self.batch_index = 0


    def before_training_exp(self, strategy: EqPropStrategy, **kwargs):
        pass

    def before_train_dataset_adaptation(self, strategy: EqPropStrategy, **kwargs):
        pass

    def after_train_dataset_adaptation(self, strategy: EqPropStrategy, **kwargs):
        pass

    def before_training_epoch(self, strategy: EqPropStrategy, **kwargs):
        pass

    def before_training_iteration(self, strategy: EqPropStrategy, **kwargs):
        pass

    def after_training_iteration(self, strategy):
        if strategy.clock.train_exp_iterations % max(self.update_every,1) == 0:
            acc_row = self._accuracy.update(strategy.model)
            self.logg.dict_({"training/t{}_acc".format(i):val for i, val in enumerate(acc_row)})

        self.batch_index += 1

    def after_training_epoch(self, strategy: EqPropStrategy, **kwargs):
        ep_acc_lists = self._accuracy.result()
        print("epoch batch accuracy:")
        for task_id, row in enumerate(ep_acc_lists):
            print("test task {}: {}".format(task_id, row))
        self.epoch_index += 1
        self.batch_index = 0


    def after_training_exp(self, strategy: EqPropStrategy, **kwargs):
        self.task_index += 1
        self.epoch_index = 0
        self.batch_index = 0

    def after_training(self, strategy: EqPropStrategy, **kwargs):
        pass

    def result(self) -> None:
        """
        compute the metric with new predictions and ground truth.

        Args:
            model:
        """
        return self._accuracy.result()

    def reset(self) -> None:
        """
        Reset the metric to its initial state.
        """
        self.acc_lists = [[] for _ in range(self.nb_tasks)]
        return self._accuracy.reset()


    def __str__(self):
        return "TaskBatchAccuracy"


#%% Input Reconstruction

class TaskBatchAccuracyAndInputErrorMetric(Metric[float]):
    """
    Custom accuracy metric that can be computed at any point during training.
    This is the base metric computation class.
    """

    def __init__(self, test_stream, nb_batches=10, batch_size=256, pin_memory=False, num_workers=0, persistent_workers=False,
                 clamp:str="hard", input_damage_func:Optional[Callable]=lambda x:x, full_input_acc:bool=False):
        """
        Initialize the metric.
        """
        self.test_task_list = []
        print("TaskBatchAccuracyAndInputErrorMetric dataloader params:\n\tpin_memory: {}, num_workers: {}".format(pin_memory, num_workers))
        for experience in test_stream:
            dataloader = torch.utils.data.DataLoader(
                experience.dataset,
                batch_size=batch_size,
                shuffle=False,
                pin_memory=pin_memory,
                num_workers=num_workers,
                persistent_workers=persistent_workers
                )
            # print("len(test_loader): ", len(dataloader))
            self.test_task_list.append(dataloader)
        self.nb_batches = nb_batches
        self.nb_tasks = len(test_stream)
        self.ep_acc_lists = [[] for _ in range(self.nb_tasks)]
        self.acc_lists = [[] for _ in range(self.nb_tasks)]
        self.ep_err_lists = [[] for _ in range(self.nb_tasks)]
        self.err_lists = [[] for _ in range(self.nb_tasks)]

        self.clamp = clamp
        self.input_damage_func = input_damage_func
        if clamp == "hard":
            self.full_input_acc = full_input_acc
        elif clamp in ["soft", "soft_joint"]:
            self.full_input_acc = full_input_acc
        else:
            raise ValueError(f"Unknown clamp mode: {self.clamp}")


    @torch.no_grad()
    def update(self, model:SparseMatHopNetAvl, generator=None, feature_extractor=None) -> None:
        """
        Update the metric with new predictions and ground truth.
        """
        break_i = 0
        with torch.enable_grad():
            for i, test_task in enumerate(self.test_task_list):
                correct_predictions = 0
                total_predictions = 0
                accumulated_input_error = 0.0

                input_error_list = []
                for x,y,t in test_task:

                    # print("x.shape 2: ", x.shape)
                    x, y = x.to(config.device), y.to(config.device)

                    if feature_extractor is not None:
                        with torch.no_grad():
                            x = feature_extractor(x)

                    x_batch, y_batch = model.prepare_batch(x, y)

                    if break_i:=break_i+1 > self.nb_batches:
                        break_i = 0
                        break

                    model.set_C_target(None)
                    model.set_input_target(None)

                    damaged_x = self.input_damage_func(x_batch)

                    _dict = test.predict_batch(model, damaged_x, model.dynamics, return_dict=True, clamp="hard")

                    if generator is not None:
                        xhat_batch = generator(x_batch)
                        accumulated_input_error += torch.mean((xhat_batch.view(-1, model.get_input_dim()) - x_batch.view(-1, model.get_input_dim()))**2).item()
                        input_error_list.append(torch.mean((xhat_batch.view(-1, model.get_input_dim()) - x_batch.view(-1, model.get_input_dim()))**2).item())
                    else:
                        accumulated_input_error += torch.sum((_dict['end_input'] - x_batch.view(-1, model.get_input_dim()))**2).item()\
                        /max(model.state.get_nb_free_input(), 1)

                    if self.full_input_acc:
                        full_input_dict = test.predict_batch(model, x_batch, model.dynamics,
                            return_dict=True, clamp=self.clamp)
                        _dict["output"] = full_input_dict["output"]

                    predicted_y = torch.argmax(torch.nn.functional.softmax(_dict["output"], dim=1), dim=1)
                    if len(y_batch.shape)>1:
                        true_y = torch.argmax(y_batch.to(config.device), dim=1)
                    else:
                        true_y = y_batch


                    correct_predictions += (predicted_y == true_y).sum().item()
                    # print("true_y.shape: ", true_y.shape)
                    total_predictions += x_batch.shape[0]

                if accumulated_input_error == float('nan'):
                    print("accumulated_input_error: {}, len(test_task): {}, " \
                        "accumulated_input_error/len(test_task): {}"
                        .format(accumulated_input_error, len(test_task),
                                accumulated_input_error/len(test_task)))

                    print("input error list: ", input_error_list)


                self.ep_err_lists[i].append(accumulated_input_error / len(test_task))
                self.ep_acc_lists[i].append(correct_predictions / total_predictions)
        return [self.ep_err_lists[i][-1] for i in range(self.nb_tasks)], [self.ep_acc_lists[i][-1] for i in range(self.nb_tasks)]

    def result(self) -> None:
        """
        compute the metric with new predictions and ground truth.

        Args:
            model:
        """
        for i, row in enumerate(self.ep_err_lists):
            self.err_lists[i] += row
        save_ep_err_lists = self.ep_err_lists
        self.ep_err_lists = [[] for _ in range(self.nb_tasks)]

        for i, row in enumerate(self.ep_acc_lists):
            self.acc_lists[i] += row
        save_ep_acc_lists = self.ep_acc_lists
        self.ep_acc_lists = [[] for _ in range(self.nb_tasks)]

        return save_ep_err_lists, save_ep_acc_lists

    def reset(self) -> None:
        """
        Reset the metric to its initial state.
        """
        self.err_lists = [[] for _ in range(self.nb_tasks)]
        self.acc_lists = [[] for _ in range(self.nb_tasks)]

class TaskBatchAccuracyAndInputErrorPlugin(PluginMetric[float]):
    """
    Plugin metric that integrates with Avalanche's training loop.
    This handles when and how the metric is computed and logged.
    """

    def __init__(self, nb_train_tasks, nb_epochs, test_stream, nb_batches=10, batch_size=256, pin_memory=False, num_workers=0,
                 persistent_workers=False, clamp:str="hard", input_damage_func:Optional[Callable]=lambda x:x, update_every=4, logg:Logger=None,
                 full_input_acc:bool=False):
        """


        Args:

        """

        self.test_stream = test_stream

        self.acc_error = TaskBatchAccuracyAndInputErrorMetric(test_stream=test_stream, nb_batches=nb_batches, batch_size=batch_size, pin_memory=pin_memory,
                                                              num_workers=num_workers, persistent_workers=persistent_workers, clamp=clamp,
                                                              input_damage_func=input_damage_func, full_input_acc=full_input_acc)
        self.update_every = update_every
        self.task_index = 0
        self.epoch_index = 0
        self.batch_index = 0
        if logg is None:
            logg = Logger()
        self.logg = logg

        self.nb_epochs = nb_epochs
        self.nb_train_tasks = nb_train_tasks
        self.nb_test_tasks = len(test_stream)

        self.full_input_acc = full_input_acc

        self.cl_acc_conf_mat = np.zeros((self.nb_epochs, self.nb_train_tasks+1, self.nb_test_tasks))

        self.in_error_conf_mat = np.zeros((self.nb_epochs, self.nb_train_tasks+1, self.nb_test_tasks))

        super().__init__()


    def before_training(self, strategy: EqPropStrategy, **kwargs):
        self.acc_error.reset()
        self.task_index = 0
        self.epoch_index = 0
        self.batch_index = 0

        self.cl_acc_conf_mat = np.zeros((self.nb_epochs, self.nb_train_tasks+1, self.nb_test_tasks))

        self.in_error_conf_mat = np.zeros((self.nb_epochs, self.nb_train_tasks+1, self.nb_test_tasks))

        for i, dataloader in enumerate(self.acc_error.test_task_list):
            res_dict =  test.test(strategy.model, dataloader, dynamics=strategy.model.dynamics,
                                    return_dict = True, feature_extractor=strategy.feature_extractor)

            self.cl_acc_conf_mat[:,0,i] = res_dict["class_accuracy"]


    def before_training_exp(self, strategy: EqPropStrategy, **kwargs):
        pass

    def before_train_dataset_adaptation(self, strategy: EqPropStrategy, **kwargs):
        pass

    def after_train_dataset_adaptation(self, strategy: EqPropStrategy, **kwargs):
        pass

    def before_training_epoch(self, strategy: EqPropStrategy, **kwargs):
        pass

    def before_training_iteration(self, strategy: EqPropStrategy, **kwargs):
        pass

    def after_training_iteration(self, strategy):
        if hasattr(strategy, "generator"):
            generator = strategy.generator
        else:
            generator = None
        if strategy.clock.train_exp_iterations % max(self.update_every,1) == 0:

            in_err_row, acc_row = self.acc_error.update(strategy.model, generator, feature_extractor=strategy.feature_extractor)
            self.logg.dict_({"training/t{}_in_error".format(i):val for i, val in enumerate(in_err_row)},
                          commit=False)
            self.logg.dict_({"training/t{}_acc".format(i):val for i, val in enumerate(acc_row)},
                          commit=False)
            if self.logg.mode == "none":
                print("batch {} training metrics :".format(self.batch_index))
                print("     input error:", ["t{}: {}".format(i, val) for i, val in enumerate(in_err_row)])
                print("     accuracy:", ["t{}: {}".format(i, val) for i, val in enumerate(acc_row)])

        self.batch_index += 1

    def after_training_epoch(self, strategy: EqPropStrategy, **kwargs):
        res = self.result()
        ep_err_lists, ep_acc_lists = res[0], res[1]

        print("epoch batch training metrics:")
        print("    input error:", ["t{}: {}".format(i, val) for i, val in enumerate(ep_err_lists)])
        print("    accuracy:", ["t{}: {}".format(i, val) for i, val in enumerate(ep_acc_lists)])

        self.in_error_conf_mat[self.epoch_index, self.task_index+1, :] = \
            [ep_err_lists[i][-1] for i in range(len(ep_err_lists))]

        in_error_dict = CL_metrics.CL_metrics(self.in_error_conf_mat[self.epoch_index], train_task_index=self.task_index,
                                               dict_b=True, metric_name="in_err")

        self.logg.dict_({"test/"+k:v for k,v in in_error_dict.items()},
                          commit=False)



        # strategy.eval(self.test_stream)
        # metric_dict = strategy.evaluator.get_all_metrics()
        # for j in range(len(self.test_stream)):
        #     self.cl_acc_conf_mat[self.epoch_index, self.task_index+1, j] =\
        #         metric_dict["Top1_Acc_Exp/eval_phase/test_stream/Task000/Exp00{}".format(j)][1][-1]

        # self.cl_acc_conf_mat[self.epoch_index, self.task_index+1, :] = \
        #     [ep_acc_lists[i][-1] for i in range(len(ep_acc_lists))]

        self.cl_acc_conf_mat[self.epoch_index, self.task_index+1, :] = \
            [ep_acc_lists[i][-1] for i in range(len(ep_acc_lists))]

        cl_acc_dict = CL_metrics.CL_metrics(self.cl_acc_conf_mat[self.epoch_index], train_task_index=self.task_index,
                                               dict_b=True, metric_name="acc")

        self.logg.dict_({"test/"+k:v for k,v in cl_acc_dict.items()},
                          commit=False)

        if self.logg.mode == "none":
            print("test continual metrics:")
            print("    input error:", ["{}: {}".format(k, v) for k,v in cl_acc_dict.items()])
            print("    accuracy:", ["{}: {}".format(k, v) for k,v in cl_acc_dict.items()])


        # report average accuracy, learning accuracy and average input error from in_error_dict and cl_acc_dict

        self.logg.ray_report({"average_acc": cl_acc_dict["average_acc"],
                              "learning_acc": cl_acc_dict["learning_acc"],
                              "average_in_err": in_error_dict["average_in_err"]},
                             commit=True)

        self.epoch_index += 1
        self.batch_index = 0




    def after_training_exp(self, strategy: EqPropStrategy, **kwargs):
        self.task_index += 1
        self.epoch_index = 0
        self.batch_index = 0

    def after_training(self, strategy: EqPropStrategy, **kwargs):
        pass


    def result(self) -> None:
        """
        compute the metric with new predictions and ground truth.

        Args:
            model:
        """
        return self.acc_error.result()

    def reset(self) -> None:
        """
        Reset the metric to its initial state.
        """
        self.acc_error.reset()

    def __str__(self):
        return "TaskBatchAccuracy And InputError"

#%% Offline input reconstruction and accuracy


class OfflineBatchAccuracyAndInputErrorMetric(Metric[float]):
    """
    Custom accuracy metric that can be computed at any point during training.
    This is the base metric computation class.
    """

    def __init__(self, experience, nb_batches=10, batch_size=256, pin_memory=False, num_workers=0, persistent_workers=False,
                 clamp:str="hard", input_damage_func:Optional[Callable]=lambda x:x, full_input_acc:bool=False):
        """
        Initialize the metric.
        """
        self.test_task = torch.utils.data.DataLoader(
                experience.dataset,
                batch_size=batch_size,
                shuffle=False,
                pin_memory=pin_memory,
                num_workers=num_workers,
                persistent_workers=persistent_workers
            )

        self.nb_batches = nb_batches
        self.ep_acc_list = []
        self.acc_list = []
        self.acc_best = 0
        self.ep_err_list = []
        self.err_list = []
        self.in_error_best = np.inf
        self.clamp = clamp
        self.input_damage_func = input_damage_func
        if clamp == "hard":
            self.full_input_acc = full_input_acc
        elif clamp in ["soft", "soft_joint"]:
            self.full_input_acc = True
        else:
            raise ValueError(f"Unknown clamp mode: {self.clamp}")


    @torch.no_grad()
    def update(self, model:SparseMatHopNetAvl, generator=None, feature_extractor=None) -> None:
        """
        Update the metric with new predictions and ground truth.
        """
        break_i = 0
        with torch.enable_grad():

            correct_predictions = 0
            total_predictions = 0
            accumulated_input_error = 0.0

            input_error_list = []
            for x,y,t in self.test_task:

                x, y = x.to(config.device), y.to(config.device)


                if feature_extractor is not None:
                    with torch.no_grad():
                        x = feature_extractor(x)

                x_batch, y_batch = model.prepare_batch(x, y)

                if break_i:=break_i+1 > self.nb_batches:
                    break_i = 0
                    break

                model.set_C_target(None)
                model.set_input_target(None)

                damaged_x = self.input_damage_func(x)

                # if "soft" in self.clamp:
                #     damaged_x = torch.where(torch.isnan(damaged_x), (2*torch.rand_like(damaged_x)-1), damaged_x)
                # _dict = test.predict_batch(model, damaged_x, model.dynamics, return_dict=True, clamp=self.clamp)

                _dict = test.predict_batch(model, damaged_x, model.dynamics, return_dict=True, clamp="hard")

                if generator is not None:
                    xhat_batch = generator(x_batch)
                    accumulated_input_error += torch.mean((xhat_batch.view(-1, model.get_input_dim()) - x_batch.view(-1, model.get_input_dim()))**2).item()
                    input_error_list.append(torch.mean((xhat_batch.view(-1, model.get_input_dim()) - x_batch.view(-1, model.get_input_dim()))**2).item())
                else:
                    accumulated_input_error += torch.sum((_dict['end_input'] - x_batch.view(-1, model.get_input_dim()))**2).item()\
                    /max(model.state.get_nb_free_input(), 1)

                if self.full_input_acc:
                    full_input_dict = test.predict_batch(model, x_batch, model.dynamics, return_dict=True, clamp=self.clamp)
                    _dict["output"] = full_input_dict["output"]

                predicted_y = torch.argmax(torch.nn.functional.softmax(_dict["output"], dim=1), dim=1)
                if len(y_batch.shape)>1:
                    true_y = torch.argmax(y_batch.to(config.device), dim=1)
                else:
                    true_y = y_batch


                correct_predictions += (predicted_y == true_y).sum().item()
                # print("true_y.shape: ", true_y.shape)
                total_predictions += x.shape[0]

            accuracy = correct_predictions / total_predictions
            input_error = accumulated_input_error / len(self.test_task)
            if accuracy > self.acc_best:
                self.acc_best = accuracy
            if input_error < self.in_error_best:
                self.in_error_best = input_error

            self.ep_err_list.append(input_error)
            self.ep_acc_list.append(accuracy)
        return self.ep_err_list[-1], self.ep_acc_list[-1]

    def result(self) -> None:
        """
        compute the metric with new predictions and ground truth.

        Args:
            model:
        """

        self.err_list += self.ep_err_list
        save_ep_err_list = self.ep_err_list
        self.ep_err_list = []

        self.acc_list += self.ep_acc_list
        save_ep_acc_list = self.ep_acc_list
        self.ep_acc_list = []

        return save_ep_err_list, save_ep_acc_list

    def reset(self) -> None:
        """
        Reset the metric to its initial state.
        """
        self.err_list = []
        self.acc_list = []
        self.acc_best = 0
        self.in_error_best = np.inf



class OfflineBatchAccuracyInputErrorPlugin(PluginMetric[float]):
    """
    Plugin metric that integrates with Avalanche's training loop.
    This handles when and how the metric is computed and logged.
    """

    def __init__(self, nb_epochs, experience, nb_batches=10, batch_size=256, pin_memory=False, num_workers=0,
                 persistent_workers=False, clamp:str="hard", input_damage_func:Optional[Callable]=lambda x:x,
                 update_every=4, logg:Logger=None, full_input_acc:bool=False):
        """


        Args:

        """

        self.experience = experience

        self.acc_error = OfflineBatchAccuracyAndInputErrorMetric(experience=experience, nb_batches=nb_batches, batch_size=batch_size, pin_memory=pin_memory,
                                                              num_workers=num_workers, persistent_workers=persistent_workers, clamp=clamp,
                                                              input_damage_func=input_damage_func, full_input_acc=full_input_acc)
        self.update_every = update_every
        self.task_index = 0
        self.epoch_index = 0
        self.batch_index = 0
        if logg is None:
            logg = Logger()
        self.logg = logg

        self.nb_epochs = nb_epochs

        self.full_input_acc = full_input_acc

        super().__init__()


    def before_training(self, strategy: EqPropStrategy, **kwargs):
        self.acc_error.reset()
        self.task_index = 0
        self.epoch_index = 0
        self.batch_index = 0

        in_err, acc = self.acc_error.update(strategy.model, feature_extractor=strategy.feature_extractor)

        self.logg.dict_({"val/in_error":in_err, "val/acc":acc},
                          commit=False)
        if self.logg.mode == "none":
            print("batch {} val metrics :".format(self.batch_index))
            print("     input error:", in_err, ",\taccuracy:", acc)



    def before_training_exp(self, strategy: EqPropStrategy, **kwargs):
        pass

    def before_train_dataset_adaptation(self, strategy: EqPropStrategy, **kwargs):
        pass

    def after_train_dataset_adaptation(self, strategy: EqPropStrategy, **kwargs):
        pass

    def before_training_epoch(self, strategy: EqPropStrategy, **kwargs):
        pass

    def before_training_iteration(self, strategy: EqPropStrategy, **kwargs):
        pass

    def after_training_iteration(self, strategy):
        if strategy.clock.train_exp_iterations % max(self.update_every,1) == 0:

            in_err, acc = self.acc_error.update(strategy.model, feature_extractor=strategy.feature_extractor)
            self.logg.dict_({"val/in_error":in_err, "val/acc":acc, "val/acc_best":self.acc_error.acc_best, "val/in_error_best":self.acc_error.in_error_best},
                          commit=False)
            if self.logg.mode == "none":
                print("batch {} val metrics :".format(self.batch_index))
                print("     input error:", in_err, ",\taccuracy:", acc)

        self.batch_index += 1

    def after_training_epoch(self, strategy: EqPropStrategy, **kwargs):
        res = self.result()
        ep_err_list, ep_acc_list = res[0], res[1]

        print("epoch batch val metrics:")
        print("    input error:", ep_err_list)
        print("    accuracy:", ep_acc_list)


        # strategy.eval(self.test_stream)
        # metric_dict = strategy.evaluator.get_all_metrics()
        # for j in range(len(self.test_stream)):
        #     self.cl_acc_conf_mat[self.epoch_index, self.task_index+1, j] =\
        #         metric_dict["Top1_Acc_Exp/eval_phase/test_stream/Task000/Exp00{}".format(j)][1][-1]


        self.epoch_index += 1
        self.batch_index = 0

    def after_training_exp(self, strategy: EqPropStrategy, **kwargs):
        self.task_index += 1
        self.epoch_index = 0
        self.batch_index = 0

    def after_training(self, strategy: EqPropStrategy, **kwargs):
        pass


    def result(self) -> None:
        """
        compute the metric with new predictions and ground truth.

        Args:
            model:
        """
        return self.acc_error.result()

    def reset(self) -> None:
        """
        Reset the metric to its initial state.
        """
        self.acc_error.reset()

    def __str__(self):
        return "TaskBatchAccuracy And InputError"

OfflineValBatchAccuracyInputErrorPlugin = OfflineBatchAccuracyInputErrorPlugin
