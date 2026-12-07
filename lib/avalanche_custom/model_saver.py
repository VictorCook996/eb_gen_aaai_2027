import os
from avalanche.core import BasePlugin
from lib.avalanche_custom.eqprop_strategy import EqPropStrategy
import math

class ModelSaverPlugin(BasePlugin):
    def __init__(self, save_folder="saved_models/tmp", save_at="task_end", x:int=None):
        """
        save_at: choose in ["x_times_every_ep", "every_x_batch", "epoch_end", "task_end"]
        """
        super().__init__()
        self.save_folder = save_folder
        if self.save_folder is None:
            self.save_at = None
        else:
            if not os.path.exists(self.save_folder):
                os.makedirs(self.save_folder, exist_ok=True)
            self.save_at = save_at

        assert save_at in ["x_times_every_ep", "every_x_batch", "epoch_end", "task_end"]
        assert (not (save_at=="every_x_batch" or save_at=="x_times_every_ep")) or (isinstance(x,int) and x>0)

        self.x = x

        print("save_folder: ", self.save_folder)



    def before_training(self, strategy: EqPropStrategy, *args, **kwargs):
        """Creates the save folder if it does not exist."""
        inner_folder = "untrained"
        if self.save_folder is None:
            return
        os.makedirs(os.path.join(self.save_folder, inner_folder), exist_ok=True)

        save_path = strategy.model.save_model(self.save_folder, save_folder_name=inner_folder, date=False)
        print(f"Before training, saved checkpoint at: {save_path}")

    def after_training_iteration(self, strategy: EqPropStrategy):
        """Saves the model after every few batch."""

        task_id = strategy.clock.train_exp_counter
        epoch_id = strategy.clock.train_exp_epochs
        batch_id = strategy.clock.train_epoch_iterations

        dataset_size = len(strategy.experience.dataset)
        batch_size = strategy.train_mb_size  # or your custom batch size
        total_batches = math.ceil(dataset_size / batch_size)

        if self.save_at in ["epoch_end", "task_end"]:
            return

        save_every = max(1, total_batches // self.x)
        if (self.save_folder is None) or (self.save_at == "every_x_batch" and (batch_id % self.x != 0)) \
            or ( self.save_at == "x_times_every_ep" and (batch_id % save_every != 0)):
            return

        inner_folder = os.path.join("_task{}".format(task_id), "_epoch{}".format(epoch_id), "_batch{}".format(batch_id))
        os.makedirs(os.path.join(self.save_folder, inner_folder), exist_ok=True)

        # print(f"save in: {inner_folder}\n batch_id: {batch_id}; batch_id % (total_batches//self.x):{batch_id % (total_batches//self.x)}")

        save_path = strategy.model.save_model(self.save_folder, save_folder_name=inner_folder, date=False)
        # print(f"Saved checkpoint: {save_path}")



    def after_training_epoch(self, strategy: EqPropStrategy, **kwargs):
        """Saves the model at the end of each epoch."""

        if self.save_at != "epoch_end" or (self.save_folder is None):
            return

        task_id = strategy.clock.train_exp_counter
        epoch_id = strategy.clock.train_exp_epochs
        inner_folder = os.path.join("_task{}".format(task_id), "_epoch{}".format(epoch_id))
        os.makedirs(os.path.join(self.save_folder, inner_folder), exist_ok=True)

        save_path = strategy.model.save_model(self.save_folder, save_folder_name=inner_folder, date=False)
        print(f"After training epochs n°{epoch_id} of task n°{task_id}, saved checkpoint at: {save_path}")

    def after_training_exp(self, strategy: EqPropStrategy, **kwargs):
        """Saves the model at the end of each task (experience)."""
        task_id = strategy.clock.train_exp_counter

        if self.save_at != "task_end" or (self.save_folder is None):
            return

        task_id = strategy.clock.train_exp_counter
        epoch_id = strategy.clock.train_exp_epochs
        inner_folder = "_task{}".format(task_id)
        os.makedirs(os.path.join(self.save_folder, inner_folder), exist_ok=True)

        save_path = strategy.model.save_model(self.save_folder, save_folder_name=inner_folder, date=False)
        print(f"After training task n°{task_id} for {epoch_id} epochs, saved checkpoint at: {save_path}, ")
