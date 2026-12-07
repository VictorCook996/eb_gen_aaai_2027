from avalanche.evaluation import PluginMetric

from lib.logger import Logger



#%% Training progress clock
class TrainingProgressPlugin(PluginMetric[int]):

    def __init__(self, logg:Logger=None, update_every:int=10):
        self.task_index = 0
        self.epoch_index = 0
        self.batch_index = 0
        
        self.update_every = update_every
        
        if logg is None:
            logg = Logger()
        self.logg = logg
        super().__init__()

    def before_training(self, strategy, **kwargs):
        self.task_index = 0
        self.epoch_index = 0
        self.batch_index = 0
        self.logg.dict_({"progress/task_index": self.task_index, 
                       "progress/epoch_index": self.epoch_index, 
                       "progress/batch_index": self.batch_index},
                          commit=False)
        
    def after_training_exp(self, strategy, **kwargs):
        self.task_index += 1
        self.epoch_index = 0
        self.batch_index = 0
        self.logg.dict_({"progress/task_index": self.task_index, 
                       "progress/epoch_index": self.epoch_index, 
                       "progress/batch_index": self.batch_index},
                          commit=False)

    def after_training_epoch(self, strategy, **kwargs):

        self.epoch_index += 1
        self.batch_index = 0
        self.logg.dict_({"progress/task_index": self.task_index, 
                       "progress/epoch_index": self.epoch_index, 
                       "progress/batch_index": self.batch_index},
                          commit=False)

    def after_training_iteration(self, strategy):
        self.batch_index += 1
        if self.batch_index % max(self.update_every,1) == 0:
            self.logg.dict_({"progress/task_index": self.task_index, 
                           "progress/epoch_index": self.epoch_index, 
                           "progress/batch_index": self.batch_index},
                              commit=False)
        
    def reset(self):
        self.task_index = 0
        self.epoch_index = 0
        self.batch_index = 0

    def result(self):
        return self.task_index, self.epoch_index, self.batch_index

