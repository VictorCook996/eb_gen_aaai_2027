
import random
import itertools
import torch

from torch.utils.data import Dataset, Subset, random_split

import numpy as np
from typing import Tuple, Optional, List, Union



def _one_hot(label, num_classes=10):
    """
    Helper function to convert to a one hot encoding with variable number of classes.
    """
    # print("label: ", label)
    if not isinstance(label, torch.Tensor):
        label = torch.tensor(label)
    # print("label: ", label)
    # print("label.shape: ", label.shape)
    return torch.nn.functional.one_hot(label, num_classes=num_classes)


def _one_hot_ten(label): return _one_hot(label, num_classes=10)
def _one_hot_hundred(label): return _one_hot(label, num_classes=100)
def _one_hot_two_hundred(label): return _one_hot(label, num_classes=200)



def _class_order(class_order:str, class_order_list:list[int], n_class:int, seed: Optional[int] = None) -> List[int]:
    """
    Generate a class order based on the data configuration.
    """
    if class_order == "random":
        np.random.seed()
        class_order = np.random.permutation(10).tolist()
    elif class_order == "seed":
        np.random.seed(seed)
        class_order = np.random.permutation(10).tolist()
    elif class_order == "list":
        if isinstance(class_order_list, str):
            class_order_list = class_order_list.split(',')
        class_order_list = [int(c) for c in class_order_list]
        class_order = class_order_list
    elif class_order == "default":
        class_order = list(range(n_class))
    return class_order


def _prepare_normalization(mean: Union[float, Tuple, List, None], std: Union[float, Tuple, List, None], default_mean: Tuple, default_std: Tuple) -> Tuple[Tuple, Tuple]:
    """
    Unified normalization argument handling.
    """
    if mean is None: mean = default_mean
    if std is None: std = default_std
    if isinstance(mean, (float, int)): mean = (mean,)
    if isinstance(std, (float, int)): std = (std,)
    return tuple(mean), tuple(std)


# def _apply_proportion(dataset: Dataset, data_prop: float, quick_exec: bool, batch_size: int) -> Dataset:
#     """
#     Unified logic for data proportion and quick execution subsets.
#     """
#     if quick_exec:
#         indices = torch.arange(min(batch_size * 10, len(dataset)))
#         return Subset(dataset, indices)
#     elif data_prop < 1.0:
#         indices = torch.arange(int(len(dataset) * data_prop))
#         return Subset(dataset, indices)
#     return dataset

def _apply_proportion(dataset: Dataset, data_prop: float, quick_exec: bool, batch_size: int) -> Dataset:
    """
    Unified logic for data proportion and quick execution subsets.
    """
    if quick_exec:
        indices = torch.arange(min(batch_size * 10, len(dataset)))
        return Subset(dataset, indices)
    elif data_prop < 1.0:
        # Get the class distribution
        if hasattr(dataset, 'targets'):
            targets = dataset.targets
        elif hasattr(dataset, 'dataset') and hasattr(dataset.dataset, 'targets'):
            targets = [dataset.dataset.targets[i] for i in dataset.indices]
        else:
            raise AttributeError("Dataset does not have targets attribute")

        if isinstance(targets, torch.Tensor):
            targets = targets.tolist()

        # Calculate the number of samples per class
        class_counts = {}
        for label in targets:
            if label in class_counts:
                class_counts[label] += 1
            else:
                class_counts[label] = 1

        # Calculate the number of samples per class for the partial dataset
        partial_class_counts = {}
        for label, count in class_counts.items():
            partial_class_counts[label] = int(count * data_prop)

        # Get the indices of the samples for the partial dataset
        indices = []
        for label, count in partial_class_counts.items():
            label_indices = [i for i, target in enumerate(targets) if target == label]
            indices.extend(label_indices[:count])

        # Shuffle the indices
        random.shuffle(indices)

        return Subset(dataset, indices)
    return dataset

def _split_train_val(dataset: Dataset, train_val_split: float, seed: Optional[int] = None) -> Tuple[Dataset, Dataset]:
    """
    Unified train/validation splitting.
    """
    train_size = int(train_val_split * len(dataset))
    val_size = len(dataset) - train_size
    generator = torch.Generator().manual_seed(seed) if seed is not None else None
    return random_split(dataset, [train_size, val_size], generator=generator)


def _reorder_tasks(num_classes: int, classes_per_task: int, class_order: Optional[List[int]] = None) -> List[List[int]]:
    """
    Helper to create tasks list based on class order.
    """
    if class_order is None:
        class_order = list(range(num_classes))

    tasks = [class_order[i:i + classes_per_task] for i in range(0, len(class_order), classes_per_task)]
    return tasks


def split_by_classes(dataset, classes, subset_len=-1):
    """
    Builds a subset of dataset which groups some of its classes.
    """
    balanced_indices=[[] for _ in range(len(classes))]

    if hasattr(dataset, 'targets'):
        targets = dataset.targets
    elif hasattr(dataset, 'dataset') and hasattr(dataset.dataset, 'targets'):
        targets = [dataset.dataset.targets[i] for i in dataset.indices]
    else:
        raise AttributeError("Dataset does not have targets attribute")

    if isinstance(targets, torch.Tensor):
        targets = targets.tolist()

    for i,c in enumerate(classes):
        indices = [j for j, target in enumerate(targets) if target==c]
        if subset_len < 0:
            current_subset_len = len(indices)
        elif 0 < subset_len <= 1:
            current_subset_len = int(subset_len * len(indices))
        else:
            current_subset_len = int(subset_len)
        balanced_indices[i] = indices[:current_subset_len]

    balanced_indices = list(itertools.chain.from_iterable(balanced_indices))
    if len(balanced_indices) == 0:
        raise ValueError("The dataset is empty, please check data initialisation")
    random.shuffle(balanced_indices)
    return Subset(dataset, balanced_indices)

class RemappedSubset(Dataset):
    def __init__(self, full_dataset, classes_to_keep, target_transform=None):
        """
        Args:
            full_dataset: The original torchvision dataset.
            classes_to_keep: List of strings (class names) or ints (class indices).
            target_transform: Optional transform to apply to the remapped labels.
        """
        self.dataset = full_dataset # Compatibility with Subset structure
        self.full_dataset = full_dataset
        self.target_transform = target_transform

        # 1. Resolve class names to indices if necessary
        if all(isinstance(c, str) for c in classes_to_keep):
            self.keep_indices = [full_dataset.class_to_idx[c] for c in classes_to_keep]
        else:
            self.keep_indices = classes_to_keep

        # 2. Create a mapping: {original_label: new_label_0_to_N}
        # Sorting ensures the mapping is deterministic (e.g., smallest ID becomes 0)
        self.keep_indices.sort()
        self.label_map = {old_idx: new_idx for new_idx, old_idx in enumerate(self.keep_indices)}

        # 3. Filter the indices of the actual samples
        # Most torchvision datasets use .targets (MNIST, CIFAR, ImageFolder)
        if hasattr(full_dataset, 'targets'):
            raw_targets = full_dataset.targets
        elif hasattr(full_dataset, 'dataset') and hasattr(full_dataset, 'indices') and hasattr(full_dataset.dataset, 'targets'):
            raw_targets = [full_dataset.dataset.targets[i] for i in full_dataset.indices]
        else:
            raise AttributeError("Dataset does not have targets attribute")

        # Handle tensor targets by converting to a list of ints
        if isinstance(raw_targets, torch.Tensor):
            if raw_targets.dim() > 1: # One-hot tensors
                raw_targets = raw_targets.argmax(dim=1).tolist()
            else: # Integer tensors
                raw_targets = raw_targets.tolist()

        self.indices = [i for i, label in enumerate(raw_targets) if label in self.label_map]

        # Store remapped targets for compatibility with other splitting functions
        self.targets = [self.label_map[raw_targets[i]] for i in self.indices]

    def __getitem__(self, index):
        # Translate the subset index to the original dataset index
        original_idx = self.indices[index]
        data, target = self.full_dataset[original_idx]

        # If target is a tensor (e.g. one-hot encoded), convert to integer index
        if isinstance(target, torch.Tensor):
            if target.numel() > 1:
                target = target.argmax().item()
            else:
                target = target.item()

        # Remap the target label to [0, N-1]
        new_target = self.label_map[target]

        if self.target_transform:
            new_target = self.target_transform(new_target)

        return data, new_target

    def __len__(self):
        return len(self.indices)

def fraction_stream(stream, frac=0.3, seed=123):
    g = torch.Generator().manual_seed(seed)
    new_exps = []
    for i, exp in enumerate(stream):
        ds = exp.dataset
        n_samples = int(frac * len(ds))
        indices = torch.randperm(len(ds), generator=g)[:n_samples]
        reduced = ds.subset(indices)
        # replace the dataset in the experience
        exp.dataset = reduced
        new_exps.append(exp)
    return new_exps




from .vars import DATASET_CLASS_LABELS, DATASET_ALIASES, DL_KWARGS
from lib.config import DataStreamConfig
from torch.utils.data import Dataset, DataLoader

def class_order(data_cfg: DataStreamConfig, seed: Optional[int] = None) -> List[int]:

    name_in_aliases = False
    if data_cfg.dataset in DATASET_ALIASES["mnist_odd_even"]:
        n_class = 10
        name_in_aliases = True
        return [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]

    for name in DATASET_CLASS_LABELS.keys():
        if data_cfg.dataset in DATASET_ALIASES[name]:
            n_class = len(DATASET_CLASS_LABELS[name])
            name_in_aliases = True
            break
    assert name_in_aliases, "dataset '{}' not found in the available choices and their aliases: {}".format(data_cfg.dataset, DATASET_ALIASES)

    return _class_order(data_cfg.class_order, data_cfg.class_order_list, n_class=n_class, seed=seed)


def get_class_labels(dataset:str):
    for name in DATASET_ALIASES.keys():
        if dataset in DATASET_ALIASES[name]:
            return DATASET_CLASS_LABELS[name]
    raise RuntimeError("couldn't find dataset '{}' in the available choice and their aliases: {}".format(dataset, DATASET_ALIASES))




#%% generic an standard data objects


def create_generic_split_loaders(
    train_dataset: Dataset,
    test_dataset: Dataset,
    tasks: List[List[int]],
    batch_size: int,
    data_prop: float = 1.0,
    train_val_split: float = 0.8,
    seed: Optional[int] = None,
    num_workers: int = 0,
    shuffle_train: bool = True
) -> Tuple[List[DataLoader], List[DataLoader], List[DataLoader]]:
    """
    Generic function to create split loaders for any dataset.
    """
    kwargs = {**DL_KWARGS,
              # 'num_workers': num_workers
              }

    train_datasets, val_datasets, test_datasets = get_generic_split_datasets(
        train_dataset, test_dataset, tasks, data_prop, train_val_split, seed
    )

    train_loaders = [DataLoader(ds, batch_size=batch_size, shuffle=shuffle_train, **kwargs) for ds in train_datasets]
    val_loaders = [DataLoader(ds, batch_size=batch_size, shuffle=False, **kwargs) for ds in val_datasets]
    test_loaders = [DataLoader(ds, batch_size=batch_size, shuffle=False, **kwargs) for ds in test_datasets]

    return train_loaders, val_loaders, test_loaders

def get_generic_split_datasets(
    train_dataset: Dataset,
    test_dataset: Dataset,
    tasks: List[List[int]],
    data_prop: float = 1.0,
    train_val_split: float = 0.8,
    seed: Optional[int] = None
) -> Tuple[List[Dataset], List[Dataset], List[Dataset]]:
    """
    Generic function to create split datasets for any dataset.
    """
    train_sub, val_sub = _split_train_val(train_dataset, train_val_split, seed)

    # Ensure targets are accessible for split_by_classes
    for ds in [train_sub, val_sub]:
        if not hasattr(ds, 'targets'):
            ds.targets = [ds.dataset.targets[i] for i in ds.indices]
    if isinstance(test_dataset, Subset) and not hasattr(test_dataset, 'targets'):
        test_dataset.targets = [test_dataset.dataset.targets[i] for i in test_dataset.indices]

    train_datasets = [split_by_classes(train_sub, task, subset_len=data_prop) for task in tasks]
    val_datasets = [split_by_classes(val_sub, task, subset_len=data_prop) for task in tasks]
    test_datasets = [split_by_classes(test_dataset, task, subset_len=data_prop) for task in tasks]

    return train_datasets, val_datasets, test_datasets

def get_standard_datasets(train_ds, test_ds, batch_size, train_val_split, data_prop, quick_exec):
    """
    Unified helper for standard (non-continual) dataset creation.
    """
    train_ds = _apply_proportion(train_ds, data_prop, quick_exec, batch_size)
    test_ds = _apply_proportion(test_ds, data_prop, quick_exec, batch_size)

    train_ds, val_ds = _split_train_val(train_ds, train_val_split)

    return train_ds, val_ds, test_ds

def _build_standard_loaders(train_ds, test_ds, batch_size, train_val_split, data_prop, quick_exec):
    """
    Unified helper for standard (non-continual) loader creation.
    """
    train_ds, val_ds, test_ds = get_standard_datasets(train_ds, test_ds, batch_size, train_val_split, data_prop, quick_exec)

    return DataLoader(train_ds, batch_size=batch_size, drop_last=True, shuffle=True, **DL_KWARGS), \
           DataLoader(val_ds, batch_size=batch_size, drop_last=True, shuffle=False, **DL_KWARGS), \
           DataLoader(test_ds, batch_size=batch_size, drop_last=True, shuffle=False, **DL_KWARGS)



__all__=["_build_standard_loaders", "class_order", "get_class_labels"]
