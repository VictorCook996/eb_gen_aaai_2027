
import torch
from torchvision import datasets, transforms

from torch.utils.data import Dataset, DataLoader, Subset

import numpy as np
from typing import Tuple, Optional, List

try:
    from avalanche.benchmarks import dataset_benchmark
except ImportError:
    dataset_benchmark = None

from .vars import DATA_PATH, DL_KWARGS

from .utils import (_one_hot_ten, _prepare_normalization, _apply_proportion, _split_train_val, _reorder_tasks)

from .utils import get_standard_datasets, get_generic_split_datasets

def get_mnist_datasets(train_val_split=0.8, data_prop=1, resize=-1, quick_exec=False,
                       augment=False, mean=None, std=None, transform=None):
    if transform is None:
        if resize <= 0: resize = 28
        mean, std = _prepare_normalization(mean, std, (0.1307,), (0.3081,))
        transform = transforms.Compose([transforms.Resize((resize, resize)), transforms.ToTensor(), transforms.Normalize((mean,), (std,))])

    train_ds = datasets.MNIST(DATA_PATH, train=True, download=True, transform=transform, target_transform=_one_hot_ten)
    test_ds = datasets.MNIST(DATA_PATH, train=False, download=True, transform=transform, target_transform=_one_hot_ten)


    # We need to pass batch_size to _apply_proportion, use a default if not available
    return get_standard_datasets(train_ds, test_ds, 64, train_val_split, data_prop, quick_exec)

def create_mnist_loaders(batch_size, train_val_split=0.8, data_prop=1, resize=-1,quick_exec=False, augment=False, mean=None, std=None, transform=None):
    train_ds, val_ds, test_ds = get_mnist_datasets(train_val_split, data_prop, resize, quick_exec, augment=augment, mean=mean, std=std)

    return DataLoader(train_ds, batch_size=batch_size, drop_last=True, shuffle=True, **DL_KWARGS), \
           DataLoader(val_ds, batch_size=batch_size, drop_last=True, shuffle=False, **DL_KWARGS), \
           DataLoader(test_ds, batch_size=batch_size, drop_last=True, shuffle=False, **DL_KWARGS)

def create_split_mnist_loaders(batch_size, data_prop=1.0, train_val_split=0.8, resize=-1, quick_exec=False, seed=None,
                               num_workers=0, shuffle_train=True, mean=None, std=None, class_order=None, transform=None):
    train_ds, val_ds, test_ds, tasks = get_split_mnist_datasets(data_prop, train_val_split, resize, quick_exec,
                                                                seed, mean, std, class_order, transform)

    kwargs = {**DL_KWARGS, 'num_workers': num_workers}
    train_loaders = [DataLoader(ds, batch_size=batch_size, shuffle=shuffle_train, **kwargs) for ds in train_ds]
    val_loaders = [DataLoader(ds, batch_size=batch_size, shuffle=False, **kwargs) for ds in val_ds]
    test_loaders = [DataLoader(ds, batch_size=batch_size, shuffle=False, **kwargs) for ds in test_ds]

    return train_loaders, val_loaders, test_loaders


def get_split_mnist_datasets(data_prop=1.0, train_val_split=0.8, resize=-1, quick_exec=False,
                             seed=None, mean=None, std=None, class_order=None, transform=None):
    if transform is None:
        if resize <= 0: resize = 28
        mean, std = _prepare_normalization(mean, std, (0.1307,), (0.3081,))
        transform = transforms.Compose([transforms.Resize((resize, resize)), transforms.ToTensor(), transforms.Normalize(mean, std)])

    train_ds = datasets.MNIST(DATA_PATH, train=True, download=True, transform=transform, target_transform=_one_hot_ten)
    test_ds = datasets.MNIST(DATA_PATH, train=False, download=True, transform=transform, target_transform=_one_hot_ten)

    tasks = _reorder_tasks(10, 2, class_order)
    if quick_exec:
        tasks = tasks[:2]
        data_prop = 100

    train_ds_list, val_ds_list, test_ds_list = get_generic_split_datasets(train_ds, test_ds, tasks, data_prop, train_val_split, seed)
    return train_ds_list, val_ds_list, test_ds_list, tasks

#%% Odd vs Even Split MNIST

def _odd_even_target(label):
    """Map a digit label to a two-class one-hot parity label (0 = even, 1 = odd)."""
    if isinstance(label, torch.Tensor):
        label = int(label)
    return torch.nn.functional.one_hot(torch.tensor(int(label) % 2), num_classes=2)


def _set_parity_targets(datasets):
    """Rewrite the ``targets`` of split datasets to parity labels (0 = even, 1 = odd).

    ``split_by_classes`` returns ``Subset`` objects whose underlying dataset still
    exposes the raw digit targets. Those targets are rewritten in place so that
    consumers relying on ``targets`` (e.g. Avalanche) see the two parity classes
    instead of the ten digit classes.
    """
    for ds in datasets:
        parent = ds.dataset
        if hasattr(parent, 'targets'):
            parent.targets = [int(t) % 2 for t in parent.targets]
        ds.targets = [int(parent.targets[i]) % 2 for i in ds.indices]


def get_split_mnist_odd_even_datasets(data_prop=1.0, train_val_split=0.8, resize=-1, quick_exec=False,
                                      seed=None, mean=None, std=None, class_order=None, transform=None):
    """Split MNIST into the usual 5 digit-pair tasks, but label each sample by
    parity (even vs odd) instead of by digit identity.

    The data partition is identical to :func:`get_split_mnist_datasets`; only the
    targets change: every sample receives a two-class one-hot label, ``[1, 0]``
    for even digits and ``[0, 1]`` for odd digits.
    """
    if transform is None:
        if resize <= 0: resize = 28
        mean, std = _prepare_normalization(mean, std, (0.1307,), (0.3081,))
        transform = transforms.Compose([transforms.Resize((resize, resize)), transforms.ToTensor(), transforms.Normalize(mean, std)])

    train_ds = datasets.MNIST(DATA_PATH, train=True, download=True, transform=transform, target_transform=_odd_even_target)
    test_ds = datasets.MNIST(DATA_PATH, train=False, download=True, transform=transform, target_transform=_odd_even_target)

    tasks = _reorder_tasks(10, 2, class_order)
    if quick_exec:
        tasks = tasks[:2]
        data_prop = 100

    train_ds_list, val_ds_list, test_ds_list = get_generic_split_datasets(train_ds, test_ds, tasks, data_prop, train_val_split, seed)
    _set_parity_targets(train_ds_list + val_ds_list + test_ds_list)
    return train_ds_list, val_ds_list, test_ds_list, tasks


def create_split_mnist_odd_even_loaders(batch_size, data_prop=1.0, train_val_split=0.8, resize=-1, quick_exec=False, seed=None,
                                        num_workers=0, shuffle_train=True, mean=None, std=None, class_order=None, transform=None):
    train_ds, val_ds, test_ds, tasks = get_split_mnist_odd_even_datasets(
        data_prop, train_val_split, resize, quick_exec, seed, mean, std, class_order, transform)

    kwargs = {**DL_KWARGS, 'num_workers': num_workers}
    train_loaders = [DataLoader(ds, batch_size=batch_size, shuffle=shuffle_train, **kwargs) for ds in train_ds]
    val_loaders = [DataLoader(ds, batch_size=batch_size, shuffle=False, **kwargs) for ds in val_ds]
    test_loaders = [DataLoader(ds, batch_size=batch_size, shuffle=False, **kwargs) for ds in test_ds]

    return train_loaders, val_loaders, test_loaders

#%% permut MNIST

def _flatten_image(image, resize: int = -1) -> torch.Tensor:
    """Convert a PIL/tensor image to a flat tensor, applying optional resizing."""
    if not isinstance(image, torch.Tensor):
        image = transforms.ToTensor()(image)
    if resize > 0:
        image = transforms.Resize((resize, resize))(image)
    return image.reshape(-1)


def _flattened_size(dataset: Dataset, resize: int = -1) -> int:
    """
    Number of elements in one flattened sample of ``dataset`` once its
    transform and the optional ``resize`` applied by ``PermutedMNIST`` run.
    """
    image, _ = dataset[0]
    return _flatten_image(image, resize).numel()


def _resolve_targets(dataset) -> List[int]:
    """
    Targets of ``dataset``, resolving nested ``Subset`` wrappers so that the
    order matches the samples returned by ``dataset.__getitem__``.
    """
    indices = None
    while isinstance(dataset, Subset):
        nested = list(dataset.indices)
        indices = nested if indices is None else [nested[i] for i in indices]
        dataset = dataset.dataset

    targets = getattr(dataset, "targets", None)
    if targets is None:
        raise AttributeError("dataset wrapped by PermutedMNIST has no `targets` field")
    if isinstance(targets, torch.Tensor):
        targets = targets.tolist()
    if indices is not None:
        targets = [targets[i] for i in indices]
    return targets


class PermutedMNIST(Dataset):
    """Applies a fixed pixel permutation to every sample of an MNIST-like dataset."""
    def __init__(self, mnist_dataset, permutation=None, resize=-1):
        self.mnist_dataset = mnist_dataset
        self.resize = resize
        self._targets = None
        if permutation is None:
            self.permutation = torch.randperm(_flattened_size(mnist_dataset, resize))
        else:
            self.permutation = permutation

    @property
    def targets(self) -> List[int]:
        # Lazily resolved class ids; Avalanche's dataset_benchmark requires them.
        if self._targets is None:
            self._targets = _resolve_targets(self.mnist_dataset)
        return self._targets

    def __len__(self): return len(self.mnist_dataset)

    def __getitem__(self, idx):
        image, label = self.mnist_dataset[idx]
        image = _flatten_image(image, self.resize)
        if image.numel() != len(self.permutation):
            raise ValueError(
                "PermutedMNIST: flattened samples have {} elements but the permutation has {}; "
                "make sure `resize` and the base transform agree.".format(
                    image.numel(), len(self.permutation))
            )
        return image[self.permutation], label


def get_permuted_mnist_datasets(
    num_tasks: int = 5, batch_size: int = 64, data_prop: float = 1.0, train_val_split: float = 0.8,
    resize: int = -1, quick_exec: bool = False, seed: Optional[int] = 42,
    mean=None, std=None, transform=None
) -> Tuple[List[Dataset], List[Dataset], List[Dataset], List[torch.Tensor]]:

    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)

    if transform is None:
        mean, std = _prepare_normalization(mean, std, (0.1307,), (0.3081,))
        transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])

    train_ds = datasets.MNIST(DATA_PATH, train=True, download=True, transform=transform, target_transform=_one_hot_ten)
    test_ds = datasets.MNIST(DATA_PATH, train=False, download=True, transform=transform, target_transform=_one_hot_ten)

    train_ds = _apply_proportion(train_ds, data_prop, quick_exec, batch_size)
    test_ds = _apply_proportion(test_ds, data_prop, quick_exec, batch_size)
    if quick_exec: num_tasks = min(num_tasks, 2)

    # Size of a flattened sample after the transform (and optional resize) is applied.
    original_size = _flattened_size(train_ds, resize)

    permutations = []
    generator = torch.Generator()
    for task_id in range(num_tasks):
        # Use a local generator so the global RNG state is left untouched.
        if seed is not None:
            generator.manual_seed(seed + task_id * 1000)
        else:
            generator.seed()
        permutations.append(torch.randperm(original_size, generator=generator))

    # Split once so every task shares the same underlying train/val samples;
    # only the pixel permutation should differ between tasks.
    base_train, base_val = _split_train_val(train_ds, train_val_split, seed)

    train_datasets: List[Dataset] = [PermutedMNIST(base_train, permutation, resize) for permutation in permutations]
    val_datasets: List[Dataset] = [PermutedMNIST(base_val, permutation, resize) for permutation in permutations]
    test_datasets: List[Dataset] = [PermutedMNIST(test_ds, permutation, resize) for permutation in permutations]

    return train_datasets, val_datasets, test_datasets, permutations


def get_permuted_mnist_loaders_with_permutations(
    num_tasks: int = 5, batch_size: int = 64, data_prop: float = 1.0, train_val_split: float = 0.8,
    resize: int = -1, quick_exec: bool = False, seed: Optional[int] = 42,
    num_workers: int = 0, shuffle_train: bool = True, mean=None, std=None,
    transform=None) -> Tuple[List[DataLoader], List[DataLoader], List[DataLoader], List[torch.Tensor]]:

    train_datasets, val_datasets, test_datasets, permutations = get_permuted_mnist_datasets(
        num_tasks, batch_size, data_prop, train_val_split, resize, quick_exec, seed, mean, std, transform
    )

    train_loaders, val_loaders, test_loaders = [], [], []
    kwargs = {**DL_KWARGS, 'num_workers': num_workers}

    for t_ds, v_ds, p_test in zip(train_datasets, val_datasets, test_datasets):
        train_loaders.append(DataLoader(t_ds, batch_size=batch_size, shuffle=shuffle_train, **kwargs))
        val_loaders.append(DataLoader(v_ds, batch_size=batch_size, shuffle=False, **kwargs))
        test_loaders.append(DataLoader(p_test, batch_size=batch_size, shuffle=False, **kwargs))

    return train_loaders, val_loaders, test_loaders, permutations

def create_permuted_mnist_loaders(
    num_tasks: int = 5, batch_size: int = 64, data_prop: float = 1.0, train_val_split: float = 0.8,
    resize: int = -1, quick_exec: bool = False, seed: Optional[int] = 42,
    num_workers: int = 0, shuffle_train: bool = True, mean=None, std=None,
    transform=None) -> Tuple[List[DataLoader], List[DataLoader], List[DataLoader]]:

    train_loaders, val_loaders, test_loaders, _ = get_permuted_mnist_loaders_with_permutations(
        num_tasks, batch_size, data_prop, train_val_split, resize, quick_exec, seed,
        num_workers, shuffle_train, mean, std, transform
    )
    return train_loaders, val_loaders, test_loaders
