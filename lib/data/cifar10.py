
import torch
from torchvision import datasets, transforms

from torch.utils.data import DataLoader

try:
    from avalanche.benchmarks import dataset_benchmark
except ImportError:
    dataset_benchmark = None

from .vars import DATA_PATH, DL_KWARGS

from .utils import (_one_hot_ten, _prepare_normalization, _reorder_tasks, RemappedSubset)

from .utils import get_standard_datasets, get_generic_split_datasets

def _get_cifar_transforms(resize, mean, std, augment):


    trans_list = [transforms.Resize((resize, resize))]
    if augment: trans_list += [transforms.RandomHorizontalFlip(), transforms.RandomCrop(resize, padding=4, padding_mode='edge')]
    trans_list += [transforms.ToTensor(), transforms.Normalize(mean, std)]
    return transforms.Compose(trans_list)

def create_cifar10_loaders(batch_size, train_val_split=0.8, data_prop=1, resize=-1, quick_exec=False,
                           augment=False, mean=None, std=None, transform=None):
    train_ds, val_ds, test_ds = get_cifar10_datasets(train_val_split, data_prop, resize, quick_exec,
                                                     augment, mean, std, transform=transform)

    return DataLoader(train_ds, batch_size=batch_size, drop_last=True, shuffle=True, **DL_KWARGS), \
           DataLoader(val_ds, batch_size=batch_size, drop_last=True, shuffle=False, **DL_KWARGS), \
           DataLoader(test_ds, batch_size=batch_size, drop_last=True, shuffle=False, **DL_KWARGS)


def get_cifar10_datasets(train_val_split=0.8, data_prop=1, resize=-1, quick_exec=False,
                         augment=False, mean=None, std=None, transform=None):
    if transform is None:
        if resize <= 0: resize = 32
        mean, std = _prepare_normalization(mean, std, (0.4914, 0.4822, 0.4465),
                                           (0.2023, 0.1994, 0.2010),
                                           # (3*0.2023, 3*0.1994, 3*0.2010),
                                           # (0.2470, 0.2435, 0.2616)
                                           )
        train_transform=_get_cifar_transforms(resize, mean, std, augment)
        test_transform=_get_cifar_transforms(resize, mean, std, False)
    else:
        train_transform, test_transform = transform, transform

    train_ds = datasets.CIFAR10(DATA_PATH, train=True, transform=train_transform, download=True, target_transform=_one_hot_ten)
    test_ds = datasets.CIFAR10(DATA_PATH, train=False, transform=test_transform, download=True, target_transform=_one_hot_ten)

    return get_standard_datasets(train_ds, test_ds, 64, train_val_split, data_prop, quick_exec)


def create_split_cifar10_loaders(batch_size, data_prop=1.0, train_val_split=0.8, resize=-1, quick_exec=False, seed=None, num_workers=0,
                                 shuffle_train=True, mean=None, std=None, class_order=None, transform=None):
    train_ds, val_ds, test_ds, tasks = get_split_cifar10_datasets(data_prop, train_val_split, resize, quick_exec, seed, mean, std, class_order, transform=transform)

    kwargs = {**DL_KWARGS,
              # 'num_workers': num_workers
              }
    train_loaders = [DataLoader(ds, batch_size=batch_size, shuffle=shuffle_train, **kwargs) for ds in train_ds]
    val_loaders = [DataLoader(ds, batch_size=batch_size, shuffle=False, **kwargs) for ds in val_ds]
    test_loaders = [DataLoader(ds, batch_size=batch_size, shuffle=False, **kwargs) for ds in test_ds]

    return train_loaders, val_loaders, test_loaders


def get_split_cifar10_datasets(data_prop=1.0, train_val_split=0.8, resize=-1, quick_exec=False,
                               seed=None, mean=None, std=None, class_order=None, transform=None):
    if transform is None:
        if resize <= 0: resize = 32
        mean, std = _prepare_normalization(mean, std, (0.4914, 0.4822, 0.4465),
                                           (0.2023, 0.1994, 0.2010))
                                           # (0.2470, 0.2435, 0.2616))
        transform = _get_cifar_transforms(resize, mean, std, False)

    print("CIFAR-10 normalization config: mean={}, std={}".format(mean, std))

    train_ds = datasets.CIFAR10(DATA_PATH, train=True, transform=transform, download=True, target_transform=_one_hot_ten)
    test_ds = datasets.CIFAR10(DATA_PATH, train=False, transform=transform, download=True, target_transform=_one_hot_ten)

    tasks = _reorder_tasks(10, 2, class_order)
    if quick_exec:
        tasks = tasks[:2]
        data_prop = 100

    train_ds_list, val_ds_list, test_ds_list = get_generic_split_datasets(train_ds, test_ds, tasks, data_prop, train_val_split, seed)
    return train_ds_list, val_ds_list, test_ds_list, tasks
