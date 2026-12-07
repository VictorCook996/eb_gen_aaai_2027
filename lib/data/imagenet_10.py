from torchvision import datasets
from torch.utils.data import DataLoader
import os

from .vars import DATA_PATH, DL_KWARGS

from .utils import RemappedSubset, _prepare_normalization, get_standard_datasets, _one_hot, _reorder_tasks, get_generic_split_datasets
from .cifar10 import _get_cifar_transforms


def _get_imagenet10_train_test_data(resize=-1, augment=False, mean=None, std=None, transform=None, num_classes=10):
    if transform is None:
        if resize <= 0: resize = 32
        mean, std = _prepare_normalization(mean, std, (0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
        train_transform=_get_cifar_transforms(resize, mean, std, augment)
        test_transform=_get_cifar_transforms(resize, mean, std, False)
    else:
        train_transform, test_transform = transform, transform

    train_ds = datasets.ImageFolder(root=os.path.join(DATA_PATH, "imagenet_10/Data/train"), transform=train_transform,
                                 target_transform=lambda labels: _one_hot(labels, num_classes=num_classes))
    test_ds = datasets.ImageFolder(root=os.path.join(DATA_PATH, "imagenet_10/Data/val"), transform=test_transform,
                                target_transform=lambda labels: _one_hot(labels, num_classes=num_classes))

    class_indices = list(range(10))
    remap_one_hot = lambda label: _one_hot(label, num_classes=num_classes)
    train_ds = RemappedSubset(train_ds, class_indices, target_transform=remap_one_hot)
    test_ds = RemappedSubset(test_ds, class_indices, target_transform=remap_one_hot)
    return train_ds, test_ds

def get_imagenet10_datasets(train_val_split=0.8, data_prop=1, resize=-1, quick_exec=False,
                          augment=False, mean=None, std=None, transform=None, num_classes=10):
    train_ds, test_ds = _get_imagenet10_train_test_data(resize, augment, mean, std, transform, num_classes)

    return get_standard_datasets(train_ds, test_ds, 64, train_val_split, data_prop, quick_exec)


def get_split_imagenet10_datasets(data_prop=1.0, train_val_split=0.8, resize=-1, quick_exec=False, seed=None,
                                mean=None, std=None, class_order=None, transform=None):

    if class_order is None:
        class_order = list(range(10))

    train_ds, test_ds = _get_imagenet10_train_test_data(resize, False, mean, std, transform, 10)

    if quick_exec:
        tasks = _reorder_tasks(4, 2, class_order[:4] if class_order else None)
        data_prop = 50
    else:
        tasks = _reorder_tasks(10, 2, class_order)

    train_ds_list, val_ds_list, test_ds_list = get_generic_split_datasets(train_ds, test_ds, tasks, data_prop, train_val_split, seed)
    return train_ds_list, val_ds_list, test_ds_list, tasks


def create_imagenet10_loaders(batch_size, train_val_split=0.8, data_prop=1, resize=-1, quick_exec=False,
                            augment=False, mean=None, std=None, transform=None):

    train_ds, val_ds, test_ds = get_imagenet10_datasets(train_val_split, data_prop, resize, quick_exec,
                                                      augment, mean, std, transform=transform)

    return DataLoader(train_ds, batch_size=batch_size, drop_last=True, shuffle=True), \
           DataLoader(val_ds, batch_size=batch_size, drop_last=True, shuffle=False), \
           DataLoader(test_ds, batch_size=batch_size, drop_last=True, shuffle=False)


def create_split_imagenet10_loaders(batch_size, data_prop=1.0, train_val_split=0.8, resize=-1, quick_exec=False, seed=None,
                                  num_workers=0, shuffle_train=True, mean=None, std=None, class_order=None, transform=None):
    train_ds, val_ds, test_ds, tasks = get_split_imagenet10_datasets(data_prop, train_val_split, resize, quick_exec, seed, mean, std, class_order, transform=transform)

    kwargs = {**DL_KWARGS,
              # 'num_workers': num_workers
              }
    train_loaders = [DataLoader(ds, batch_size=batch_size, shuffle=shuffle_train, **kwargs) for ds in train_ds]
    val_loaders = [DataLoader(ds, batch_size=batch_size, shuffle=False, **kwargs) for ds in val_ds]
    test_loaders = [DataLoader(ds, batch_size=batch_size, shuffle=False, **kwargs) for ds in test_ds]

    return train_loaders, val_loaders, test_loaders
