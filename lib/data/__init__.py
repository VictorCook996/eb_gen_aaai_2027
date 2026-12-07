from .utils import (
    _build_standard_loaders,
    class_order,
    get_class_labels,
)

from .vars import (
    DL_KWARGS,
    DATASET_ALIASES,
    DATASET_CLASS_LABELS,
    DATASET_FROM_ALIASE,
    DATA_PATH
)

from .imagenet_10 import get_imagenet10_datasets, get_split_imagenet10_datasets, \
    create_imagenet10_loaders, create_split_imagenet10_loaders

from .mnist import (
    get_mnist_datasets,
    get_split_mnist_datasets,
    get_split_mnist_odd_even_datasets,
    get_permuted_mnist_datasets,
    create_mnist_loaders,
    create_split_mnist_loaders,
    create_split_mnist_odd_even_loaders,
    create_permuted_mnist_loaders,
)

from .cifar10 import (
    get_cifar10_datasets,
    get_split_cifar10_datasets,
    create_cifar10_loaders,
    create_split_cifar10_loaders,
)

from .tiny_imagenet import (
    get_tiny_imagenet_datasets,
    get_split_tiny_imagenet_datasets,
    create_tiny_imagenet_loaders,
    create_split_tiny_imagenet_loaders,
)

from .imagenet import (
    create_imagenet_loaders,
    create_split_imagenet_loaders,
    )

from .pre_upscaling_datasets import (
    get_cifar10_datasets_upscaled,
    get_cifar100_datasets_upscaled,
    get_split_cifar10_datasets_upscaled,
    get_split_cifar100_datasets_upscaled,
    create_cifar10_loaders_upscaled,
    create_cifar100_loaders_upscaled,
    create_split_cifar10_loaders_upscaled,
    create_split_cifar100_loaders_upscaled
    )



from torch.utils.data import DataLoader, Dataset


from typing import Tuple, Optional, List, Union

try:
    from avalanche.benchmarks import dataset_benchmark
except ImportError:
    dataset_benchmark = None


#%% Create datasets
def get_datasets(
    dataset: str, data_prop: float = 1.0, train_val_split: float = 0.8,
    resize: int = -1, quick_exec: bool = False, seed: Optional[int] = None,
    mean=None, std=None, class_order=None, transform=None, pre_scaled=False,
    num_tasks: int = 5,
) -> Tuple[List[Union[Dataset, List[Dataset]]], List[Union[Dataset, List[Dataset]]], List[Union[Dataset, List[Dataset]]]]:

    if pre_scaled:
        dataset += "_prescaled"

    # Mapping dataset names to their respective functions
    loaders_map = {
        "mnist": get_mnist_datasets,
        "cifar10": get_cifar10_datasets,
        "imagenet10": get_imagenet10_datasets,
        "split_mnist": get_split_mnist_datasets,
        "split_cifar10": get_split_cifar10_datasets,
        "split_imagenet10": get_split_imagenet10_datasets,
    }
    if dataset in loaders_map:
        if "split" in dataset:
            return loaders_map[dataset](data_prop, train_val_split, resize, quick_exec, seed,
                                        mean, std, class_order, transform)
        else:
            return loaders_map[dataset](train_val_split, data_prop, resize,
                                        quick_exec, False, mean, std, transform)
    elif dataset == "permut_mnist":
        train_datasets, val_datasets, test_datasets, _ = get_permuted_mnist_datasets(
            num_tasks, 64, data_prop, train_val_split,
            resize, quick_exec, seed, mean, std, transform)
        return train_datasets, val_datasets, test_datasets
    else:
        raise ValueError(f"Unknown dataset name: {dataset}")




#%% Continual Loaders

def create_loaders(
    dataset: str, batch_size: int, data_prop: float = 1.0, train_val_split: float = 0.8,
    resize: int = -1, quick_exec: bool = False, seed: Optional[int] = None,
    num_workers: int = 0, shuffle_train: bool = True, mean=None, std=None, class_order=None, transform=None,
    pre_scaled=False, num_tasks: int = 5
) -> Tuple[List[Union[DataLoader, List[DataLoader]]], List[Union[DataLoader, List[DataLoader]]], List[Union[DataLoader, List[DataLoader]]]]:

    if pre_scaled:
        dataset += "_prescaled"

    # Mapping dataset names to their respective functions
    loaders_map = {
        "mnist": create_mnist_loaders,
        "cifar10": create_cifar10_loaders,
        "imagenet10": create_imagenet10_loaders,
        "split_mnist": create_split_mnist_loaders,
        "split_cifar10": create_split_cifar10_loaders,
        "split_imagenet10": create_split_imagenet10_loaders,
    }

    if dataset in loaders_map:
        if "split" in dataset:
            if num_workers == -1:
                num_workers = DL_KWARGS["num_workers"]
            return loaders_map[dataset](batch_size, data_prop, train_val_split, resize, quick_exec, seed,
                                        num_workers, shuffle_train, mean, std, class_order, transform)
        else:
            return loaders_map[dataset](batch_size, train_val_split, data_prop, resize,
                                        quick_exec, False, mean, std, transform)
    elif dataset == "permut_mnist":
        t, v, te = create_permuted_mnist_loaders(num_tasks, batch_size, data_prop, train_val_split, resize, quick_exec, seed, num_workers, shuffle_train, mean, std, transform)
        return t, v, te
    else:
        raise ValueError(f"Unknown dataset name: {dataset}")


def create_avalanche_benchmark(
    dataset: str, data_prop: float = 1.0, train_val_split: float = 0.8,
    resize: int = -1, quick_exec: bool = False, seed: Optional[int] = None,
    mean=None, std=None, class_order=None, transforms=None, pre_scaled=False,
    num_tasks: int = 5
):
    """
    Creates an Avalanche benchmark object for the specified dataset.
    """

    if pre_scaled:
        dataset += "_prescaled"

    if dataset_benchmark is None:
        raise ImportError("Avalanche is not installed. Please install it to use this functionality.")

    # Mapping dataset names to their respective dataset-getting functions
    datasets_map = {
        "mnist": get_mnist_datasets,
        "cifar10": get_cifar10_datasets,
        "imagenet10": get_imagenet10_datasets,
        "split_mnist": get_split_mnist_datasets,
        "split_cifar10": get_split_cifar10_datasets,
        "split_imagenet10": get_split_imagenet10_datasets,
    }

    if dataset in datasets_map:
        if "split" in dataset:
            train_ds_list, val_ds_list, test_ds_list, _ = datasets_map[dataset](
                data_prop=data_prop, train_val_split=train_val_split, resize=resize,
                quick_exec=quick_exec, seed=seed, mean=mean, std=std, class_order=class_order, transform=transforms
            )
        else:
            train_ds, val_ds, test_ds = datasets_map[dataset](
                train_val_split=train_val_split, data_prop=data_prop, resize=resize,
                quick_exec=quick_exec, mean=mean, std=std, augment=False, transform=transforms
            )
            train_ds_list, val_ds_list, test_ds_list = [train_ds], [val_ds], [test_ds]
    elif dataset == "permut_mnist":
        train_ds_list, val_ds_list, test_ds_list, permutations = get_permuted_mnist_datasets(
            num_tasks, 64, data_prop, train_val_split, resize, quick_exec, seed, mean, std, transforms
        )
        print("permutations", permutations)
    elif dataset == "domain_cifar100":
        train_ds_list, val_ds_list, test_ds_list, domains = get_domain_incremental_cifar100_datasets(
            data_prop=data_prop, train_val_split=train_val_split, resize=resize,
            quick_exec=quick_exec, seed=seed, mean=mean, std=std,
            transform=transforms
        )
        print("domains", domains)
    else:
        raise ValueError(f"Unknown dataset name: {dataset}")

    if train_ds_list is None:
        return None

    benchmark = dataset_benchmark(
        train_datasets=train_ds_list,
        test_datasets=test_ds_list,
        other_streams_datasets={"val": val_ds_list}
    )

    return benchmark
