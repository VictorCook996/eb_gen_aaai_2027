# Global DataLoader settings
from lib.config import MACHINE_NAME

import os
import sys
# Debug mode is opt-in via EB_GEN_DEBUG=1 (or a debugger being attached).
IS_DEBUGGING = bool(sys.gettrace()) or os.getenv("EB_GEN_DEBUG", "0") == "1"


if not IS_DEBUGGING:
    if MACHINE_NAME == "vcook-laptop":
        DL_KWARGS = {'num_workers': 4, 'pin_memory': True, "persistent_workers": False, "prefetch_factor":2}
        print("With machine: {}, and arguments: {}".format(MACHINE_NAME, DL_KWARGS))
    elif MACHINE_NAME == "mic_gpu1":
        DL_KWARGS = {'num_workers': 2, 'pin_memory': True, "persistent_workers": False, "prefetch_factor":2}
        # DL_KWARGS = {'pin_memory': True, 'num_workers': 0, "persistent_workers": False, "prefetch_factor":None}
        print("With machine: {}, and arguments: {}".format(MACHINE_NAME, DL_KWARGS))
    else:
        print("Warning: unknown machine name: '{}'".format(MACHINE_NAME))
        DL_KWARGS = {'num_workers': 4, 'pin_memory': True, "persistent_workers": False, "prefetch_factor":None}
else:
    print("Debugging: using default DataLoader arguments")
    DL_KWARGS = {'pin_memory': False, 'num_workers': 0, "persistent_workers": False, "prefetch_factor":None}

print("DL_KWARGS: {}".format(DL_KWARGS))

# Cache datasets in the repository root (not in the user's home directory).
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_PATH = os.path.join(REPO_ROOT, "data")
os.makedirs(DATA_PATH, exist_ok=True)


# Official coarse-label order; entries use torchvision's fine-class names.
_CIFAR100_SUPERCLASSES = {
    "aquatic_mammals": ("beaver", "dolphin", "otter", "seal", "whale"),
    "fish": ("aquarium_fish", "flatfish", "ray", "shark", "trout"),
    "flowers": ("orchid", "poppy", "rose", "sunflower", "tulip"),
    "food_containers": ("bottle", "bowl", "can", "cup", "plate"),
    "fruit_and_vegetables": ("apple", "mushroom", "orange", "pear", "sweet_pepper"),
    "household_electrical_devices": ("clock", "keyboard", "lamp", "telephone", "television"),
    "household_furniture": ("bed", "chair", "couch", "table", "wardrobe"),
    "insects": ("bee", "beetle", "butterfly", "caterpillar", "cockroach"),
    "large_carnivores": ("bear", "leopard", "lion", "tiger", "wolf"),
    "large_man_made_outdoor_things": ("bridge", "castle", "house", "road", "skyscraper"),
    "large_natural_outdoor_scenes": ("cloud", "forest", "mountain", "plain", "sea"),
    "large_omnivores_and_herbivores": ("camel", "cattle", "chimpanzee", "elephant", "kangaroo"),
    "medium_sized_mammals": ("fox", "porcupine", "possum", "raccoon", "skunk"),
    "non_insect_invertebrates": ("crab", "lobster", "snail", "spider", "worm"),
    "people": ("baby", "boy", "girl", "man", "woman"),
    "reptiles": ("crocodile", "dinosaur", "lizard", "snake", "turtle"),
    "small_mammals": ("hamster", "mouse", "rabbit", "shrew", "squirrel"),
    "trees": ("maple_tree", "oak_tree", "palm_tree", "pine_tree", "willow_tree"),
    "vehicles_1": ("bicycle", "bus", "motorcycle", "pickup_truck", "train"),
    "vehicles_2": ("lawn_mower", "rocket", "streetcar", "tank", "tractor"),
}


DATASET_CLASS_LABELS = {
    "mnist": {
        0: "0", 1: "1", 2: "2", 3: "3", 4: "4", 5: "5", 6: "6", 7: "7", 8: "8", 9: "9"
    },
    "mnist1d": {
        0: "0", 1: "1", 2: "2", 3: "3", 4: "4", 5: "5", 6: "6", 7: "7", 8: "8", 9: "9"
    },
    "cifar10": {
        0: "airplane", 1: "automobile", 2: "bird", 3: "cat", 4: "deer", 5: "dog", 6: "frog", 7: "horse", 8: "ship", 9: "truck"
    },
    "core50": {
        0: "0", 1: "1", 2: "2", 3: "3", 4: "4", 5: "5", 6: "6", 7: "7", 8: "8", 9: "9",
        10: "10", 11: "11", 12: "12", 13: "13", 14: "14", 15: "15", 16: "16", 17: "17", 18: "18", 19: "19",
        20: "20", 21: "21", 22: "22", 23: "23", 24: "24", 25: "25", 26: "26", 27: "27", 28: "28", 29: "29",
        30: "30", 31: "31", 32: "32", 33: "33", 34: "34", 35: "35", 36: "36", 37: "37", 38: "38", 39: "39",
        40: "40", 41: "41", 42: "42", 43: "43", 44: "44", 45: "45", 46: "46", 47: "47", 48: "48", 49: "49"
    },
    "cifar100": {
        0: "apple", 1: "aquarium_fish", 2: "baby", 3: "bear", 4: "beaver", 5: "bed", 6: "bee", 7: "beetle", 8: "bicycle", 9: "bottle",
        10: "bowl", 11: "boy", 12: "bridge", 13: "bus", 14: "butterfly", 15: "camel", 16: "can", 17: "castle", 18: "caterpillar", 19:
        "cattle", 20: "chair", 21: "chimpanzee", 22: "clock", 23: "cloud", 24: "cockroach", 25: "couch", 26: "crab", 27: "crocodile", 28: "cup", 29: "dinosaur",
        30: "dolphin", 31: "elephant", 32: "flatfish", 33: "forest", 34: "fox", 35: "girl", 36: "hamster", 37: "house", 38: "kangaroo", 39: "keyboard",
        40: "lamp", 41: "lawn_mower", 42: "leopard", 43: "lion", 44: "lizard", 45: "lobster", 46: "man", 47: "maple_tree", 48: "motorcycle", 49: "mountain",
        50: "mouse", 51: "mushroom", 52: "oak_tree", 53: "orange", 54: "orchid", 55: "otter", 56: "palm_tree", 57: "pear", 58: "pickup_truck", 59: "pine_tree",
        60: "plain", 61: "plate", 62: "poppy", 63: "porcupine", 64: "possum", 65: "rabbit", 66: "raccoon", 67: "ray", 68: "road", 69: "rocket",
        70: "rose", 71: "sea", 72: "seal", 73: "shark", 74: "shrew", 75: "skunk", 76: "skyscraper", 77: "snail", 78: "snake", 79: "spider",
        80: "squirrel", 81: "streetcar", 82: "sunflower", 83: "sweet_pepper", 84: "table", 85: "tank", 86: "telephone", 87: "television", 88: "tiger", 89: "tractor",
        90: "train", 91: "trout", 92: "tulip", 93: "turtle", 94: "wardrobe", 95: "whale", 96: "willow_tree", 97: "wolf", 98: "woman", 99: "worm"
    },
    "super_cifar100": {
        i:sclass for i, sclass in enumerate (_CIFAR100_SUPERCLASSES.keys())
    },
    "imagenet10": {0: "n01440764", 1: "n01443537", 2: "n01484850", 3: "n01491361", 4: "n01494475",
                   5: "n01496331", 6: "n01498041", 7: "n01514668", 8: "n01514859", 9: "n01518878"},
    "mnist_odd_even": {0: "even", 1: "odd", 2: "even", 3: "odd", 4: "even", 5: "odd", 6: "even", 7: "odd", 8: "even", 9: "odd"},
}

DATASET_ALIASES = {
    "mnist": ["mnist", "split_mnist", "permut_mnist"],
    "mnist_odd_even": ["split_mnist_odd_even"],
    "core50": ["core50"],
    "mnist1d": ["mnist1d", "split_mnist1d", "permut_mnist1d"],
    "cifar10": ["cifar10", "split_cifar10", "permut_cifar10"],
    "cifar100": ["cifar100", "split_cifar100", "permut_cifar100"],
    "super_cifar100": ["domain_cifar100"],
    "imagenet10": ["imagenet10", "split_imagenet10", "permut_imagenet10"],
    "mnist_odd_even": ["split_mnist_odd_even"],
}

DATASET_FROM_ALIASE = {
    "mnist": "mnist",
    "mnist1d": "mnist1d",
    "cifar10": "cifar10",
    "core50": "core50",
    "cifar100": "cifar100",
    "domain_cifar100": "super_cifar100",
    "imagenet10": "imagenet10",
    "split_mnist": "mnist",
    "split_mnist_odd_even": "mnist_odd_even",
    "split_mnist1d": "mnist1d",
    "split_cifar10": "cifar10",
    "split_cifar100": "cifar100",
    "split_imagenet10": "imagenet10",
    "permut_mnist": "mnist",
    "permut_mnist1d": "mnist1d",
    "permut_cifar10": "cifar10",
    "permut_cifar100": "cifar100",
    "permut_imagenet10": "imagenet10",
}

__all__ = ["DATA_PATH", "DL_KWARGS", "DATASET_ALIASES", "DATASET_CLASS_LABELS", "DATASET_FROM_ALIASE"]
