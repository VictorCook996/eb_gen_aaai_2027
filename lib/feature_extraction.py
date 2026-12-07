import os

import torchvision.models as models
import torchvision.transforms as transforms
from torchvision.datasets import CIFAR10, CIFAR100, ImageNet, FakeData
from torch.utils.data import DataLoader
import torch.nn as nn
from lib.config import device, MACHINE_NAME, DatasetConfig

import torch.hub
# Cache pretrained weights in the repository root (not in the user's home directory).
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_PATH = os.path.join(REPO_ROOT, "models")
os.makedirs(MODELS_PATH, exist_ok=True)
torch.hub.set_dir(MODELS_PATH)


def get_feature_extractor(name:str):
    available_extractors = ["resnet18", "resnet50", "resnet152", "mobilenetv2", "mobilenetv3", "cifar10_vgg13_bn", "cifar10_vgg13_bn_small", "", "none"]
    assert name in available_extractors, "Feature extraction with {} is not supported, choose in {}" \
        .format(name, available_extractors)

    if name == "resnet18":
        try:
            weights = models.ResNet18_Weights.DEFAULT
            model = models.resnet18(weights=weights)
            preprocess = weights.transforms()
        except AttributeError:
            # Fallback for older torchvision versions
            print("Legacy torchvision detected, using older loading method...")
            model = models.resnet18(pretrained=True)
            preprocess = transforms.Compose([
                transforms.Resize(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])

    elif name == "resnet50":
        try:
            weights = models.ResNet50_Weights.DEFAULT
            model = models.resnet50(weights=weights)
            preprocess = weights.transforms()
        except AttributeError:
            # Fallback for older torchvision versions
            print("Legacy torchvision detected, using older loading method...")
            model = models.resnet50(pretrained=True)
            preprocess = transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])

    elif name == "resnet152":
        try:
            weights = models.ResNet152_Weights.DEFAULT
            model = models.resnet152(weights=weights)
            preprocess = weights.transforms()
        except AttributeError as e:
            print(e)

    elif name == "mobilenetv2":
        try:
            weights = models.MobileNet_V2_Weights.DEFAULT
            model = models.mobilenet_v2(weights=weights)
            preprocess = weights.transforms()
        except AttributeError as e:
            print(e)

    elif name == "mobilenetv3":
        try:
            weights = models.MobileNet_V3_Small_Weights.DEFAULT
            model = models.mobilenet_v3_small(weights=weights)
            preprocess = weights.transforms()
        except AttributeError as e:
            print(e)

    elif name == "cifar10_vgg13_bn":
        try:
            model = torch.hub.load("chenyaofo/pytorch-cifar-models", "cifar10_vgg13_bn", pretrained=True)
            preprocess = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
            model.classifier = model.classifier[:2]

        except AttributeError as e:
            print(e)

    elif name == "cifar10_vgg13_bn_small":
        try:
            model = torch.hub.load("chenyaofo/pytorch-cifar-models", "cifar10_vgg13_bn", pretrained=True)
            preprocess = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
            model = model.features[:24].append(torch.nn.Flatten(1))

        except AttributeError as e:
            print(e)


    elif name == "none":
        model = nn.Flatten()
        preprocess = None

    model.eval()

    return model.to(device), preprocess

import os
from lib.data import DATA_PATH
def make_dataset_and_feature_extractor(data_cfg:DatasetConfig):

    print("loading data and feature extractor for: ", data_cfg.dataset)

    if data_cfg.dataset in ["cifar10", "cifar100"]:
        model, preprocess = get_feature_extractor(name="resnet18")

        # 3. Setup DataLoader
        print("Preparing datasets {}...".format(data_cfg.dataset.capitalize))
        # Note: download=True will download the dataset if not present in ./data
        if data_cfg.dataset == "cifar10":
            dataset = CIFAR10(root=DATA_PATH, train=True, download=True, transform=preprocess)
        elif data_cfg.dataset == "cifar100":
            dataset = CIFAR100(root=DATA_PATH, train=True, download=True, transform=preprocess)

    elif data_cfg.dataset in ["imagenet"]:

        if "cifar10" in data_cfg.dataset or "cifar100" in data_cfg.dataset:
            extractor = "resnet18"
        elif "imagenet" in data_cfg.dataset:
            extractor = "resnet50"
        elif "mnist" in data_cfg.dataset:
            extractor = "none"
        else:
            raise ValueError(f"dataset {data_cfg.dataset} isn't supported buy this script, choose wan derived from 'cifar10', 'cifar100' or 'imagenet'")

        model, preprocess = get_feature_extractor(name="resnet50")
        # 3. Setup Dataset
        # ImageNet usually requires a manual download and a specific path.

        if DATA_PATH and os.path.exists(DATA_PATH):
            print(f"Loading ImageNet from {DATA_PATH}...")
            try:
                dataset = ImageNet(root=DATA_PATH, split='train', transform=preprocess)
            except Exception as e:
                print(f"Error loading ImageNet: {e}. Falling back to synthetic data.")
                dataset = FakeData(size=100, image_size=(3, 224, 224), num_classes=1000, transform=preprocess)
        else:
            print("No ImageNet path provided or path does not exist. Using synthetic data for demonstration.")
            # Synthetic data mimicking ImageNet train set
            dataset = FakeData(size=100, image_size=(3, 224, 224), num_classes=1000, transform=preprocess)

    else:
        raise ValueError("Dataset {} not supported for this script".format(data_cfg.dataset))

    return model, dataset
