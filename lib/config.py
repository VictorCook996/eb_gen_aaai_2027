#%% initial imports
from dataclasses import dataclass, asdict, fields, field, is_dataclass
import json
from typing import Optional
import argparse
from ruamel.yaml import YAML
yaml = YAML(typ="safe")
import abc
import torch
import os
import datetime

from dotenv import load_dotenv
load_dotenv()
ROOT_DIR = os.getenv("ROOT_DIR")

#%% Setting Global variables
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
MACHINE_NAME = os.getenv("MACHINE_NAME")



if device != "cpu":
    print("Setting torch to use tf32 for internal operations")
    # torch.backends.fp32_precision = "tf32"
    # torch.backends.cuda.fp32_precision = "tf32"
    # torch.backends.cudnn.fp32_precision = "tf32"

    torch.backends.fp32_precision = "ieee"
    torch.backends.cuda.fp32_precision = "ieee"
    torch.backends.cudnn.fp32_precision = "ieee"

log_dir = None
log_name = None
writer = None

# print("in config, device is: ", device)

# torch.set_default_device(device)


#%% Logging setup
import logging
import time
import os
from importlib import reload

def setup_logging(name, dir=""):
    """
    Setup the logging device to log into a uniquely created directory.

    Args:
        name: Name of the directory for the log-files.
        dir: Optional sub-directory within log
    """
    # Setup global log name and directory
    global log_name
    log_name = name

    # Setup global logging directory
    global log_dir
    log_dir = os.path.join("log", dir)

    # Create the logging folder if it does not exist already
    if not os.path.isdir(log_dir):
        os.makedirs(log_dir)

    # Need to reload logging as otherwise the logger might be captured by another library
    reload(logging)

    log_file = os.path.join(log_dir, time.strftime("%Y%m%d_%H%M") + "_" + name + ".log")
    while os.path.isfile(log_file):
        log_file = os.path.join(log_dir, time.strftime("%Y%m%d_%H%M%S") + "_" + name + ".log")

    # Setup global logger
    logging.basicConfig(
        level=logging.INFO,
        format="[%(levelname)-5.5s %(asctime)s] %(message)s",
        datefmt='%H:%M:%S',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ])
    return log_file





#%% utils
def has_field(cls, key: str) -> bool:
    if not is_dataclass(cls):
        raise TypeError(f"{cls} is not a dataclass")
    return any(f.name == key for f in fields(cls))


#%%
def dict_to_cli_using_parser(parser, values):
    result = []

    for action in parser._actions:
        # skip special actions like help
        if not action.option_strings:
            continue

        dest = action.dest
        if dest not in values:
            continue

        value = values[dest]

        # Boolean flag (store_true / store_false)
        if isinstance(action, argparse._StoreTrueAction) or isinstance(action, argparse._StoreFalseAction):
            if value:
                result.append(action.option_strings[0])
            continue

        if value is None:
            continue

        # Handle list arguments based on argparse config
        if isinstance(value, (list, tuple)):
            if action.nargs:
                # nargs="+" / "*" / N → single flag followed by multiple values
                result.append(action.option_strings[0])
                result.extend(map(str, value))
            else:
                # action="append" → repeated flags
                for v in value:
                    result.extend([action.option_strings[0], str(v)])
            continue

        # Standard key-value
        result.extend([action.option_strings[0], str(value)])
    return result


#%% pretty color formatting for config prints
import re
import shutil

try:
    from rich.console import Console
    from rich.table import Table
    _HAS_RICH = True
    _console = Console()
except ImportError:
    _HAS_RICH = False

# Regex to remove ANSI escape codes when measuring width
ANSI_RE = re.compile(r'\x1b\[[0-9;]*m')

def strip_ansi(s: str) -> str:
    return ANSI_RE.sub('', s)

def visible_len(s: str) -> int:
    return len(strip_ansi(s))

def colorize_pair(k, v):
    """Subtle colors: faint grey keys, light blue values."""
    return f"\033[90m{k}\033[0m=\033[94m{v}\033[0m"

def pad_ansi(s: str, width: int) -> str:
    """Pad visible width (ignoring ANSI escape sequences)."""
    pad = width - visible_len(s)
    return s + " " * max(0, pad)




#%% Base Config class
@dataclass
class IConfig(metaclass=abc.ABCMeta):

    @classmethod
    def from_args(cls):
        parser = argparse.ArgumentParser()
        cls.add_arguments(parser=parser)
        args = parser.parse_args()
        return cls.from_parsed_args(args)

    @classmethod
    def from_parsed_args(cls, args):
        config_dict = vars(args)
        valid_fields = {k: v for k, v in config_dict.items()
               if has_field(cls, k) and v is not None}

        return cls(**valid_fields)

    @classmethod
    def from_json(cls, file_path: str="default_cfg.json", etc=True):
        with open(file_path, 'r') as file:
            config_dict = yaml.load(file)
        return cls.from_dict(config_dict)

    @classmethod
    def from_yaml(cls, file_path:str):
        with open(file_path, 'r') as file:
            config_dict = yaml.load(file)
        return cls.from_dict(config_dict)


    @classmethod
    @abc.abstractmethod
    def add_arguments(cls, parser:argparse.ArgumentParser):
        pass

    @classmethod
    def from_dict(cls, config_dict):
        # Filter only valid fields

        valid_fields = {k: v for k, v in config_dict.items()
                       if has_field(cls, k) and v is not None}
        return cls(**valid_fields)

    def to_dict(self):
        return asdict(self)

    def to_yaml(self, file_path: str):
        with open(file_path, 'w') as file:
            yaml.dump(self.to_dict(), file)

    def to_json(self, file_path: str):
        with open(file_path, 'w') as file:
            json.dump(self.to_dict(), file, indent=4)

    def compare(self, other, exclude: list[str] = None):
        """
        Compare this config instance with another dataclass-based config instance.

        Args:
            other: another dataclass instance of the same type.
            exclude: optional list of field names to ignore during comparison.

        Returns:
            tuple:
                - are_equal (bool): True if no differences found.
                - n_differences (int): number of differing fields.
                - differences (dict): mapping field_name -> (self_value, other_value)
        """
        if exclude is None:
            exclude = []

        if not is_dataclass(other):
            raise TypeError("`other` must be a dataclass instance")

        if type(self) is not type(other):
            raise TypeError(f"Cannot compare different config types: {type(self)} vs {type(other)}")

        diffs = {}
        for f in fields(self):
            name = f.name
            if name in exclude:
                continue
            v_self = getattr(self, name)
            v_other = getattr(other, name)
            # Use Python equality semantics; adjust here if you need tolerance for floats, etc.
            if v_self != v_other:
                diffs[name] = (v_self, v_other)

        return (len(diffs) == 0, len(diffs), diffs)


    def __str__(self):
        """Very compact, subtly colored, multi-column printer."""
        name = type(self).__name__

        # key=value colored items
        items = [
            colorize_pair(k, repr(v))
            for k, v in self.to_dict().items()
        ]

        # Terminal width or fallback
        width = shutil.get_terminal_size((100, 20)).columns

        col_width = 28
        cols = max(1, width // col_width)

        # Split into rows
        rows = [items[i:i + cols] for i in range(0, len(items), cols)]

        # Subtle title in faint green
        formatted = [f"\033[92m[{name}]\033[0m"]

        # Rows with no blank lines
        for row in rows:
            padded = [pad_ansi(item, col_width) for item in row]
            formatted.append(" ".join(padded))

        return "\n".join(formatted)

    __repr__ = __str__

    def process(self):
        pass

    def for_logger(self):
        d = self.to_dict()
        return d


#%% InputRegenConfig
@dataclass
class InputRegenConfig(IConfig):
    damage_frac:float = 0.0  # Fraction of input features to damage for partial input experiments
    input_target:bool = False  # Whether to use the input as target for energy computation
    langevin_noise:float = 0.0  # Amount of Langevin noise during input reconstruction
    gen_chain_len: int = 1  # Number of chain points for sampling.
    gen_relax_tol: float = -1  # Tolerance for relaxation during generation
    gen_n_relax: int = 500  # Maximum number f relaxation steps for generation
    in_beta_ratio: float = 10.0
    neg_input_beta: bool = False


    @classmethod
    def add_arguments(cls, parser:argparse.ArgumentParser):
        super().add_arguments(parser)
        parser.add_argument("--damage_frac", type=float, default=argparse.SUPPRESS,
                            help="Fraction of input features to damage for partial input experiments")

        parser.add_argument("--input_target", default=argparse.SUPPRESS, action='store_true',
                            help="Whether to use the input as target for energy computation")

        parser.add_argument("--langevin_noise", type=float, default=argparse.SUPPRESS,
                            help="Amount of Langevin noise during input reconstruction")
        parser.add_argument("--gen_chain_len", type=int, default=argparse.SUPPRESS,
                            help="Number of chain points for sampling.")
        parser.add_argument("--gen_relax_tol", type=float, default=argparse.SUPPRESS,
                            help="Tolerance for relaxation during generation")
        parser.add_argument("--gen_n_relax", type=int, default=argparse.SUPPRESS,
                            help="Maximum number of relaxation steps for generation")

        parser.add_argument("--in_beta_ratio", type=float, default=argparse.SUPPRESS,
                            help="Ratio of input beta to output beta during training.")
        parser.add_argument("--neg_input_beta", action='store_true', default=argparse.SUPPRESS,
                            help="Whether to use negative input beta during training.")

    @classmethod
    def from_json(cls, file_path: str="default_cfg.json", etc=True):
        if "_cfg.json" not in file_path:
            file_path = os.path.join(file_path, "regen_cfg.json")
        if etc:
            return super().from_json(os.path.join("etc", "regen", file_path))
        else:
            return super().from_json(file_path)


    def process(self):
        super().process()
        if (not self.input_target) or (self.in_beta_ratio == 0):
            self.in_beta_ratio = 0.0
            self.input_target = False
            self.neg_input_beta = False

        if self.gen_chain_len == -1:
            self.gen_chain_len = self.gen_n_relax

    def for_logger(self):
        d = super().for_logger()
        d["gen"] = {"chain_len": d["gen_chain_len"], "relax_tol": d["gen_relax_tol"], "n_relax": d["gen_n_relax"]}
        d.pop("gen_chain_len")
        d.pop("gen_relax_tol")
        d.pop("gen_n_relax")
        d["in_target"] = {"bool": d["input_target"], "beta_ratio": d["in_beta_ratio"], "neg_beta": d["neg_input_beta"]}
        d.pop("input_target")
        d.pop("in_beta_ratio")
        d.pop("neg_input_beta")
        return d

from lib.config import MACHINE_NAME

#%% DatasetConfig
@dataclass
class DatasetConfig(IConfig):
    dataset: str = "mnist"
    data_frac: float = 1.0
    resize: float = -1
    train_val_split: float = 0.8
    batch_size: Optional[int] = None  # Optional, can be overridden by RunConfig
    mean: Optional[float] = None
    std: Optional[float] = None
    data_aug: bool = False  # Whether to use data augmentation (only for CIFAR10 currently)
    pre_scaled: bool = False

    @classmethod
    def add_arguments(cls, parser:argparse.ArgumentParser):
        super().add_arguments(parser)
        parser.add_argument("--dataset", type=str, default=argparse.SUPPRESS,
                            choices=["mnist", "fmnist", "kmnist", "mnist1d", "cifar10", "cifar100", "imagenet", "imagenet10",
                                     "split_mnist", "split_fmnist", "split_kmnist", "split_cifar10", "split_cifar100", "split_imagenet10",
                                     "permut_mnist", "split_mnist_odd_even", "core50", "domain_cifar100"],
                            help="Name of the dataset to be used. Currently supported: mnist")

        parser.add_argument("--data_frac", type=float, default=argparse.SUPPRESS,
                            help="Fraction of the overall data to be used.")

        parser.add_argument("--resize", type=float, default=argparse.SUPPRESS,
                            help="Used in case one desires to reduce the sizes of the used images"+
                                "If <=0, images will keep their original size."+
                                "If >0 and <=1, reduce size to a fraction {resize} of its original size."+
                                "If >1, reduce to a size of {resize} pixels.")

        parser.add_argument("--train_val_split", type=float, default=argparse.SUPPRESS,
                            help="Fraction of the training data to be used for validation.")

        parser.add_argument("--batch_size", type=int, default=argparse.SUPPRESS,
                            help="Size of mini batches during training.")

        parser.add_argument("--mean", type=float, default=argparse.SUPPRESS,
                            help="Mean for data normalization. If None, normalization is applied based on non linearity."+\
                                "If -1, default data normalizaion is applied.")

        parser.add_argument("--std", type=float, default=argparse.SUPPRESS,
                            help="Standard deviation for data normalization.")

        parser.add_argument("--data_aug", action='store_true', default=argparse.SUPPRESS,
                            help="Whether to use data augmentation (only for CIFAR10 currently).")

        parser.add_argument("--pre_scaled", action='store_true', default=argparse.SUPPRESS,
                            help="Whether to pre-scale data.")


    @classmethod
    def from_json(cls, file_path: str="default_cfg.json", etc=True):
        if "_cfg.json" not in file_path:
            file_path = os.path.join(file_path, "data_cfg.json")
        if etc:
            return super().from_json(os.path.join("etc", "data", file_path))
        else:
            return super().from_json(file_path)

    def for_logger(self):
        d = super().for_logger()
        d["transforms"] = {"resize": d["resize"], "data_aug": d["data_aug"], "mean": d["mean"], "std": d["std"]}
        d.pop("resize")
        d.pop("data_aug")
        d.pop("mean")
        d.pop("std")
        return d

    def process(self):
        super().process()

        assert (not self.pre_scaled or self.resize>0), "if using pre-scaling, resize should be postitive"
        self.resize = int(self.resize)

@dataclass
class DataStreamConfig(DatasetConfig):
    n_tasks: int = 5
    amputated_n_tasks: int = None
    class_order: str = "default"
    class_order_list: Optional[list[int]]= None  # Optional, can be overridden by RunConfig

    @classmethod
    def add_arguments(cls, parser:argparse.ArgumentParser):
        super().add_arguments(parser)

        parser.add_argument("--n_tasks", type=int, default=argparse.SUPPRESS,
                            help="Number of tasks to be used in the continual learning scenario.")
        parser.add_argument("--amputated_n_tasks", type=int, default=argparse.SUPPRESS,
                            help="Number of tasks to actually be used (n_tasks also serves to construct the task structure to begin with).")
        parser.add_argument("--class_order", type=str, choices=["random", "seed", "list", "default"], default=argparse.SUPPRESS,
                            help="Type of class order to be used for the tasks."+"If 'random', a random order will be used."+
                                "If 'seed', a random order will be used but determined by the seed."+
                                "If 'list', the class order will be provided by the user through --class_order_list."+
                                "If 'default', the default order will be used (0,1,2,...).")
        parser.add_argument("--class_order_list", type=str, nargs="+", default=argparse.SUPPRESS,
                            help="Class order for the tasks, space-separated list of integers."+
                                " If not provided, a random order will be used.")


    def process(self):
        super().process()
        if self.class_order == "list":

            if isinstance(self.class_order_list, list) and len(self.class_order_list) == 1: # single string with comma-separated indexes, inside a length-1 list
                self.class_order_list = self.class_order_list[0]

            # if self.class_order_list is None:
            #     raise ValueError("class_order is set to 'list' but no class_order_list is provided.")
            # elif isinstance(self.class_order_list, list) and len(self.class_order_list) > 1: # list of string label indexes
            #     pass
            # else: # single string with comma-separated indexes
            #     if isinstance(self.class_order_list, list): # string is inside a length-1 list
            #         self.class_order_list = self.class_order_list[0]
            #     if ',' in self.class_order_list:
            #         self.class_order_list = self.class_order_list.split(',')
            # 
            # self.class_order_list = [int(c) for c in self.class_order_list]

            if len(self.class_order_list) == 1:
                raise ValueError("class_order_list only contains one element.")

    def for_logger(self):
        d = super().for_logger()
        d["tasks"] = {"nb": d["n_tasks"], "amputated_nb": d["amputated_n_tasks"],
                      "class_order": d["class_order"], "class_order_list": d["class_order_list"]}
        d.pop("n_tasks")
        d.pop("amputated_n_tasks")
        d.pop("class_order")
        d.pop("class_order_list")
        return d



#%% ModelConfig
@dataclass
class ModelConfig(IConfig):
    cost: str = "cross_entropy"
    dimensions: Optional[list[int]] = None  # Optional, can be overridden by RunConfig
    hidden_size: int = 100
    w_init_type: str = "normal"
    w_init_var: Optional[str] = None
    w_init_std: Optional[float] = None
    w_init_gain: float = 1.0
    nonlinearity: str|list[str] = "sigmoid"
    save_model: Optional[str] = None  # Optional, can be overridden by RunConfig
    load_model: Optional[str] = None


    @classmethod
    def add_arguments(cls, parser:argparse.ArgumentParser):
        super().add_arguments(parser)
        parser.add_argument("--cost", choices=["cross_entropy", "squared_error"], default=argparse.SUPPRESS,
                            help="Supervised learning cost function.")

        parser.add_argument("--dimensions", type=int, nargs="+",
                            default=argparse.SUPPRESS, help="activation layer sizes (inludes input and output sizes)")

        parser.add_argument("--hidden_size", type=int, default=argparse.SUPPRESS,
                            help="Dimensions of the hidden layer of the network.")

        parser.add_argument("--w_init_type", type=str, choices=["uniform", "normal", "binormal", "orthogonal",
                                                                "xavier-normal", "xavier-uniform", "kaiming-normal", "kaiming-uniform", "custom"],
                            default=argparse.SUPPRESS, help="Type of weight initialization distribution.")

        parser.add_argument("--w_init_var", type=str, default=argparse.SUPPRESS,
                            help="Type of weight initialization distribution ('kaiming', 'xavier').")

        parser.add_argument("--w_init_std", type=float, default=argparse.SUPPRESS,
                            help="Standard deviation for weight initialization.")

        parser.add_argument("--w_init_gain", type=float, default=argparse.SUPPRESS,
                            help="Gain factor for weight initialization.")

        parser.add_argument("--nonlinearity", nargs='+', choices=["id", "leaky_relu", "relu", "sigmoid", "sigm", "hard_sigmoid", "h_sigm",
                                                                  "tanh", "h_tanh", "c-ep_h_sigm", "binary", "zeroed_binary", "heavyside"],
                            default=argparse.SUPPRESS, help="Nonlinearity between network layers.")

        parser.add_argument("--save_model", type=str, default=None, nargs='?', const="",
                        help="Where to save the model. If argument is called but no path specified, default path is used.\
                            If not called, model will not be saved")

        parser.add_argument("--load_model", type=str, default=argparse.SUPPRESS,
                        help="Where to load the model. If argument is called but no path specified, no model will be loaded.\
                            If not called, model will not be loaded")

    @classmethod
    def from_json(cls, file_path: str="default_cfg.json", etc=True):
        if "_cfg.json" not in file_path:
            file_path = os.path.join(file_path, "model_cfg.json")
        if etc:
            return super().from_json(os.path.join("etc", "model", file_path))
        else:
            return super().from_json(file_path)

    def process(self):
        super().process()
        if self.w_init_var is None:
            if isinstance(self.nonlinearity, list):
                for nl in self.nonlinearity:
                    if nl not in ["id", "identity"]:
                        break
            else:
                nl = self.nonlinearity

            if nl in ["id", "leaky_relu", "relu", "sigmoid", "sigm", "hard_sigmoid", "h_sigm",
                      "tanh", "h_tanh", "c-ep_h_sigm", "binary", "zeroed_binary", "heavyside"]:
                self.w_init_var = "xavier"
            elif nl in ["leaky_relu", "relu"]:
                self.w_init_var = "kaiming"
            else:
                raise ValueError(f"Nonlinearity \"{nl}\" not supported.")
        elif self.w_init_var in ["kaiming", "xavier"]:
            pass
        else:
            raise ValueError(f"w_init_var string \"{self.w_init_var}\" not supported. Use 'kaiming' or 'xavier'.")

        if self.dimensions is not None:
            self.hidden_size = sum(self.dimensions[1:-1])

    def for_logger(self):
        d = super().for_logger()

        if isinstance(d["nonlinearity"], list):
            for nl in d["nonlinearity"]:
                if nl not in ["id", "identity"]:
                    break
            d["nls"] = {"list": d["nonlinearity"], "n":nl}

            for idx, nl in enumerate(d["nls"]["list"]):
                d["nls"][f"{idx}"] = nl
        d.pop("nonlinearity")


        if d["dimensions"] is None: d["dimensions"] = []

        d["dims"] = {"list": d["dimensions"]}
        for idx, el in enumerate(d["dims"]["list"]):
            d["dims"][f"{idx}"] = el
        # d.pop("dimensions")

        d["w_init"] = {"n": d["w_init_type"], "var": d["w_init_var"], "std": d["w_init_std"], "gain": d["w_init_gain"]}
        d.pop("w_init_type")
        d.pop("w_init_var")
        d.pop("w_init_std")
        d.pop("w_init_gain")

        return d

# def default_activation_range(init_type, nl, state_range=None):
#     """Initializes state neurons as a single state vector."""

#     if state_range is not None:
#         if init_type == "uniform":
#             pass
#         elif init_type == "normal":
#             mean, std = (state_range[0] + state_range[1]) / 2, (state_range[1] - state_range[0]) / 6
#             state_range = (mean, std)
#     else:
#         if init_type == "uniform":
#             if nl in ["h_sigm", "hard_sigmoid", "sigm", "sigmoid", "c-ep_h_sigm", "c-ep_sigm"]:
#                 state_range = (-1.0, 1.0)
#             elif nl in ["tanh", "h_tanh"]:
#                 state_range = (-1.0, 1.0)
#             else:
#                 raise NotImplementedError(f"Uniform state initialization not implemented for nonlinearity {nl}.")

#         elif init_type == "normal":
#             if nl in ["h_sigm", "hard_sigmoid", "sigm", "sigmoid", "c-ep_h_sigm", "c-ep_sigm"]:
#                 state_range = (0.0, 0.5)
#             elif nl in ["tanh", "h_tanh"]:
#                 state_range = (0, 0.35)
#             else:
#                 raise NotImplementedError(f"Uniform state initialization not implemented for nonlinearity {nl}.")
#     return state_range


@dataclass
class EBMConfig(ModelConfig):
    dt: float = 0.1
    n_relax: int = 100
    relax_tol: float = 1e-5
    state_optimizer: str|None = None  # optimizer for state relaxation, e.g., 'adam', 'sgd', None for simple gradient descent
    nag: bool = False  # whether to use Nesterov accelerated gradient during relaxation (valid only when state_optimizer is sgd)
    momentum: float = 0.0  # momentum factor for state relaxation (valid only when state_optimizer is sgd)
    in_cost: str = "squared_error"

    state_init: str = "uniform"  # type of state initialization: null, uniform, normal
    state_min: Optional[float] = None
    state_max: Optional[float] = None
    state_range: Optional[tuple[float, float]] = (-1.0, 1.0)  # internal use only
    zero_output: bool = False

    softmax: bool = False  # whether to apply softmax on output layer during state relaxation
    input_act: bool = False  # Whether hidden layer non linearity is also applied on the input state layer
    no_output_act: bool = False  # Whether hidden layer non linearity is also applied on the output state layer

    @classmethod
    def add_arguments(cls, parser:argparse.ArgumentParser):
        super().add_arguments(parser)

        parser.add_argument("--dt", type=float, default=argparse.SUPPRESS,
                            help="timestep during dynamical system state relaxation.")
        parser.add_argument("--n_relax", type=int, default=argparse.SUPPRESS,
                            help="maximum number of steps during dynamical system state relaxation.")
        parser.add_argument("--relax_tol", type=float, default=argparse.SUPPRESS,
                            help="minimum update amplitude tolerance during dynamical system state relaxation.")

        parser.add_argument("--state_optimizer", type=str, choices=["adam", "adagrad", "sgd", "none"], default=argparse.SUPPRESS,
                            help="Optimizer for state relaxation. If 'none', simple gradient descent is used.")
        parser.add_argument("--nag", action='store_true', default=argparse.SUPPRESS,
                            help="Whether to use Nesterov accelerated gradient during relaxation (valid only when state_optimizer is sgd).")
        parser.add_argument("--momentum", type=float, default=argparse.SUPPRESS,
                            help="Momentum factor for state relaxation (valid only when state_optimizer is sgd).")
        parser.add_argument("--in_cost", choices=["cross_entropy", "squared_error"], default=argparse.SUPPRESS,
                            help="Input cost function.")

        parser.add_argument("--state_init", type=str, default=argparse.SUPPRESS, help="Type of state initialization: null, uniform",
                            choices=["null", "uniform", "normal"])
        parser.add_argument("--state_min", type=float, default=argparse.SUPPRESS, help=" Min for uniform state initialization")
        parser.add_argument("--state_max", type=float, default=argparse.SUPPRESS, help=" Max for uniform state initialization")
        parser.add_argument("--state_range", type=float, nargs=2, default=argparse.SUPPRESS, help=" Range for uniform state initialization")

        parser.add_argument("--zero_output", action="store_true", help="Whether to initialize output neurons to zero")
        parser.add_argument("--softmax", action="store_true", help="Whether to apply softmax on output layer during state relaxation")

        parser.add_argument("--input_act", default=argparse.SUPPRESS, action='store_true',
                            help="Whether hidden layer non linearity is also applied on the input state layer")
        parser.add_argument("--no_output_act", default=argparse.SUPPRESS, action='store_true',
                            help="Whether hidden layer non linearity is also applied on the output state layer")


    def process(self):
        super().process()
        if (self.state_optimizer == "none") or (self.state_optimizer == "adam"):
            if self.state_optimizer == "none":
                self.state_optimizer = None
            self.nag = False
            self.momentum = 0.0

        if isinstance(self.nonlinearity, list):
            for i,nl in enumerate(self.nonlinearity):
                if nl not in ["id", "identity"]:
                    break
                if i == len(self.nonlinearity)-1:
                    raise ValueError("no expected non linearity was found in the non linearity list: {}".format(self.nonlinearity))
        else:
            nl = self.nonlinearity

        assert (self.state_min is not None and self.state_max is not None) or self.state_range is not None, "state_min and state_max cannot both be None"

        if self.state_min is not None and self.state_max is not None:
            self.state_range = (self.state_min, self.state_max)
        else:
            self.state_range = None

        # self.state_range = default_activation_range(self.state_init, nl, state_range)
        if self.state_range is not None:
            self.state_min, self.state_max = self.state_range
        else:
            self.state_min, self.state_max = None, None

        if self.state_init == "none":
            self.zero_output = True

    def for_logger(self):
        d = super().for_logger()
        d["relax"] = {"dt": d["dt"], "n_relax": d["n_relax"], "relax_tol": d["relax_tol"]}
        d.pop("dt")
        d.pop("n_relax")
        d.pop("relax_tol")
        d["state_optimizer"] = {"n": d["state_optimizer"], "nag": d["nag"], "momentum": d["momentum"]}
        d.pop("nag")
        d.pop("momentum")
        d["state_init"] = {"n": d["state_init"], "min": d["state_min"], "max": d["state_max"], "zero_output": d["zero_output"]}
        d.pop("state_min")
        d.pop("state_max")
        d.pop("zero_output")
        return d


@dataclass
class LayeredEBMConfig(EBMConfig):
    archi_type:str = None
    weight_structure:str = None
    nb_params:int = 100000
    pools:list[str] = ""
    archi:list[str] = None

    fc:list[int] = None  # fully connected layers sizes

    channels:list[int] = None
    kernels:list[int] = None
    strides:list[int] = None
    paddings:list[int] = None
    layer_lrs:list[float] = None

    no_bias:bool = False

    nb_hidden_blocks:int = None

    in_type:list[str] = None
    out_type:list[str] = None

    style:str = "mine"  # style of regularization computation: "mine" or "c-ep_paper"


    @classmethod
    def add_arguments(cls, parser:argparse.ArgumentParser):
        super().add_arguments(parser)

        parser.add_argument("--archi_type", type=str, default=argparse.SUPPRESS,
                            help="weight architecture type", choices=["dense", "cnn"])

        parser.add_argument("--weight_structure", type=str, default=argparse.SUPPRESS,
                            help="weight structuration", choices=["layered"])

        parser.add_argument("--nb_params", type=int, default=argparse.SUPPRESS,
                            help="Objective for number of parameters of the model")

        parser.add_argument('--pools', type = str, default = argparse.SUPPRESS, help='pooling')
        # m for "max", a for "avg"

        parser.add_argument('--archi', nargs='+', type = str, default = argparse.SUPPRESS,
                            help='architecture of the network,  cv for conv layer, fc for fully connected layer,' \
                            'Example: cv cv fc')
        # cv for conv layer, fc for fully connected layer.

        parser.add_argument('--fc', nargs='+', type = int, default = argparse.SUPPRESS, help='fully connected layer sizes')

        parser.add_argument('--channels', nargs='+', type = int, default = argparse.SUPPRESS, help='channels of the convnet')

        parser.add_argument('--kernels', nargs='+', type = int, default = argparse.SUPPRESS, help='kernels sizes of the convnet')

        parser.add_argument('--strides', nargs='+', type = int, default = argparse.SUPPRESS, help='strides of the convnet')
        parser.add_argument('--paddings', nargs='+', type = int, default = argparse.SUPPRESS, help='paddings of the conv layers')

        parser.add_argument('--layer_lrs', nargs='*', type = float, default = argparse.SUPPRESS,
                            help='learning rates for each layer, -1 if keep default lr, all layers if not specified')

        parser.add_argument("--no_bias", action='store_true', default=argparse.SUPPRESS,
                            help="Whether the layers have bias terms.")

        parser.add_argument("--in_type", type=str, nargs=2, default=argparse.SUPPRESS,
                            help="Type of input connection: interior or exterior, full or first")

        parser.add_argument("--out_type", type=str, nargs=2, default=argparse.SUPPRESS,
                            help="Type of output connection: interior or exterior, full or last")
        parser.add_argument("--style", type=str, choices=["mine", "c-ep_paper"], default=argparse.SUPPRESS,
                            help="Style of regularization computation: 'mine' or 'c-ep_paper'")

    def process(self):
        super().process()
        self.nb_conv_layers = 0
        self.nb_fc_layers = 0

        if self.archi is not None:
            for layer_type in self.archi:
                if layer_type == "cv":
                    self.nb_conv_layers += 1
                elif layer_type == "fc":
                    self.nb_fc_layers += 1
        else:
            for _ in self.kernels:
                self.nb_conv_layers += 1

            for _ in self.fc:
                self.nb_fc_layers += 1

        if self.nb_hidden_blocks is None:
            self.nb_hidden_blocks = self.nb_conv_layers + self.nb_fc_layers - 1  # excluding input and output layers

        if self.nb_conv_layers > 0:
            self.archi_type = "cnn"

        if isinstance(self.nonlinearity, list):
            if len(self.nonlinearity) == 1:
                self.nonlinearity = self.nonlinearity * self.nb_hidden_blocks
                self.nonlinearity = ["id"] + self.nonlinearity
        elif isinstance(self.nonlinearity, str):
            self.nonlinearity = [self.nonlinearity for _ in range(self.nb_hidden_blocks)]
            self.nonlinearity = ["id"] + self.nonlinearity

        if self.style == "mine" and self.state_init == "null":
            self.state_init = "uniform"



    def for_logger(self):
        d = super().for_logger()
        # Remove large lists for logging
        # d.pop('archi', None)

        d["archi"] = {"n": self.archi_type, "nb_conv_layers": 0, "nb_fc_layers": 0}
        d.pop("archi_type")

        for layer_type in d["archi"]:
            if layer_type == "cv":
                d["archi"]["nb_conv_layers"] += 1
            elif layer_type == "fc":
                d["archi"]["nb_fc_layers"] += 1

        d["archi"]["nb_hidden_blocks"] = d["archi"]["nb_conv_layers"] + d["archi"]["nb_fc_layers"] - 2

        for key in ['channels', 'kernels', 'strides', 'paddings', "pools", "layer_lrs"]:
            # excluding input and output layers

            if d[key] is not None:
                d["archi"][key] = {"list": ",".join([str(i) for i in d[key]])}
                for idx, el in enumerate(d[key]):
                    d["archi"][key][f"{idx}"] = el
                d.pop(key)

        return d


@dataclass
class ExpCarvedEBMConfig(EBMConfig):

    archi_type:str = "layered"
    nb_hidden_blocks:int = 1
    nb_params:int = None
    self_type:str = "none"
    inter_type:str = "dense"
    self_args:float = None
    inter_args:float = None
    self_frac:float = None
    self_kernel_size:int = 3
    inter_frac:float = None
    in_type:list[str] = None
    out_type:list[str] = None
    in_bias:bool = False
    no_hidden_bias:bool = False
    no_out_bias:bool = False

    @classmethod
    def add_arguments(cls, parser:argparse.ArgumentParser):
        super().add_arguments(parser)

        parser.add_argument("--weight_structure", type=str, default="carved_mat",
                            help="weight structuration", choices=["carved_mat"])

        parser.add_argument("--archi_type", type=str, default=argparse.SUPPRESS,
                            help="weight architecture type", choices=["layered", "clustered", "recurrent"])

        parser.add_argument("--nb_hidden_blocks", "--nb_hidden", type=int, default=argparse.SUPPRESS,
                            help="Number of hidden blocks (layers/clusters), not accounting for input and output layers")

        parser.add_argument("--nb_params", type=int, default=argparse.SUPPRESS,
                            help="Objective for number of parameters of the model")

        parser.add_argument("--self_type", type=str, default=argparse.SUPPRESS,
                            help="Type of self-connection, add fraction value for sparse", choices=["dense", "sparse", "local", "none"])

        parser.add_argument("--self_frac", type=float, default=argparse.SUPPRESS,
                            help="Fraction for small or sparse self connections")

        parser.add_argument("--self_kernel_size", type=int, default=argparse.SUPPRESS,
                            help="Kernel size for local self connections")

        parser.add_argument("--inter_type", type=str, default=argparse.SUPPRESS,
                            help="Type of inter-connection, add fraction value for sparse and small",
                            choices=["dense", "sparse", "small", "none"])

        parser.add_argument("--inter_frac", type=float, default=argparse.SUPPRESS,
                            help="Fraction for small or sparse inter connections")

        parser.add_argument("--in_type", type=str, nargs='+', default=argparse.SUPPRESS,
                            help="Type of input connection: interior or exterior, full or first")

        parser.add_argument("--out_type", type=str, nargs='+', default=argparse.SUPPRESS,
                            help="Type of output connection: interior or exterior, full or last")

        parser.add_argument("--in_bias", default=argparse.SUPPRESS, action="store_true",
                            help="Whether a bias parameter is used for input nodes, useless if hard clamped training")

        parser.add_argument("--no_hidden_bias", default=argparse.SUPPRESS, action="store_true",
                            help="Whether a bias parameter is used for hidden nodes")

        parser.add_argument("--no_out_bias", default=argparse.SUPPRESS, action="store_true",
                            help="Whether a bias parameter is used for output nodes")


    def process(self):
        super().process()
        if self.self_type == "sparse":
            self.self_args = {"frac": float(self.self_frac)}
        elif self.self_type == "local":
            self.self_args = {"kernel_size": self.self_kernel_size}
        else:
            self.self_args = {}
        self.self_type = self.self_type
        if self.inter_type == "sparse" or self.inter_type == "small":
            self.inter_args = {"frac": float(self.inter_frac)}
        else:
            self.inter_args = {}
        self.inter_type = self.inter_type

    def for_logger(self):
        d = super().for_logger()

        d["archi"] = {
            "n": d["archi_type"],
            "nb_hidden_blocks": d["nb_hidden_blocks"],
            "nb_params": d["nb_params"],
            "self": {
                "n": d["self_type"],
                "args": d["self_args"],
            },
            "inter": {
                "n": d["inter_type"],
                "args": d["inter_args"],
            },
        }

        if self.self_type == "sparse":
            d["archi"]["self"]["frac"] = d["self_frac"]
        elif self.self_type == "local":
            d["archi"]["self"]["kernel_size"] = d["self_kernel_size"]
        if self.inter_type == "sparse":
            d["archi"]["inter"]["frac"] = d["inter_frac"]

        d.pop("archi_type")
        d.pop("nb_hidden_blocks")
        d.pop("nb_params")

        d.pop("self_type")
        d.pop("self_frac")
        d.pop("self_kernel_size")
        d.pop("self_args")
        d.pop("inter_type")
        d.pop("inter_frac")
        d.pop("inter_args")

        d["io"] = {
            "in_type": d["in_type"],
            "out_type": d["out_type"],
            "in_bias": d["in_bias"],
            "hidden_bias": not d["no_hidden_bias"],
            "out_bias": not d["no_out_bias"],
        }
        d.pop("in_type")
        d.pop("out_type")
        d.pop("in_bias")
        d.pop("no_hidden_bias")
        d.pop("no_out_bias")

        return d


@dataclass
class BPBMConfig(ModelConfig):
    cost: str = "cross_entropy"
    @classmethod
    def add_arguments(cls, parser:argparse.ArgumentParser):
        super().add_arguments(parser)
        parser.add_argument("--cost", choices=["cross_entropy", "squared_error"], default=argparse.SUPPRESS,
                        help="Supervised learning cost function.")

#%% TrainingConfig
@dataclass
class TrainingConfig(IConfig):
    epochs: int = 10
    val_freq: int = 5
    lr: float|None = 1e-3
    lr_list: list[float]|None = None
    weight_decay: float = 0.0
    optimizer: str = "adam"
    iter: int = -1

    clamp: str = "hard"

    lr_scheduler: str = None


    @classmethod
    def add_arguments(cls, parser:argparse.ArgumentParser):
        super().add_arguments(parser)
        parser.add_argument("--epochs", type=int, default=argparse.SUPPRESS,
                        help="Number of epochs to train.")
        parser.add_argument("--val_freq", type=int, default=argparse.SUPPRESS,)
        parser.add_argument("--lr", type=float, default=argparse.SUPPRESS,
                        help="Learning rate of the optimizer.")
        parser.add_argument("--lr_list", nargs='+', type = float, default = argparse.SUPPRESS,
                            help="List of block/layer-wise learning rates. Replaces the single value learning rate argument.")
        parser.add_argument("--weight_decay", type=float, default=argparse.SUPPRESS,
                        help="Weight decay (L2 regularization) coefficient.")
        parser.add_argument("--optimizer", choices=["adam", "adagrad", "sgd", "matrix_adam"],
                            default=argparse.SUPPRESS, help="Optimizer used to train the model.")
        parser.add_argument("--iter", type=int, default=argparse.SUPPRESS,
                        help="Number of iterations: number of batches to train per epoch.")
        parser.add_argument("--method", choices=["ep", "chl", "implicit"], default=argparse.SUPPRESS,
                        help="Type d'algorithme d'entraînement.")

        parser.add_argument("--clamp", type=str, choices=["hard", "soft", "soft_joint"], default=argparse.SUPPRESS,
                            help="Clamping method to use during training.")

        parser.add_argument("--lr_scheduler", type=str, choices=["step", "plateau", "cosine", "exp"], default=argparse.SUPPRESS,
                            help="Type of learning rate scheduler to use, choose from step, plateau, cosine, or exp.\
                                  If not specified, no scheduler is used.")

    @classmethod
    def from_json(cls, file_path: str="default_cfg.json", etc=True):
        if "_cfg.json" not in file_path:
            file_path = os.path.join(file_path, "train_cfg.json")
        if etc:
            return super().from_json(os.path.join("etc", "train", file_path), etc=False)
        else:
            return super().from_json(file_path, etc=False)

    def process(self):
        if self.lr_list is not None:
            self.lr = self.lr_list[0]
        super().process()

    def for_logger(self):
        d = super().for_logger()
        d["optim"] = {"n": d["optimizer"], "weight_decay": d["weight_decay"]}

        if d["lr_list"] is not None:
            lr_list = {"list": ",".join([str(i) for i in d["lr_list"]])}
            for idx, el in enumerate(d["lr_list"]):
                lr_list[f"{idx}"] = el
            d["optim"]["lrs"] = lr_list

        else:
            d["optim"]["lr"] = d["lr"]

        d.pop("lr")
        d.pop("lr_list")
        d.pop("weight_decay")

        if d["lr_scheduler"] is not None:
            d["optim"]["lr_scheduler"] = d["lr_scheduler"]
        d.pop("lr_scheduler")

        return d


@dataclass
class EqPropConfig(TrainingConfig):
    method: str = "ep"
    beta: float = 0.1
    nudge_n_relax: int = -1
    reduced_bias: bool = False

    @classmethod
    def add_arguments(cls, parser:argparse.ArgumentParser):
        super().add_arguments(parser)
        parser.add_argument("--beta", type=float, default=argparse.SUPPRESS,
                        help="Beta parameter for EqProp.")
        parser.add_argument("--nudge_n_relax", type=int, default=argparse.SUPPRESS,
                        help="Number of relaxation steps during the nudge phase.")
        parser.add_argument("--reduced_bias", action='store_true', default=argparse.SUPPRESS,
                            help="Whether to use reduced bias during training.")

    @classmethod
    def from_json(cls, file_path: str="default_cfg.json", etc=True):
        if "_cfg.json" not in file_path:
            file_path = os.path.join(file_path, "train_cfg.json")
        if etc:
            return super().from_json(os.path.join("etc", "train", file_path), etc=False)
        else:
            return super().from_json(file_path, etc=False)

    def process(self):
        if self.lr_list is not None:
            self.lr = self.lr_list[0]
        super().process()

    def for_logger(self):
        d = super().for_logger()
        d["method"] = "ep"
        d["ep"] = {"beta": d["beta"], "reduced_bias": d["reduced_bias"], "nudge_n_relax": d["nudge_n_relax"]}
        d.pop("beta")
        d.pop("reduced_bias")
        d.pop("nudge_n_relax")
        return d


@dataclass
class ImplicitDiffConfig(TrainingConfig):
    cg_rtol: float = 1e-6
    cg_atol: float = 0
    cg_max_iter: int = 250
    damping: float = 0.0
    strict: bool = False
    method: str = "implicit_diff"
    adj_solver: str = "minres"

    @classmethod
    def add_arguments(cls, parser:argparse.ArgumentParser):
        super().add_arguments(parser)
        parser.add_argument("--adj_solver", "--solver", dest="solver", choices=["cg", "minres"],
                            default=argparse.SUPPRESS, help="Adjoint linear solver")
        parser.add_argument("--cg-rtol", type=float, default=1e-6, help="Adjoint solver relative tolerance")
        parser.add_argument("--cg-atol", type=float, default=0, help="Adjoint solver absolute tolerance")
        parser.add_argument("--cg-max-iter", type=int, default=250, help="Adjoint solver maximum number of iterations")
        parser.add_argument("--damping", type=float, default=0.0, help="Damping factor")
        parser.add_argument("--strict", action="store_true", help="Strict mode")


    @classmethod
    def from_json(cls, file_path: str="default_cfg.json", etc=True):
        if "_cfg.json" not in file_path:
            file_path = os.path.join(file_path, "train_cfg.json")
        if etc:
            return super().from_json(os.path.join("etc", "train", file_path), etc=False)
        else:
            return super().from_json(file_path, etc=False)

    def process(self):
        if self.lr_list is not None:
            self.lr = self.lr_list[0]
        super().process()

    def for_logger(self):
        d = super().for_logger()
        d["method"] = "implicit_diff"
        d["implicit_diff"] = {
            "adj_solver": self.adj_solver,
            "cg_rtol": self.cg_rtol,
            "cg_atol": self.cg_atol,
            "cg_max_iter": self.cg_max_iter,
            "damping": self.damping,
            "strict": self.strict,
        }
        d.pop("adj_solver")
        d.pop("cg_rtol")
        d.pop("cg_atol")
        d.pop("cg_max_iter")
        d.pop("damping")
        d.pop("strict")
        return d


#%% ContinualLearnerConfig
@dataclass
class ContinualLearnerConfig(IConfig):
    cl_strat: str|list[str] = None
    replay_mem_size: int = None

    reg_lambda: float = None
    reg_decay: float = None

    weight_replay_loss: float = 1.0
    weight_replay_loss_factor: float = 1.0
    is_weighted_replay: bool = False
    replay_size_ratio: float = 1.0
    replay_size_increase: int = 1

    gen_eq_outputs: bool = False

    wake: float = 0.0

    dyn_beta_mode: str = "none"  # mode for dynamic beta modification: "none", "geometric", "power"
    dyn_beta_factor: float = None  # factor for dynamic beta modification

    is_trained: bool = False  # whether the model is untrained at the start of the CL scenario

    reset_optim: bool = False # whether or not to reset optimizer parameters between tasks

    replay_delay: int = 0  # number of iterations to wait before generating replay data

    @classmethod
    def add_arguments(cls, parser:argparse.ArgumentParser):
        super().add_arguments(parser)

        parser.add_argument("--cl_strat", type=str, nargs="*", default=argparse.SUPPRESS,
                            help="Type of continual learning strategy (current choices: 'FT', 'SI', 'ER', 'GEN', 'EB_GEN', 'none'). If not provided or empty, FineTuning (FT) is used by default. \
                                Strategies can be cumulated if compatible, e.g. --cl_strat SI ER. \
                                If incompatible strategies are provided, an error is raised by the CLStrat flag class.")
        parser.add_argument("--wake", type=float, default=argparse.SUPPRESS,
                            help="If <=0, training won't include a wake phase."+
                                "If >0 and <=1, the wake phase will last {wake} * {relaxation steps}."+
                                "If >1, the wake phase will last {wake} steps.")

        parser.add_argument("--replay_mem_size", type=int, default=argparse.SUPPRESS,
                            help="Size of the replay memory (number of samples).")
        parser.add_argument("--reg_lambda", type=float, default=argparse.SUPPRESS,
                            help="Regularization strength for EWC/SI.")
        parser.add_argument("--reg_decay", type=float, default=argparse.SUPPRESS,
                            help="Decay factor for the regularization term.")

        parser.add_argument("--weight_replay_loss", type=float, default=argparse.SUPPRESS,
                            help="Weight of the replay loss.")
        parser.add_argument("--weight_replay_loss_factor", type=float, default=argparse.SUPPRESS,
                            help="Factor by which to multiply the replay loss.")
        parser.add_argument("--is_weighted_replay", action="store_true", default=argparse.SUPPRESS,
                            help="Whether to use weighted replay.")
        parser.add_argument("--replay_size_ratio", type=float, default=argparse.SUPPRESS,
                            nargs="+", help="Ratio of the replay size.")
        parser.add_argument("--replay_size_increase", type=float, default=argparse.SUPPRESS,
                            help="Amount by which to increase the replay size.")

        parser.add_argument("--gen_eq_outputs", action="store_true", default=argparse.SUPPRESS,
                            help="EB-Gen parameter, whether to generate outputs which are at equilibrium for the corresponding inputs.")

        parser.add_argument("--dyn_beta_mode", type=str, choices=["none", "geometric", "power"], default=argparse.SUPPRESS,
                            help="Mode for dynamic beta modification: 'none', 'geometric', 'power'.")
        parser.add_argument("--dyn_beta_factor", type=float, default=argparse.SUPPRESS,
                            help="Factor for dynamic beta modification.")

        parser.add_argument("--is_trained", action="store_true", default=argparse.SUPPRESS,
                            help="Whether the model is trained at the start of the CL scenario.")

        parser.add_argument("--reset_optim", action="store_true", default=argparse.SUPPRESS,
                            help="whether or not to reset optimizer parameters between tasks.")

        parser.add_argument("--replay_delay", type=int, default=argparse.SUPPRESS,
                            help="number of iterations to wait before generating replay data.")

    @classmethod
    def from_json(cls, file_path: str="default_cfg.json", etc=True):
        if "_cfg.json" not in file_path:
            file_path = os.path.join(file_path, "cl_cfg.json")
        if etc:
            return super().from_json(os.path.join("etc", "data", file_path), etc=False)
        else:
            return super().from_json(file_path, etc=False)

    def process(self):
        super().process()

        if isinstance(self.replay_size_ratio, list) and len(self.replay_size_ratio) == 1:
            self.replay_size_ratio = self.replay_size_ratio[0]

    def for_logger(self):
        d = super().for_logger()

        if isinstance(d["cl_strat"], list):
            cl_strat = {"list": ",".join(d["cl_strat"])}
            for idx, strat in enumerate(d["cl_strat"]):
                cl_strat[f"{idx}"] = strat
        else:
            cl_strat = d["cl_strat"]

        d["cl"] = {
            "strat": cl_strat,
            "wake": d["wake"],
            "is_trained": d["is_trained"],
            "reset_optim": d["reset_optim"],
        }
        d.pop("cl_strat")
        d.pop("wake")
        d.pop("is_trained")
        d.pop("reset_optim")

        d["replay"] = {
            "mem_size": d["replay_mem_size"],
            "delay": d["replay_delay"],
            "gen_eq_outputs": d["gen_eq_outputs"],
            "size_ratio": d["replay_size_ratio"],
            "size_increase": d["replay_size_increase"],
            "is_weighted": d["is_weighted_replay"],
            "weight_loss": d["weight_replay_loss"],
            "weight_loss_factor": d["weight_replay_loss_factor"],
        }
        d.pop("replay_mem_size")
        d.pop("replay_delay")
        d.pop("gen_eq_outputs")
        d.pop("replay_size_ratio")
        d.pop("replay_size_increase")
        d.pop("is_weighted_replay")
        d.pop("weight_replay_loss")
        d.pop("weight_replay_loss_factor")

        d["reg"] = {
            "lambda": d["reg_lambda"],
            "decay": d["reg_decay"],
        }
        d.pop("reg_lambda")
        d.pop("reg_decay")

        d["dyn_beta"] = {
            "mode": d["dyn_beta_mode"],
            "factor": d["dyn_beta_factor"],
        }
        d.pop("dyn_beta_mode")
        d.pop("dyn_beta_factor")

        return d




#%% WandBConfig
import os

@dataclass
class WandBConfig(IConfig):
    project: str = "tmp"
    entity: Optional[str] = os.getenv("WANDB_ENTITY")
    wandb_tags: Optional[list[str]] = None
    run_name: Optional[str] = None  # Optional, can be overridden by RunConfig
    run_id: Optional[str] = None
    url: Optional[str] = None

    @classmethod
    def add_arguments(cls, parser:argparse.ArgumentParser):
        super().add_arguments(parser)
        parser.add_argument("--project", type=str, default=argparse.SUPPRESS,
                            help="WandB project name.")
        parser.add_argument("--entity", type=str, default=argparse.SUPPRESS,
                            help="WandB entity name.")
        parser.add_argument("--wandb_tags", type=str, nargs="*", default=argparse.SUPPRESS,
                            help="WandB tags, space-separated list of strings.")
        parser.add_argument("--run_name", type=str, default=argparse.SUPPRESS,
                            help="WandB run name.")
        parser.add_argument("--run_id", type=str, default=argparse.SUPPRESS,
                            help="WandB run ID.")
        parser.add_argument("--url", type=str, default=argparse.SUPPRESS,
                            help="WandB run URL.")

    @classmethod
    def from_json(cls, file_path: str="default_cfg.json", etc=True):
        if "_cfg.json" not in file_path:
            file_path = os.path.join(file_path, "wandb_cfg.json")
        if etc:
            return super().from_json(os.path.join("etc", "wandb", file_path), etc=False)
        else:
            return super().from_json(file_path, etc=False)

    def for_logger(self):
        d = super().for_logger()

        if d["wandb_tags"] is not None:
            tags = {"list": ",".join(d["wandb_tags"])}
            for idx, tag in enumerate(d["wandb_tags"]):
                tags[f"{idx}"] = tag
        else:
            tags = None

        d["wandb"] = {
            "project": d["project"],
            "entity": d["entity"],
            "tags": tags,
            "run_name": d["run_name"],
            "run_id": d["run_id"],
            "url": d["url"],
        }
        d.pop("project")
        d.pop("entity")
        d.pop("wandb_tags")
        d.pop("run_name")
        d.pop("run_id")
        d.pop("url")

        return d

#%% RunConfig

@dataclass
class RunConfig(IConfig):
    seed: Optional[int] = None
    log_dir: str = ""
    quick_exec: bool = False
    verbose: int = 1
    wandb_log: bool = False

    @classmethod
    def add_arguments(cls, parser:argparse.ArgumentParser):
        super().add_arguments(parser)
        parser.add_argument("--seed", type=int, default=argparse.SUPPRESS,
                        help="Random seed for pytorch")
        parser.add_argument("--log_dir", type=str, default=argparse.SUPPRESS,
                        help="Subdirectory within ./log/ to store logs.")
        parser.add_argument("--quick_exec", action='store_true', default=argparse.SUPPRESS,
                            help="Whether or not to allow a partial execution for the sake.")
        parser.add_argument("--verbose", type=int, choices=[0,1,2], default=argparse.SUPPRESS,
                            help="Level of desired verbosity.")
        parser.add_argument("--wandb_log", action='store_true', default=argparse.SUPPRESS,
                            help="Whether or not to log to wandb.")
    @classmethod
    def from_json(cls, file_path: str="default_cfg.json", etc=True):
        if "_cfg.json" not in file_path:
            file_path = os.path.join(file_path, "run_cfg.json")
        if etc:
            return super().from_json(os.path.join("etc", "run", file_path), etc=False)
        else:
            return super().from_json(file_path, etc=False)

    def process(self):
        # Reproducibility: default to a fixed seed instead of a timestamp.
        if self.seed is None or self.seed == -1:
            self.seed = 0

    def for_logger(self):
        d = super().for_logger()

        d["run"] = {
            "seed": d["seed"],
            "log_dir": d["log_dir"],
            "quick_exec": d["quick_exec"],
            "verbose": d["verbose"],
            "wandb_log": d["wandb_log"],
        }
        d.pop("seed")
        d.pop("log_dir")
        d.pop("quick_exec")
        d.pop("verbose")
        d.pop("wandb_log")

        return d


#%% Distance Config
@dataclass
class SDistConfig(IConfig):

    # Dynamic sampling parameters
    nb_tests: int = 2048
    clamped_input: bool = False
    take_ref_at: str = "start"  # "start", "first", "first_few"

    # Sliced Wasserstein distance parameters
    num_projections: int = 500
    p: int = 2
    use_pca: bool = False
    sw_dist: bool = False # Whether to compute Sliced Wasserstein distance.

    # Plug in KL divergence parameters
    sigma: float = 1.0
    bandwidth: str = "scott"
    cov_str: str = "eye"
    sym_kl: bool = False
    loo: bool = False
    kl_div: bool = False  # whether to compute KL divergence instead of Wasserstein distanceX
    sdist_bs: int = 256

    @classmethod
    def add_arguments(cls, parser:argparse.ArgumentParser):
        super().add_arguments(parser)
        parser.add_argument("--nb_tests", type=int, default=argparse.SUPPRESS)
        parser.add_argument("--clamped_input", action="store_true", default=argparse.SUPPRESS)
        parser.add_argument("--take_ref_at", type=str, default=argparse.SUPPRESS, choices=["start", "first", "first_few"],
                            help="When computing distances, whether to take the reference state just before learning the first batch ('start')\
                                or right after ('first'), or after having learned a few -at the second distance update- batches ('first_few').\
                                defaults to 'start'.")
        parser.add_argument("--sdist_bs", type=int, default=argparse.SUPPRESS,
                            help="Batch size to use when computing energy surface distances.")

        parser.add_argument("--sw_dist", action="store_true", default=argparse.SUPPRESS,
                            help="Whether to compute Sliced Wasserstein distance.")
        parser.add_argument("--num_projections", type=int, default=argparse.SUPPRESS,
                            help="Number of random projections to use for estimating the Wasserstein distance.")
        parser.add_argument("--p", type=int, default=argparse.SUPPRESS,
                            help="Order of the Wasserstein distance.")
        parser.add_argument("--use_pca", action="store_true",
                            help="Whether to use PCA for projections instead of random projections.")

        parser.add_argument("--kl_div", action="store_true", default=argparse.SUPPRESS,
                            help="Whether to compute KL divergence instead of Wasserstein distance.")
        parser.add_argument("--sigma", type=float, default=argparse.SUPPRESS)
        parser.add_argument("--bandwidth", type=str, choices=["fixed", "scott", "silverman"],
                            default=argparse.SUPPRESS)
        parser.add_argument("--cov_str", type=str, choices=["eye", "diag", "full"],
                            default=argparse.SUPPRESS)
        parser.add_argument("--sym_kl", action="store_true", default=argparse.SUPPRESS)
        parser.add_argument("--loo", action="store_true", default=argparse.SUPPRESS)



    @classmethod
    def from_json(cls, file_path: str="default_cfg.json", etc=True):
        if "_cfg.json" not in file_path:
            file_path = os.path.join(file_path, "dist_cfg.json")
        if etc:
            return super().from_json(os.path.join("etc", "dist", file_path), etc=False)
        else:
            return super().from_json(file_path, etc=False)


    def process(self):
        super().process()
        if self.bandwidth == "fixed":
            self.bandwidth = float(self.sigma)

    def for_logger(self):
        d = super().for_logger()

        d["sdist"] = {
            "nb_tests": d["nb_tests"],
            "clamped_input": d["clamped_input"],
            "take_ref_at": d["take_ref_at"],
            "batch_size": d["sdist_bs"],
            "sw": {
                "bool": d["sw_dist"],
                "num_proj": d["num_projections"],
                "p": d["p"],
                "use_pca": d["use_pca"],
            },
            "kl": {
                "bool": d["kl_div"],
                "sigma": d["sigma"],
                "bandwidth": d["bandwidth"],
                "cov": d["cov_str"],
                "sym": d["sym_kl"],
                "loo": d["loo"],
            },
        }
        d.pop("nb_tests")
        d.pop("clamped_input")
        d.pop("take_ref_at")
        d.pop("sdist_bs")
        d.pop("sw_dist")
        d.pop("num_projections")
        d.pop("p")
        d.pop("use_pca")
        d.pop("kl_div")
        d.pop("sigma")
        d.pop("bandwidth")
        d.pop("cov_str")
        d.pop("sym_kl")
        d.pop("loo")

        return d


#%% process configs

def process_configs(data: DatasetConfig, model: ModelConfig, training: TrainingConfig, run: RunConfig):
    if run.quick_exec:
        data.data_frac = 0.2
        data.train_val_split = 0.5
        if model.save_model is not None:
            archi = getattr(model, "archi", None) or getattr(model, "archi_type", "model")
            model.save_model = os.path.join("quick_exec", archi + "_" + model.cost + "_" + data.dataset)
        training.epochs = 1
        training.val_freq = 1
        run.verbose = 2
        run.log_dir = os.path.join(run.log_dir, "quick_exec")

    if (data.mean is None) or (data.std is None):
        if isinstance(model.nonlinearity, list):
            for nl in model.nonlinearity:
                if nl not in ["id", "identity"]:
                    break
        else:
            nl = model.nonlinearity

        if nl in ["sigmoid", "hard_sigmoid", "sigm", "h_sigm", "c-ep_h_sigm", "c-ep_sigm", "binary", "heavyside"]:
            data.mean = 0.5
            data.std = 0.5
        elif nl in ["tanh", "hard_tanh", "h_tanh", "zeroed_binary"]:
            data.mean = 0.5
            data.std = 0.5
        elif nl in ["relu", "leaky_relu"]:
            data.mean = -1
            data.std = 1.0
        elif nl in ["identity", "id", "relu", "leaky_relu"]:
            data.mean = None
            data.std = None
        else:
            raise ValueError(f"Data normalization parameters mean and std are not specified, and cannot be inferred from nonlinearity \"{model.nonlinearity}\".")
    elif (data.mean == -1) or (data.std == -1):
        if data.mean == -1:
            data.mean = None
        if data.std == -1:
            data.std = None
    if training.method == "ep":
        if training.nudge_n_relax == -1:
            training.nudge_n_relax = model.n_relax


    if model.save_model is not None:
        pass
        # if model.save_model == "":
        #     model.save_model = os.path.join("saved_models", model.archi + "_" + model.cost + "_" + data.dataset + "_" +
        #                                     datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
        # else:
        #     model.save_model = os.path.join("saved_models", model.save_model)

        # save_model_path = model.save_model
        # while os.path.exists(save_model_path):
        #     save_model_path = os.path.join(model.save_model, "_" + datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
        # os.makedirs(save_model_path)


def process_kl_exp_config(dist_cfg:SDistConfig, data_cfg:DataStreamConfig):
    if dist_cfg.quick_exec:
        dist_cfg.nb_tests = data_cfg.batch_size



#%% config builder
import os
from typing import TypeVar

# class Config(DatasetConfig, ModelConfig, TrainingConfig, RunConfig):
#     """
#     A combined configuration class that inherits from DatasetConfig, ModelConfig, TrainingConfig, and RunConfig.
#     It allows for dynamic loading and argument parsing.
#     """
#     @classmethod
#     def add_arguments(cls, parser:argparse.ArgumentParser):
#         super().add_arguments(parser)
#
#     @classmethod
#     def from_json(cls, data: str=None, model: str=None, train: str=None, run: str=None):
#         return cls.from_dict({**DatasetConfig.from_json(data),
#                               **ModelConfig.from_json(model),
#                               **TrainingConfig.from_json(train),
#                               **RunConfig.from_json(run)})


TD = TypeVar('TD', bound=DatasetConfig)
TM = TypeVar('TM', bound=ModelConfig)
TT = TypeVar('TT', bound=TrainingConfig)
TR = TypeVar('TR', bound=RunConfig)


def argparse_configs(data: type[TD]=DatasetConfig, model: type[TM]=ModelConfig, training: type[TT]=TrainingConfig, run: type[TR]=RunConfig):
    parser = argparse.ArgumentParser()
    data.add_arguments(parser)
    model.add_arguments(parser)
    training.add_arguments(parser)
    run.add_arguments(parser)
    args = parser.parse_args()
    return args



#%% Main

if __name__ == "__main__":

    """
    run command: python3 -m lib.config --data_frac 0.5 --archi layered_dense --lr 0w.01 --dt 0.12
    """

    model_cfg = EBMConfig.from_json()
    assert model_cfg.archi == "fully_connected", "archi should be 'fully_connected' after loading from default json"

    model_cfg = ModelConfig.from_json("test.json")

    assert model_cfg.archi == "fully_connected_free_nodes", "archi should be 'fully_connected_free_nodes' after loading from json"

    args = argparse_configs(model=EBMConfig)
    data_cfg = DatasetConfig.from_parsed_args(args=args)
    model_cfg = EBMConfig.from_parsed_args(args=args)

    assert model_cfg.archi == "layered_dense", "archi should be 'layered_dense' after loading from args"
    assert model_cfg.dt == 0.12, "dt should be 0.01 after loading from args"
    train_cfg = TrainingConfig.from_parsed_args(args=args)
    run_cfg=RunConfig(quick_exec=True)
    process_configs(data=data_cfg, model=model_cfg, training=train_cfg, run=run_cfg)
    assert run_cfg.quick_exec, "run_cfg.quick_exec should be True"
    assert data_cfg.data_frac == 0.1, "data_cfg.data_frac should be 0.1 after quick_exec"

__all__ = ["InputRegenConfig", "DatasetConfig", "DataStreamConfig", "ModelConfig",
           "EBMConfig", "LayeredEBMConfig", "ExpCarvedEBMConfig", "BPBMConfig",
           "TrainingConfig", "EqPropConfig", "ImplicitDiffConfig", "ContinualLearnerConfig", "WandBConfig", "RunConfig",
           "SDistConfig", "dict_to_cli_using_parser", "setup_logging", "process_configs"]
