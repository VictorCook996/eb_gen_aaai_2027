# MIT License

# Copyright (c) 2020 Simon Schug, João Sacramento

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import random

import torch

from lib import cost, config
import numpy as np
from torch.nn import functional as F

from .utils_ import *


def set_seed(seed: int):
    """Seed Python, NumPy and PyTorch RNGs for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_activation(name:str, module=False):

    if name == 'relu':
        if module:
            phi_l = torch.nn.ReLU()
        else:
            phi_l = torch.relu
    elif name == "leaky_relu":
        if module:
            phi_l = torch.nn.LeakyReLU()
        else:
            phi_l = lambda x: torch.nn.functional.leaky_relu(x, negative_slope=0.05)
    elif name == 'softplus':
        if module:
            phi_l = torch.nn.Softplus()
        else:
            phi_l = torch.nn.functional.softplus
    elif name in ['sigmoid', 'sigm']:
        if module:
            phi_l = torch.nn.Sigmoid()
        else:
            phi_l = torch.nn.functional.sigmoid
    elif name in ['hard_sigmoid', 'h_sigm']:
        if module:
            # raise NotImplementedError("HardSigmoid module not tested yet.")
            phi_l = torch.nn.Hardsigmoid()
        else:
            # phi_l = torch.nn.functional.hardsigmoid
            phi_l = lambda x: torch.clamp(x, min=0, max=1)
    elif name in ['tanh']:
        if module:
            phi_l = torch.nn.Tanh()
        else:
            phi_l = torch.tanh
    elif name in ['hard_tanh', 'h_tanh']:
        if module:
            raise NotImplementedError("HardTanh module not available for some reason.")
            phi_l = torch.nn.Hardtanh()
        else:
            phi_l = lambda x: torch.clamp(x, min=-1, max=1)
    elif name in ['c-ep_h_sigm']:
        if module:
            raise NotImplementedError("Custom hard sigmoid module not tested yet.")
        else:
            phi_l = lambda x: (1+F.hardtanh(x-1))*0.5
    elif name in ['c-ep_sigm']:
        if module:
            raise NotImplementedError("Custom hard sigmoid module not tested yet.")
        else:
            phi_l = lambda x: 1/(1+torch.exp(-4*(x-0.5)))
    elif name in ['heavyside']:
        if module:
            raise NotImplementedError("Heavyside module not available for some reason.")
        else:
            phi_l = lambda x: torch.heaviside(x, torch.ones_like(x)*0.5)
    elif name in ['binary']:
        if module:
            raise NotImplementedError("Heavyside module not available for some reason.")
        else:
            phi_l = lambda x: torch.heaviside(x-0.5, torch.ones_like(x)*0.5)
    elif name in ['zeroed_binary']:
        if module:
            raise NotImplementedError("Zeroed binary module not available for some reason.")
        else:
            phi_l = lambda x: 2*torch.heaviside(x, torch.ones_like(x)*0.5) - 1
    elif name == 'id' or name == 'identity':
        if module:
            phi_l = torch.nn.Identity()
        else:
            phi_l = lambda x: x
    else:
        raise ValueError(f'Nonlinearity \"{name}\" not defined.')
    if module:
        phi_l.__class__.__name__ = name
    else:
        if phi_l.__name__ == '<lambda>':
            phi_l.__name__ = name
    return phi_l


def create_activations(names:str|list[str], n_layers, module=False, output_act=False, input_act=True):
    """
    Create  activation functions for every layer of the network.

    Args:
        name: Name of the activation function
        n_layers: Number of layers
        hn: Whether or not the model in question is a Hopfield Network
        module : Whether or not to return nn.Module objects
    Returns:
        List of activation functions for every layer
    """

    if isinstance(names, list):
        if len(names) > 1:
            assert len(names) == n_layers, f"Length of names list ({len(names)}) does not match number of layers ({n_layers})."
        else:
            names = names[0]

    if isinstance(names, str):
        names = [names for _ in range(n_layers)]

    if not input_act:
        names[0] = 'id'

    if not output_act:
        names[-1] = 'id'  # Output layer activation same as last hidden layer


    phi_list = []
    for name in names:
        phi_l = create_activation(name, module=module)
        phi_list.append(phi_l)

    return phi_list


def create_cost(name, beta):
    """
    Create a supervised learning cost function used to nudge
    the network towards a desired state during training.

    Args:
        name: Name of the cost function
        beta: Scalar weighting factor of the cost function

    Returns:
        CEnergy object
    """
    if name is None:
        return None
    if name == "squared_error":
        return cost.SquaredError(beta)
    elif name == "cross_entropy":
        return cost.CrossEntropy(beta)
    else:
        raise ValueError("Cost function \"{}\" not defined".format(name))

def create_loss_function(name):
    """
    Create a loss function used for supervised learning.

    Args:
        name: Name of the loss function
    Returns:
        Loss function
    """
    if name == "mse":
        return torch.nn.MSELoss()
    elif name == "cross_entropy":
        return torch.nn.CrossEntropyLoss()
    else:
        raise ValueError("Loss function \"{}\" not defined".format(name))

from lib.optimizer import MatrixAdam

def create_optimizer(model, optimizer_name, **optimizer_kwargs) -> torch.optim.Optimizer:
    """
    Creates and returns an optimizer for the given model.

    Args:
        model: The model for which the optimizer is created.
        optimizer_name (str): Name of the optimizer (e.g., 'adam', 'sgd').
        **optimizer_kwargs: Additional keyword arguments for the optimizer.

    Returns:
        torch.optim.Optimizer: The initialized optimizer.
    """

    if optimizer_name.lower() == "matrix_adam":
        assert "lr_list" in optimizer_kwargs
        assert hasattr(model, 'get_parameters_for_optimizer')

    # Check if the model has a get_parameters_for_optimizer method
    if hasattr(model, 'get_parameters_for_optimizer'):
        lr_list = None if "lr_list" not in optimizer_kwargs else optimizer_kwargs.pop("lr_list")
        lr = None if "lr" not in optimizer_kwargs else optimizer_kwargs.pop("lr")

        if lr_list is not None or lr is not None:
            parameters_to_optimize = model.get_parameters_for_optimizer(lr_list, lr)
        else:
            parameters_to_optimize = model.get_parameters_for_optimizer()
    elif hasattr(model, 'trainable_parameters'):
        # Default behavior: use all model parameters
        # model.clamp_parameters(False)
        parameters_to_optimize = model.trainable_parameters()
    else:
        parameters_to_optimize = model.parameters()


    # Initialize the optimizer based on the provided name
    if optimizer_name.lower() == 'adam':
        optimizer = torch.optim.Adam(parameters_to_optimize, **optimizer_kwargs)
    elif optimizer_name.lower() == 'sgd':
        optimizer = torch.optim.SGD(parameters_to_optimize, momentum=0.9, **optimizer_kwargs)
    elif optimizer_name.lower() == 'rmsprop':
        optimizer = torch.optim.RMSprop(parameters_to_optimize, **optimizer_kwargs)
    elif optimizer_name.lower() == 'matrix_adam':
        optimizer = MatrixAdam(parameters_to_optimize, **optimizer_kwargs)
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")

    if optimizer_name.lower() != 'matrix_adam':
        print(f"Created optimizer: {optimizer_name} with parameters: {optimizer_kwargs}.\n Resulting optimizer: {optimizer}")
    else:
        print(f"Created optimizer: {optimizer_name} with parameters: {lr_list}")

    return optimizer

def create_scheduler(optimizer, scheduler_name="cosine", **scheduler_kwargs):
    if scheduler_name == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100, eta_min=1e-5)
    elif scheduler_name == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.1)
    elif scheduler_name == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=10)
    elif scheduler_name == "exp":
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.95)
    elif (scheduler_name is None) or (scheduler_name.lower() == "none"):
        scheduler = None
    else:
        raise ValueError(f"Unsupported scheduler: {scheduler_name}")
    return scheduler

def conv_gaussian(x, sigma, window):
    gaussian = lambda x, mu, sigma: np.exp(-((x-mu)/sigma)**2/2)
    Mu = window
    y = np.array([np.sum(gaussian(x, Mu[i], sigma)) for i in range(len(Mu))])
    return y

def concat_arrays(array_list, axis=1):
    """
    Concatenates a list of arrays along dimension 1 and returns the concatenated array
    along with the original sizes for reconstructing the original arrays.

    Args:
        array_list (list of arrays): List of arrays of shape (B, M_i), where M_i varies.

    Returns:
        concatenated_array (array): The concatenated array of shape (B, sum(M_i))
        sizes (list): A list of original sizes for reconstruction.
    """

    sizes = [a.shape[axis] for a in array_list]
    return np.concatenate(array_list, axis=axis), sizes

def split_arrays(concatenated_array, sizes, axis):
    """
    Splits a concatenated array back into its original list of arrays.

    Args:
        concatenated_array (array): Array of shape (B, sum(M_i)).
        sizes (list): List of original sizes to split along dimension 1.

    Returns:
        array_list (list of arrays): List of arrays with original shapes.
    """
    # print("concatenated_array:", concatenated_array, "sizes:", sizes)
    split_arrays = np.split(concatenated_array, sizes, axis=axis)
    return list(split_arrays)

def split_tensors(concatenated_tensor, sizes):
    """
    Splits a concatenated tensor back into its original list of tensors.

    Args:
        concatenated_tensor (tensor): Tensor of shape (B, sum(M_i)).
        sizes (list): List of original sizes to split along dimension 1.

    Returns:
        tensor_list (list of tensors): List of tensors with original shapes.
    """
    dim = np.argmin([len(concatenated_tensor.shape),1.5])
    split_tensors = torch.split(concatenated_tensor, sizes, dim=dim)
    return list(split_tensors)

def concat_tensors(tensor_list):
    """
    Concatenates a list of tensors along dimension 1 and returns the concatenated tensor
    along with the original sizes for reconstructing the original tensors.

    Args:
        tensor_list (list of tensors): List of tensors of shape (B, M_i), where M_i varies.

    Returns:
        concatenated_tensor (tensor): The concatenated tensor of shape (B, sum(M_i))
        sizes (list): A list of original sizes for reconstruction.
    """
    sizes = [t.size(1) for t in tensor_list]
    return torch.cat(tensor_list, dim=1), sizes

def transpose_2D_list(list_2D):
    return [list(row) for row in zip(*list_2D)]

def mat_to_Linear(W, device=config.device):
    if type(W) is np.ndarray:
        W = torch.from_numpy(W)

    if type(W) is torch.Tensor:
        new_W = torch.nn.Linear(W.shape[0], W.shape[1], device=device)
        new_W.weight.data = W
        return new_W
    elif type(W) is torch.nn.Linear:
        return W
    else:
        raise ValueError("W must be a np.ndarray, a torch.Tensor or torch.nn.Linear. Here, W is {}".format(type(W)))




# Detecting MCMC stationarity using the Geweke diagnostic
def geweke_diagnostic(chain, first=0.1, last=0.5, intervals=20):
    """
    Perform the Geweke diagnostic to assess the stationarity of a Markov Chain.

    Args:
        chain (np.ndarray): The MCMC chain to be analyzed.
        first (float): Proportion of the chain to use from the beginning.
        last (float): Proportion of the chain to use from the end.
        intervals (int): Number of segments to divide the chain into for analysis.

    Returns:
        z_scores (list): List of z-scores for each segment.
    """
    n = len(chain)
    z_scores = []

    for i in range(intervals):
        start_first = int(i * (n * first) / intervals)
        end_first = int(start_first + n * first / intervals)
        start_last = int(n - (i + 1) * (n * last) / intervals)
        end_last = int(start_last + n * last / intervals)

        mean_first = np.mean(chain[start_first:end_first])
        mean_last = np.mean(chain[start_last:end_last])

        var_first = np.var(chain[start_first:end_first])
        var_last = np.var(chain[start_last:end_last])

        z = (mean_first - mean_last) / np.sqrt(var_first + var_last)
        z_scores.append(z)

    return z_scores


def resize_tensor(tensor, new_size, copy_scheme='repeat'):
    """
    Resize the first dimension of a tensor to a new size using a specified copy scheme.

    Parameters:
    - tensor: The input tensor.
    - new_size: The new size of the first dimension.
    - copy_scheme: The copy scheme to use. Options are 'repeat' and 'pad'.

    Returns:
    - The resized tensor.
    """
    original_size = tensor.size(0)

    if new_size == original_size:
        return tensor
    elif new_size < original_size:
        return tensor[:new_size]

    if copy_scheme == 'repeat':
        # Repeat the tensor to reach the new size
        repeats = new_size // original_size
        remainder = new_size % original_size
        repeated_tensor = tensor.repeat(repeats, 1)
        if remainder > 0:
            repeated_tensor = torch.cat([repeated_tensor, tensor[:remainder]], dim=0)
        return repeated_tensor
    elif copy_scheme == 'pad':
        # Pad the tensor with zeros to reach the new size
        padding = new_size - original_size
        padded_tensor = torch.cat([tensor, torch.zeros(padding, tensor.size(1))], dim=0)
        return padded_tensor
    else:
        raise ValueError("Invalid copy scheme. Options are 'repeat' and 'pad'.")


def input_damage_func(x_batch: torch.Tensor, nan_frac: float) -> torch.Tensor:
    x_mask = torch.rand_like(x_batch) < nan_frac
    # print("nan_frac:", nan_frac)
    damaged_x_batch = x_batch.clone()
    damaged_x_batch[x_mask] = float('nan')
    return damaged_x_batch.detach().clone()


def spectral_radius(A):
    return torch.linalg.eigvals(A).abs().max()

def sym_mat_spectral_radius(A):
    return torch.linalg.eigvalsh(A).abs().max()

def _pair(value, name: str) -> tuple[int, int]:
    pair = (value, value) if isinstance(value, int) else value
    if (
        not isinstance(pair, tuple)
        or len(pair) != 2
        or any(isinstance(n, bool) or not isinstance(n, int) or n <= 0 for n in pair)
    ):
        raise ValueError(f"{name} must be a positive integer or a pair of positive integers")
    return pair


from itertools import groupby

def all_equal(iterable):
    g = groupby(iterable)
    return next(g, True) and not next(g, False)
