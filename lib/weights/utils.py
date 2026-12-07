import torch
from typing import Tuple
import numpy as np

def compare_model_weights(model1: torch.nn.Module, model2: torch.nn.Module, verbose: bool = False) -> dict:
    """
    Compare weights between two PyTorch models with the same architecture.

    Args:
        model1: First PyTorch model
        model2: Second PyTorch model
        verbose: Whether to print detailed differences

    Returns:
        dict containing:
            - 'total_diff': Mean absolute difference across all parameters
            - 'layer_diffs': Dict of differences per layer
            - 'max_diff': Maximum absolute difference
            - 'min_diff': Minimum absolute difference
    """

    if len(list(model1.parameters())) != len(list(model2.parameters())):
        raise ValueError("Models have different number of parameter tensors")

    diffs = {}
    all_diffs = []

    for (name1, p1), (name2, p2) in zip(model1.named_parameters(), model2.named_parameters()):
        if p1.shape != p2.shape:
            raise ValueError(f"Parameter shapes don't match for {name1}: {p1.shape} vs {p2.shape}")

        # Compute absolute differences
        diff = torch.abs(p1 - p2)
        mean_diff = diff.mean().item()
        max_diff = diff.max().item()

        diffs[name1] = {
            'mean_diff': mean_diff,
            'max_diff': max_diff,
            'shape': p1.shape
        }

        all_diffs.append(diff.flatten())

        if verbose:
            print(f"{name1}:")
            print(f"  Mean diff: {mean_diff:.6f}")
            print(f"  Max diff: {max_diff:.6f}")

    # Combine all differences
    all_diffs = torch.cat(all_diffs)

    return {
        'total_diff': all_diffs.mean().item(),
        'layer_diffs': diffs,
        'max_diff': all_diffs.max().item(),
        'min_diff': all_diffs.min().item()
    }

def w_mat_symmetric_nodiag(weights):
    device = weights.device
    W_tril = torch.tril(weights.detach().cpu(), diagonal=-1)
    W_sym_nodiag = torch.nn.Parameter((W_tril + W_tril.T))
    return W_sym_nodiag.to(device)

def w_mat_apply_mask(weights, mask):
    device = weights.device
    weights.data =  weights.detach().data * mask
    return weights.to(device)




def mirror_weights(weight:torch.Tensor, diag:bool|int=False, side="lower"):
    if isinstance(diag, bool):
        diag = not diag
    if side=="lower":
        return weight.tril(-int(diag))+weight.tril(-int(diag)).T
    elif side=="upper":
        return weight.triu(int(diag))+weight.triu(int(diag)).T
    else:
        raise ValueError("side must be 'lower' or 'upper'")



# Make weight matrix with a fraction of non-null connections

def randomly_project_tensor(a:torch.Tensor, A_shape:Tuple[int], device="cpu", seed=None)->torch.Tensor:
    n,m = a.shape
    N,M = A_shape

    # Initialize the large (N, M) tensor with zeros
    A = torch.zeros((N,M), device=device)

    # Flatten both tensors
    a_flat = a.flatten()
    num_vals = a_flat.numel()

    # Generate all possible indices in the big tensor
    total_positions = N*M
    assert num_vals <= total_positions, "Not enough space in the large tensor to place all values."
    if seed is not None:
        torch.manual_seed(seed)
    # Randomly choose unique indices to place the values
    indices = torch.randperm(total_positions)[:num_vals]

    # Convert flat indices to 2D indices
    rows = indices // M
    cols = indices % M

    # Place values from A into B at the random positions
    for val, r, c in zip(a_flat, rows, cols):
        A[r, c] = val

    return A

from scipy.optimize import minimize_scalar

def get_fractional_mat_size(L,l,frac):
    swap=False
    if L<l:
        L,l=l,L
        swap=True
    # superior bound: the largest connection matrix dimension cannot be superior to the absolute largest dimension
    x_sup = L
    y_sup = l
    # Inferior bound: born from x*y>=x**2*(l/L)>=L*l*frac
    x_inf = L*np.sqrt(frac)
    mat_prop = l/L

    def constrained_connection_size_fn(length):
        _size = length**2/mat_prop
        return _size

    res = minimize_scalar(constrained_connection_size_fn, bounds=(x_inf, x_sup), method='bounded')

    x, y = res.x, res.x*(l/L)
    while round(x)*round(y) < round(L*l*frac):
        if x<y:
            if x < x_sup:
                x += 1
            elif y < y_sup:
                y += 1
            else:
                break
        else:
            if y < y_sup:
                y += 1
            elif x < x_sup:
                x += 1
            else:
                break
    x=max(1,x)
    y=max(1,y)
    if swap: # y and x are swap so the dimensions correspond to the original ones (L,l)
        return round(y), round(x)
    return round(x), round(y)


def build_fractional_mat(L,l,frac):
    N, n = L*l, max(round(L*l*frac), 1)
    x, y = get_fractional_mat_size(L,l,frac)

    while (x*y)-n > x or (x*y)-n > y:
        if x<y:
            if (x*y)-n > y:
                x-=1
            elif (x*y)-n > x:
                y-=1
        else:
            if (x*y)-n > x:
                y-=1
            elif (x*y)-n > y:
                x-=1

    mat = randomly_project_tensor(torch.ones((n,1)), A_shape=(x,y))
    return mat

def center_small_tensor(a:torch.Tensor, A_shape:Tuple[int], device="cpu")->torch.Tensor:
    n,m = a.shape
    N,M = A_shape
    A = torch.zeros((N,M), device=device)

    A[(N-n)//2:(N+n)//2,(M-m)//2:(M+m)//2] = a
    return A

def _pair(v):
    return (int(v[0]), int(v[1])) if isinstance(v, (tuple, list)) else (int(v), int(v))
