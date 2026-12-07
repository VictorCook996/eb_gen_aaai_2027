import torch
import numpy as np
import math
from ..utils import _pair
from typing import Tuple

def out_size(n, k, s, p, d):
    o = (n + 2 * p - d * (k - 1) - 1) // s + 1
    if o < 1:
        raise ValueError(f"bad geometry: n={n}, k={k}, s={s}, p={p}, d={d}")
    return o

def mask_1d(n_in, k, stride=1, pad=0, dil=1, n_out=None):
    """(n_out x n_in) 0/1 mask of a 1D convolution."""
    if n_out is None:
        n_out = out_size(n_in, k, stride, pad, dil)
    delta = np.arange(n_in)[None, :] - (np.arange(n_out)[:, None] * stride - pad)
    return ((delta >= 0) & (delta < dil * k) & (delta % dil == 0)).astype(np.uint8)

def group_mask(c_in, c_out, groups=1):
    """(c_out x c_in) block-diagonal channel connectivity."""
    if c_in % groups or c_out % groups:
        raise ValueError("channels must be divisible by groups")
    return np.kron(np.eye(groups, dtype=np.uint8),
                   np.ones((c_out // groups, c_in // groups), dtype=np.uint8))

def conv2d_mask(
    input_shape: Tuple[int, int, int],
    kernel_size: Tuple[int, int]|int,
    stride: Tuple[int, int]|int=1,
    padding: Tuple[int, int]|int=0,
    dilation: Tuple[int, int]|int=1,
    groups: int=1,
    out_channels: int|None=None):
    """Dense (m x n) uint8 mask, m = C_out*H_out*W_out, n = C_in*H*W."""
    C_in, H, W = input_shape
    kH, kW = _pair(kernel_size)
    sH, sW = _pair(stride); pH, pW = _pair(padding); dH, dW = _pair(dilation)
    Ho = out_size(H, kH, sH, pH, dH); Wo = out_size(W, kW, sW, pW, dW)
    C_out = C_in if out_channels is None else out_channels
    return np.kron(np.kron(group_mask(C_in, C_out, groups),
                           mask_1d(H, kH, sH, pH, dH, Ho)),
                   mask_1d(W, kW, sW, pW, dW, Wo)).astype(np.uint8)


def make_conv2d_weights(input_shape, kernel_size, stride=1, padding=0, dilation=1,
                        groups=1, out_channels=None, distrib="uniform"):
    # Create an unfolded convolutional mask
    weight_mask = torch.tensor(
        conv2d_mask(
            input_shape, kernel_size,
            stride=1, padding=0, dilation=1,
            groups=1, out_channels=None
        )
    )

    distrib = "uniform"

    new_weight = torch.zeros_like(weight_mask).to(torch.float32)

    with torch.no_grad():
        for i in range(len(weight_mask)):
            fan_in = torch.sum(weight_mask[i])
            # apply kaiming initialisation for weights comming in (or out, indifferent in our case)
            std = math.sqrt(1/fan_in)
            if distrib == "uniform":
                bound = math.sqrt(3.0)*std
                new_weight[i].uniform_(-bound, bound)
            elif distrib == "normal":
                new_weight[i].normal_(mean=0.0, std=float(std))
        new_weight = new_weight * weight_mask

    return new_weight, weight_mask
