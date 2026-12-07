import torch
from typing import Tuple
from ..utils import build_fractional_mat, randomly_project_tensor, center_small_tensor, _pair
import time

from ..init_w_distrib import init_weights

def gen_sparse_weights(
    _size:Tuple[int]=(10,10), frac:float=0.2,
    w_init_type="uniform", w_init_var="kaiming",
    w_init_gain:float=1.0, type_ = "random", seed=None
)->Tuple[torch.Tensor, torch.Tensor]:

    # if isinstance(frac, float): # if frac gives the proportion of non-zero terms of the final matrix
    #     frac = (np.sqrt(frac), np.sqrt(frac))
    if seed is None:
        seed = int(time.time())
    # print("_size: ", _size)
    small_weight_mask = build_fractional_mat(L=_size[0], l=_size[1], frac=frac)

    # small_weight_mat__size = tuple([math.ceil(s*frac) for s in _size])
    small_weight_mat = init_weights(shape=small_weight_mask.shape, distrib_type=w_init_type, var=w_init_var, gain=w_init_gain, seed=seed)

    small_weight_mat = small_weight_mat*small_weight_mask

    if type_ == "random":
        big_weight_mat = randomly_project_tensor(small_weight_mat, _size, seed=seed)
        big_weight_mask = randomly_project_tensor(small_weight_mask, _size, seed=seed)

    elif type_ == "dense":
        big_weight_mat = center_small_tensor(small_weight_mat, _size)
        big_weight_mask = center_small_tensor(small_weight_mask, _size)
    else:
        raise ValueError("Unknown type of projection")

    return big_weight_mat, big_weight_mask

from .unfolded_conv import make_conv2d_weights, conv2d_mask

def gen_local_weights(
    image_size:Tuple[int,int]|int=10,
    kernel_size:Tuple[int,int]|int=10,
    w_init_type="uniform",
    w_init_var="kaiming",
    w_init_gain:float=1.0,
    seed=None,
) -> Tuple[torch.Tensor, torch.Tensor]:

    if seed is None:
        seed = int(time.time())

    image_size = _pair(image_size)
    kernel_size = _pair(kernel_size)

    input_size = image_size[0]*image_size[1]

    # get weight values in temporary compact matrix
    compact_weight_mat = init_weights(
        shape=(kernel_size[0]*kernel_size[1],input_size), distrib_type=w_init_type,
        var=w_init_var, gain=w_init_gain, seed=seed
    )

    # Create an unfolded convolutional mask
    weight_mask = torch.tensor(
        conv2d_mask(
            (1,)+image_size, kernel_size, stride=1,
            padding=(kernel_size[0] // 2, kernel_size[1] // 2),
            dilation=1, groups=1, out_channels=None
        )
    )

    assert weight_mask.sum() <= compact_weight_mat.numel()

    weight_mat = torch.zeros((input_size,input_size))
    print(weight_mat.shape, weight_mask.shape, compact_weight_mat.shape)
    weight_mat.masked_scatter_(weight_mask==1, compact_weight_mat)

    return weight_mat, weight_mask


def gen_dense_weights( _size:Tuple[int]=(10,10), w_init_type="uniform", w_init_var="kaiming", w_init_gain:float=1.0, seed=None)->Tuple[torch.Tensor, torch.Tensor]:
    weight_mat = init_weights(shape=_size, distrib_type=w_init_type, var=w_init_var, gain=w_init_gain, seed=seed)
    mask = torch.ones(_size)
    return weight_mat, mask

__all__ = ["gen_sparse_weights", "gen_dense_weights"]
