import torch
import numpy as np

# from .utils import
from .base_blocks import gen_dense_weights, gen_sparse_weights, gen_local_weights
from lib.flags_dataclass import SelfLink, SelfLinkCfg, SelfNone, InterLink, InterLinkCfg, InterNone

from typing import Tuple

def make_self_connections(_size:int=None, link_cfg:SelfLinkCfg=SelfNone(), w_init_type="uniform", w_init_var="kaiming", w_init_gain=1.0, seed=None
                          )->Tuple[torch.Tensor, torch.Tensor]:
    mat, mask = torch.zeros((_size, _size)), torch.zeros((_size, _size))
    if link_cfg.type==SelfLink.DENSE:
        mat, mask = gen_dense_weights(_size=(_size,_size), w_init_type=w_init_type, w_init_var=w_init_var, w_init_gain=w_init_gain, seed=seed)
    elif link_cfg.type==SelfLink.SPARSE:
        mat, mask = gen_sparse_weights(_size=(_size,_size),
            frac=link_cfg.frac, w_init_type=w_init_type,
            w_init_var=w_init_var, w_init_gain=w_init_gain, seed=seed)
    elif link_cfg.type==SelfLink.LOCAL:
        mat, mask = gen_local_weights(image_size=(int(np.sqrt(_size)), int(np.sqrt(_size))),
            kernel_size=link_cfg.kernel_size, w_init_type=w_init_type,
            w_init_var=w_init_var, w_init_gain=w_init_gain, seed=seed)

    elif link_cfg.type==SelfLink.NONE:
        pass
    else:
        raise ValueError(f"Unknown connection type: {link_cfg.type}")

    return mat, mask

def add_self_connections(mat:torch.Tensor, mask:torch.Tensor, start_pos:int, end_pos:int=None, _size:int=None,
                         link_cfg:SelfLinkCfg=SelfNone(), w_init_type="uniform", w_init_var="kaiming", w_init_gain=1.0, device="cpu",
                         seed=None)->Tuple[torch.Tensor, torch.Tensor]:

    assert end_pos is not None or _size is not None, "Either end_pos or _size must be provided."
    if end_pos is None: end_pos = start_pos+_size
    if _size is None: _size = end_pos-start_pos

    mat[start_pos:end_pos, start_pos:end_pos], mask[start_pos:end_pos, start_pos:end_pos] =\
            make_self_connections(_size=_size, link_cfg=link_cfg
                        , w_init_type=w_init_type, w_init_var=w_init_var, w_init_gain=w_init_gain, seed=seed)

    return mat, mask


def make_inter_connections(
    _size:Tuple[int]=None, link_cfg:InterLinkCfg=InterNone(),
    w_init_type="uniform", w_init_var="kaiming",
    w_init_gain=1.0, seed=None
)->Tuple[torch.Tensor, torch.Tensor]:

    mat, mask = torch.zeros(_size), torch.zeros(_size)
    if link_cfg.type==InterLink.DENSE:
        mat, mask = gen_dense_weights(_size=_size, w_init_type=w_init_type, w_init_var=w_init_var, w_init_gain=w_init_gain, seed=seed)
    elif link_cfg.type==InterLink.SPARSE:
        mat, mask = gen_sparse_weights(_size=_size, frac=link_cfg.frac, w_init_type=w_init_type, w_init_var=w_init_var, w_init_gain=w_init_gain, type_="random", seed=seed)
    elif link_cfg.type==InterLink.SMALL:
        mat, mask = gen_sparse_weights(_size=_size, frac=link_cfg.frac, w_init_type=w_init_type, w_init_var=w_init_var, w_init_gain=w_init_gain, type_="dense", seed=seed)
    elif link_cfg.type==InterLink.NONE:
        pass
    mat = mat*mask
    return mat, mask

def add_inter_connections(mat:torch.Tensor, mask:torch.Tensor, start_pos:Tuple[int], end_pos:Tuple[int]=None, _size:Tuple[int]=None,
                         link_cfg:InterLinkCfg=InterNone(), w_init_type="uniform", w_init_var="kaiming", w_init_gain=1.0, device="cpu",
                         seed=None)->Tuple[torch.Tensor, torch.Tensor]:

    # print("in 'add_inter_connections', _size:{}, start_pos:{}, end_pos:{}".format(_size, start_pos, end_pos))

    assert end_pos is not None or _size is not None, "Either end_pos or _size must be provided."
    if end_pos is None: end_pos = (start_pos[0]+_size[0], start_pos[1]+_size[1])
    if _size is None: _size = (end_pos[0]-start_pos[0], end_pos[1]-start_pos[1])


    # print("start pos: {} and end pos: {}".format(start_pos, end_pos))
    new_mat, new_mask = make_inter_connections(_size=(_size[0], _size[1]), link_cfg=link_cfg,
                                            w_init_type=w_init_type, w_init_var=w_init_var, w_init_gain=w_init_gain, seed=seed)

    mat[start_pos[0]:end_pos[0], start_pos[1]:end_pos[1]] = new_mat
    mask[start_pos[0]:end_pos[0], start_pos[1]:end_pos[1]] = new_mask

    return mat, mask
