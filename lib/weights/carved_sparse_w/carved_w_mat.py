
import torch
import time
from typing import Tuple
from lib.flags_dataclass import InterLinkCfg, InterLink, InterSparse, InterNone,\
                               SelfLinkCfg, SelfLink, SelfDense, \
                               get_inter_link, get_self_link

from .self_inter_connection_blocks import add_self_connections, add_inter_connections

from ..utils import mirror_weights

# creates a carved weight matrice from provided lists of lists of connection types.
def carve_sparse_weight_mat(groups:list[int], self_connections:list[SelfLinkCfg], inter_connections:list[list[InterLinkCfg]],
                            w_init_type="uniform", w_init_var="kaiming", w_init_gain=1.0, seed=None)->Tuple[torch.Tensor, torch.Tensor]:
    full_dim = sum(groups)

    w_mat = torch.zeros((full_dim, full_dim))
    w_mask = torch.zeros((full_dim, full_dim))
    pos_i = 0
    if seed is None: seed = int(time.time())

    for i, size_i in enumerate(groups):
        seed += 1
        add_self_connections(w_mat, w_mask, start_pos=pos_i, _size=size_i, link_cfg=self_connections[i],
                             seed=seed, w_init_type=w_init_type, w_init_var=w_init_var, w_init_gain=w_init_gain)
        pos_j = pos_i + size_i
        if i == len(groups)-1: break
        for j, connect in zip(range(i+1, len(groups)), inter_connections[i]):
            seed += 1
            size_j = groups[j]
            add_inter_connections(w_mat, w_mask, (pos_i, pos_j), _size=(size_i, size_j), link_cfg=connect,
                                  seed=seed, w_init_type=w_init_type, w_init_var=w_init_var, w_init_gain=w_init_gain)
            pos_j += size_j
        pos_i += size_i

    w_mat = mirror_weights(w_mat, side="upper", diag=False)
    w_mask = mirror_weights(w_mask, side="upper", diag=False)
    return w_mat, w_mask

# creates a carved weight matrice from provided lists of lists of connection types following a layered or clustered structure
# decorators for carve_sparse_weight_mat
def create_clustered_weights(group_sizes:list[int], self_connections:list[str]|list[SelfLinkCfg]=None, inter_connections:list[str]|list[InterLinkCfg]=None,
                             frac=0.05, w_init_type="uniform", w_init_var="kaiming", w_init_gain=1.0, seed=None)->Tuple[torch.Tensor, torch.Tensor]:

    if self_connections is None: self_connections = [SelfDense() for _ in list(range(len(group_sizes)))]
    if inter_connections is None: inter_connections = [[InterSparse(frac = frac)
                                                       for _ in list(range(len(group_sizes)))[i+1:]]
                                                       for i in list(range(len(group_sizes)))]

    # there should be as many self connections as groups
    assert len(self_connections)==len(group_sizes), "there should be {} self connections, got {}".format(len(group_sizes), len(self_connections))
    # there should be as many self connections as groups - 1
    assert len(inter_connections)<=len(group_sizes), "there should be at most {} inter connections, got {}".format(len(group_sizes), len(inter_connections))

    return carve_sparse_weight_mat(groups=group_sizes, self_connections=self_connections, inter_connections=inter_connections,
                                   w_init_type=w_init_type, w_init_var=w_init_var, w_init_gain=w_init_gain, seed=seed)


def create_layered_weights(group_sizes:list[int], self_connections:list[str]|list[SelfLinkCfg], inter_connections:list[str]|list[InterLinkCfg],
                           w_init_type="uniform", w_init_var="kaiming", w_init_gain=1.0, seed=None)->Tuple[torch.Tensor, torch.Tensor]:

    # there should be as many self connections as groups
    assert len(self_connections)==len(group_sizes), "there should be {} self connections, got {}".format(len(group_sizes), len(self_connections))
    # there should be as many inter connections as groups - 1
    assert len(inter_connections)==len(group_sizes[:-1]), "there should be {} inter connections, got {}".format(len(group_sizes[:-1]), len(inter_connections))


    for i in range(len(group_sizes[:-1])):
        inter_connections[i]=[inter_connections[i]]+[InterNone()]*(len(group_sizes[:-1])-1-i)
    inter_connections.append([])

    return carve_sparse_weight_mat(groups=group_sizes, self_connections=self_connections, inter_connections=inter_connections,
                                   w_init_type=w_init_type, w_init_var=w_init_var, w_init_gain=w_init_gain, seed=seed)


# Create carved hidden weight matrix from single self-connection type and inter-connection type
def create_clustered_weights_wrapper(group_sizes:list[int], self_type:SelfLink=SelfLink.DENSE, self_args={}, inter_type:InterLink=InterLink.SPARSE, inter_args={},
                                   w_init_type="uniform", w_init_var="kaiming", w_init_gain=1.0, seed=None)->Tuple[torch.Tensor, torch.Tensor]:
    inter_connections = []
    self_connections = []
    for i in list(range(len(group_sizes))):
        self_connections.append(get_self_link(self_type)(**self_args))
        if i < len(group_sizes)-1:
            inter_connections.append([get_inter_link(inter_type)(**inter_args) for _ in list(range(len(group_sizes)))[i+1:]])
    return create_clustered_weights(group_sizes=group_sizes, self_connections=self_connections, inter_connections=inter_connections,
                                   w_init_type=w_init_type, w_init_var=w_init_var, w_init_gain=w_init_gain, seed=seed)

def create_layered_weights_wrapper(group_sizes:list[int], self_type:SelfLink=SelfLink.DENSE, self_args={},
                                   inter_type:InterLink=InterLink.SPARSE, inter_args={}, w_init_type="uniform", w_init_var="xavier", w_init_gain=1.0,
                                   seed=None, empty_first_block=False)->Tuple[torch.Tensor, torch.Tensor]:
    inter_connections = []
    self_connections = []
    for i in list(range(len(group_sizes))):
        if i == 0 and empty_first_block:
            self_connections.append(get_self_link("none")())
        else:
            self_connections.append(get_self_link(self_type)(**self_args))
        if i < len(group_sizes)-1:
            inter_connections.append(get_inter_link(inter_type)(**inter_args))

    return create_layered_weights(group_sizes=group_sizes, self_connections=self_connections, inter_connections=inter_connections,
                                  w_init_type=w_init_type, w_init_var=w_init_var, w_init_gain=w_init_gain, seed=seed)


#%% Add input and/or output of a given type
def add_input_output_weights(weight:torch.Tensor, mask:torch.Tensor=None,
                       output_out_dim:int=0, output_in_start:int=0, output_in_dim:int=None, output_type: InterLinkCfg=None,
                       input_in_dim:int=0, input_out_start:int=0, input_out_dim:int=None, input_type: InterLinkCfg=None,
                       w_init_type:str="normal", w_init_var:str="kaiming", w_init_gain:float=1.0, device:str="cpu", seed=None):

    has_input = (input_in_dim != 0)
    has_output = (output_out_dim != 0)

    if input_out_dim is None:
        input_out_dim = weight.shape[0]-input_out_start
    if output_in_dim is None:
        output_in_dim = weight.shape[1]-output_in_start

    dim = weight.shape[0] + input_in_dim + output_out_dim
    new_weight = torch.zeros((dim, dim), device=device)
    new_mask = torch.zeros((dim, dim), device=device)

    if output_in_dim is None:
        output_in_dim = weight.shape[1]

    if has_input:
        add_inter_connections(new_weight, new_mask, (0, input_in_dim), _size=(input_in_dim, input_out_dim),
                              link_cfg=input_type, w_init_type=w_init_type, w_init_var=w_init_var, w_init_gain=w_init_gain, seed=seed)
    if has_output:
        # print("new_weight.shape: {}, weight.shape: {}, input_in_dim: {}, output_in_start: {};")
        add_inter_connections(new_weight, new_mask, (input_in_dim+output_in_start, weight.shape[0]+input_in_dim),
                              _size=(output_in_dim, output_out_dim),
                              link_cfg=output_type, w_init_type=w_init_type, w_init_var=w_init_var, w_init_gain=w_init_gain, seed=seed)

    new_weight, new_mask = mirror_weights(new_weight, side="upper"), mirror_weights(new_mask, side="upper")

    # print("new_weight.shape: {}".format(new_weight.shape))
    # print("new_weight[input_in_dim ({}):-output_out_dim ({}), input_in_dim:-output_out_dim].shape: {}, weight.shape: {}"
    #       .format(input_in_dim, output_out_dim, new_weight[input_in_dim:-output_out_dim, input_in_dim:-output_out_dim].shape, weight.shape))

    if output_out_dim == 0:
        max_hidden = new_weight.shape[0]
    else:
        max_hidden = -output_out_dim
    new_weight[input_in_dim:max_hidden, input_in_dim:max_hidden] = weight
    if mask is not None:
        new_mask[input_in_dim:max_hidden, input_in_dim:max_hidden] = mask

    return new_weight, new_mask


__all__ = ["carve_sparse_weight_mat", "create_clustered_weights", "create_layered_weights",
           "create_clustered_weights_wrapper", "create_layered_weights_wrapper", "add_input_output_weights"]
