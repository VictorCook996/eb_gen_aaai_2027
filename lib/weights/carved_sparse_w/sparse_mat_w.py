import copy

import numpy as np
import torch

import lib.config as config
from lib.flags_dataclass import InterDense, InterLink, InType, OutType, SelfLink

from ..base_hopfield_w import HopfieldWeights
from ..init_w_distrib import init_linear_layer
from .carved_w_mat import add_input_output_weights, create_clustered_weights_wrapper, create_layered_weights_wrapper


# helper for making carved learning rate matrices
def make_hidden_lr_matrices(hidden_dimensions: list[int], hidden_lrs: list[float], first_bias_layer_lr: float):
    """Creates a learning rate matrix for the hiddeàn layer weights and biases.

    The weight learning rate matrix is a sparse matrix where the non-zero elements are the learning rates for the weights.
    This matrix is used to update each weight with its own (initial) learning rate during training.
    Can only be used with the custom MatrixAdam optimizer.

    Args:
        hidden_dimensions (list[int]): list of the dimensions of the hidden layers
        hidden_lrs (list[float]): list of the learning rates for the hidden layers
        first_bias_layer_lr (float): learning rate for the first bias layer (corresponds to the input layer)

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: learning rate matrices for the hidden layer weights and biases (matrice is sparse for the weights)
    """
    assert len(hidden_dimensions) - 1 == len(hidden_lrs), "should have one less learning rates ({}) than dimensions ({})".format(
        len(hidden_lrs), len(hidden_dimensions)
    )
    full_dim = sum(hidden_dimensions)
    hidden_w_lr_matrix = torch.zeros((full_dim, full_dim))
    hidden_b_lr_vec = torch.zeros((full_dim))

    x_offset, y_offset = hidden_dimensions[0], 0

    bias_lr_list = [first_bias_layer_lr] + hidden_lrs

    for i in range(len(hidden_dimensions) - 1):
        start_x_index, end_x_index = x_offset, x_offset + hidden_dimensions[i + 1]
        start_y_index, end_y_index = y_offset, y_offset + hidden_dimensions[i]
        hidden_w_lr_matrix[start_x_index:end_x_index, start_y_index:end_y_index] = hidden_lrs[i] * torch.ones(
            (hidden_dimensions[i + 1], hidden_dimensions[i])
        )
        hidden_b_lr_vec[start_y_index:end_y_index] = bias_lr_list[i] * torch.ones((hidden_dimensions[i]))
        x_offset += hidden_dimensions[i + 1]
        y_offset += hidden_dimensions[i]

    hidden_b_lr_vec[y_offset:] = hidden_lrs[-1] * torch.ones((hidden_dimensions[-1]))

    hidden_w_lr_matrix += hidden_w_lr_matrix.clone().T
    return hidden_w_lr_matrix, hidden_b_lr_vec


class CarvedSparseMatWeights(HopfieldWeights):
    def __init__(
        self,
        group_sizes: list[int],
        archi_type: str,
        input_dim: int,
        output_dim: int,
        input_type: str | list[str] | InType = InType.EXT | InType.FULL,
        output_type: str | list[str] | OutType = OutType.INT | OutType.FULL,
        self_type: str | list[str] | SelfLink = SelfLink.DENSE,
        inter_type: str | list[str] | InterLink = InterLink.SMALL,
        inter_args: dict = {},
        self_args: dict = {},
        in_bias: bool = False,
        hidden_bias: bool = True,
        out_bias: bool = True,
        w_init_type: str = "uniform",
        w_init_var: float|str|None = "kaiming",
        w_init_gain: float = 1.0,
        device=config.device,
        *args,
        **kwargs,
    ):

        super(CarvedSparseMatWeights, self).__init__(
            input_dim=input_dim,
            output_dim=output_dim,
            input_type=input_type,
            output_type=output_type,
            w_init_type=w_init_type,
            w_init_var=w_init_var,
            w_init_gain=w_init_gain,
            device=device,
            *args,
            **kwargs,
        )

        self.archi_type = archi_type
        self.self_type = SelfLink.from_names(self_type) if not isinstance(self_type, SelfLink) else self_type
        self.self_args = self_args
        self.inter_type = InterLink.from_names(inter_type) if not isinstance(inter_type, InterLink) else inter_type
        self.inter_args = inter_args

        self.group_sizes = group_sizes

        self.in_bias = in_bias
        self.hidden_bias = hidden_bias
        self.out_bias = out_bias

        self.reset_weights()

    def __str__(self):
        return "Carved Sparse Weight Matrix Object:\n\tWeight init: type - {}, variance type - {}, gain - {}\
            \n\tgroup sizes: {}, input size: {}, output size: {}\
            \n\tself weights: type - {}, args - {}; inter weights: type - {}, args - {}\
                \n\tinput weight type: {}, output weight type :{}".format(
            self.w_init_type,
            self.w_init_var,
            self.w_init_gain,
            self.group_sizes,
            self.input_dim,
            self.output_dim,
            self.self_type,
            self.self_args,
            self.inter_type,
            self.inter_args,
            self.input_type,
            self.output_type,
        )

    def to_dict(self):
        data = super(CarvedSparseMatWeights, self).to_dict()
        data["group_sizes"] = self.group_sizes
        data["archi_type"] = self.archi_type
        data["self_type"] = self.self_type.to_names()
        data["self_args"] = self.self_args
        data["inter_type"] = self.inter_type.to_names()
        data["inter_args"] = self.inter_args
        data["in_bias"] = self.in_bias
        data["hidden_bias"] = self.hidden_bias
        data["out_bias"] = self.out_bias
        return data

    @classmethod
    def from_dict(cls, data, check=False):
        if check:
            assert all(k in data for k in ["group_sizes", "archi_type", "self_type", "self_args", "inter_type", "inter_args", "in_bias", "hidden_bias", "out_bias"])
        data["self_type"] = SelfLink.from_names(data["self_type"])
        data["inter_type"] = InterLink.from_names(data["inter_type"])
        return super().from_dict(data, check)

    def get_dimensions(self, with_io=False):
        group_sizes = self.group_sizes
        # if InType.NONE in self.input_type:
        #     group_sizes[0] += self.input_dim
        # elif InType.INT in self.input_type:
        #     group_sizes = [self.input_dim] + group_sizes

        # if OutType.NONE in self.output_type:
        #     group_sizes[-1] += self.output_dim
        # elif OutType.INT in self.output_type:
        #     group_sizes = group_sizes + [self.output_dim]
        if with_io:
            if InType.NONE in self.input_type:
                pass
            elif InType.INT in self.input_type or InType.EXT in self.input_type:
                group_sizes = [self.input_dim] + group_sizes
            # elif InType.EXT in self.input_type:
            #     raise NotImplementedError("Input type EXT is not fully supported yet")

            if OutType.NONE in self.output_type:
                pass
            elif OutType.INT in self.output_type or OutType.EXT in self.output_type:
                group_sizes = group_sizes + [self.output_dim]

            return group_sizes
        else:
            return group_sizes

    def get_hidden_indice_dict(self):
        group_sizes = copy.deepcopy(self.group_sizes)

        index_dict = {
            "input": {"in": None, "out": None, "bias": None},
            "hidden": {"in": None, "out": None, "bias": None},
            "output": {"in": None, "out": None, "bias": None},
        }

        input_in_dim = 0
        output_offset = 0

        if InType.NONE in self.input_type or InType.EXT in self.input_type:
            pass

        elif InType.INT in self.input_type:
            if (InType.FULL in self.input_type) or (InType.FIRST in self.input_type):
                # raise NotImplementedError("Input type '{}' not implemented yet".format(self.input_type))

                input_in_dim = self.input_dim
                if InType.FULL in self.input_type:
                    input_out_dim = sum(group_sizes)
                elif InType.FIRST in self.input_type:
                    input_out_dim = group_sizes[0]

                output_offset = input_in_dim

                index_dict["input"]["in"] = {"start": 0, "dim": input_in_dim}
                index_dict["input"]["out"] = {"start": input_in_dim, "dim": input_out_dim}
                index_dict["input"]["bias"] = {"start": 0, "dim": input_in_dim}
            else:  # e.g., InType.NONE
                output_offset = 0
        elif InType.EXT in self.input_type:
            pass

        else:
            raise NotImplementedError("Input type '{}' is not supported yet".format(self.input_type))

        if OutType.NONE in self.output_type:
            pass

        if OutType.INT in self.output_type:
            # if InType.INT not in self.input_type: # else, output weights were already added
            # by default dense, by default full output
            output_out_start, output_outdim = output_offset + sum(group_sizes), self.output_dim
            if OutType.FULL in self.output_type:
                output_in_start, output_in_dim = output_offset, sum(group_sizes)
            elif OutType.LAST in self.output_type:
                output_in_start, output_in_dim = output_offset + sum(group_sizes[:-1]), group_sizes[-1]
            else:
                raise NotImplementedError("Output type '{}' should include either FULL or LAST".format(self.output_type))
            index_dict["output"]["in"] = {"start": output_in_start, "dim": output_in_dim}
            index_dict["output"]["out"] = {"start": output_out_start, "dim": self.output_dim}
            index_dict["output"]["bias"] = {"start": output_out_start, "dim": output_outdim}

        else:
            raise NotImplementedError("Output type '{}' is not supported yet".format(self.output_type))

        index_dict["hidden"]["in"] = {"start": input_in_dim, "dim": sum(group_sizes)}
        index_dict["hidden"]["out"] = {"start": input_in_dim, "dim": sum(group_sizes)}
        index_dict["hidden"]["bias"] = {"start": input_in_dim, "dim": sum(group_sizes)}

        return index_dict

    def reset_weights(self, *args, **kwargs) -> tuple[torch.nn.ModuleDict, torch.Tensor]:
        """plan
        group_sizes: juste the size of hidden weight groups
        if out int or in int:
            linear layers are added for output or input
        if out none or int none:
            dimension added to first or last group
        """

        # print("group_sizes: ",self.group_sizes)
        seed = kwargs.get("seed", None)
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
            print("reset with seed:", seed)

        group_sizes = copy.deepcopy(self.group_sizes)

        # Create the sparse weight matrix and the corresponding weight mask
        if self.archi_type == "clustered":
            mat, sparse_mask = create_clustered_weights_wrapper(
                group_sizes=group_sizes,
                self_type=self.self_type,
                self_args=self.self_args,
                inter_type=self.inter_type,
                inter_args=self.inter_args,
                w_init_type=self.w_init_type,
                w_init_var=self.w_init_var,
                w_init_gain=self.w_init_gain,
                seed=seed,
            )

            # print("hidden weight shape: ", sparse_mask.shape)

        elif self.archi_type in ["layered", "recurrent", "layered_recurrent"]:
            if (self.archi_type == "layered_recurrent") and ((InType.NONE in self.input_type) or (InType.INT in self.input_type)):
                empty_first_block = True
            else:
                empty_first_block = False
            mat, sparse_mask = create_layered_weights_wrapper(
                group_sizes=group_sizes,
                self_type=self.self_type,
                self_args=self.self_args,
                inter_type=self.inter_type,
                inter_args=self.inter_args,
                w_init_type=self.w_init_type,
                w_init_var=self.w_init_var,
                w_init_gain=self.w_init_gain,
                empty_first_block=empty_first_block,
                seed=seed,
            )
            # print("hidden weight shape: ", sparse_mask.shape)

        else:
            raise ValueError("Arch type '{}' is not supported".format(self.archi_type))

        W_hidden = torch.nn.Linear(mat.shape[0], mat.shape[1], bias=self.hidden_bias, device=self.device)
        W_hidden.weight.data = mat
        # print("after hidden weight shape: ", W_hidden.weight.data.shape)

        W_dict = {"hidden": W_hidden}

        # Add the input weights if any

        if InType.NONE in self.input_type:
            W_dict["in"] = None
            output_in_offset = 0
            assert self.input_dim <= sum(group_sizes), (
                '"None" input weights require the number of hidden units (currently {}) to be greater or equal to the number of inputs (currently {})'
            ).format(sum(group_sizes), self.input_dim)

        elif InType.INT in self.input_type:
            W_dict["in"] = None

            if (InType.FULL in self.input_type) or (InType.FIRST in self.input_type):
                # raise NotImplementedError("Input type '{}' not implemented yet".format(self.input_type))

                input_in_dim = input_out_start = self.input_dim
                input_in_start = 0

                if InType.FULL in self.input_type:
                    input_out_dim = sum(group_sizes)
                elif InType.FIRST in self.input_type:
                    input_out_dim = group_sizes[0]

                mat, sparse_mask = add_input_output_weights(
                    weight=W_dict["hidden"].weight.data,
                    mask=sparse_mask,
                    input_out_dim=input_out_dim,
                    input_out_start=input_out_start,
                    input_in_dim=input_in_dim,
                    input_type=InterDense(),
                    w_init_type=self.w_init_type,
                    w_init_var=self.w_init_var,
                    w_init_gain=self.w_init_gain,
                    device=self.device,
                    seed=seed,
                )

                W_dict["hidden"].weight.data = mat
                output_in_offset = input_in_dim

        elif InType.EXT in self.input_type:
            output_in_offset = 0
            if InType.FULL in self.input_type:
                out_features = sum(group_sizes)
            elif InType.FIRST in self.input_type:
                out_features = group_sizes[0]
            else:
                raise NotImplementedError("Input type EXT needs to also be FULL or FIRST, but got '{}'".format(self.input_type))
            # W_in is implemented backward to allow for an input node bias term
            W_in = init_linear_layer(
                torch.nn.Linear(in_features=out_features, out_features=self.input_dim, device=self.device, bias=self.in_bias),
                distrib_type=self.w_init_type, var=self.w_init_var, gain=self.w_init_gain, seed=seed,
            )

            W_dict = {"in": W_in.to(self.device), **W_dict}

        else:
            raise NotImplementedError("Input type '{}' is not supported yet".format(self.input_type))

        # Add the output weights if any
        if OutType.NONE in self.output_type:
            W_dict["out"] = None
            assert self.output_dim <= sum(group_sizes), (
                '"None" output weights require the number of hidden units (currently {}) to be greater or equal to the number of inputs (currently {})'
            ).format(sum(group_sizes), self.output_dim)

        elif OutType.INT in self.output_type:
            W_dict["out"] = None
            # if InType.INT not in self.input_type: # else, output weights were already added
            # by default dense, by default full output
            if OutType.FULL in self.output_type:
                out_in_start = 0
                output_in_dim = sum(group_sizes)
            elif OutType.LAST in self.output_type:
                # out_start = sum(group_sizes[:-1])
                out_in_start = sum(group_sizes[:-1])
                output_in_dim = group_sizes[-1]
            else:
                raise NotImplementedError("Output type '{}' should include either FULL or LAST".format(self.output_type))
            # print("output offset: ", output_offset, ", out_start: ", out_start, ", output_in_dim: ", sum(group_sizes))
            # print("W_dict['hidden'].weight.data.shape: ", W_dict['hidden'].weight.data.shape)
            # print(f"mask={sparse_mask.shape}, output_in_dim={sum(group_sizes)}, output_out_dim={self.output_dim}, " +\
            #     f"output_in_start={output_offset+out_start}")

            # print("output_in_dim: ", output_in_dim, " out_start: ", out_start, " output_offset: ", output_offset, "weigh.shape: ", W_dict['hidden'].weight.data.shape)
            mat, sparse_mask = add_input_output_weights(
                weight=W_dict["hidden"].weight.data,
                mask=sparse_mask,
                output_in_dim=output_in_dim,
                output_out_dim=self.output_dim,
                output_in_start=output_in_offset + out_in_start,
                output_type=InterDense(),
                w_init_type=self.w_init_type,
                w_init_var=self.w_init_var,
                w_init_gain=self.w_init_gain,
                device=self.device,
                seed=seed,
            )
            W_hidden = torch.nn.Linear(mat.shape[0], mat.shape[1], device=self.device, bias = self.hidden_bias)
            W_hidden.weight.data = mat
            W_dict["hidden"] = W_hidden

            # print("hidden weight shape after output: ", W_hidden.weight.data.shape)

        else:
            raise NotImplementedError("Output type '{}' is not supported yet".format(self.output_type))

        W = torch.nn.ModuleDict(W_dict)
        return W.to(self.device), sparse_mask.to(self.device)

    def get_param_number(self):
        W, sparse_mask = self.reset_weights()
        nb_param = 0
        if InType.EXT in self.input_type:
            nb_param += W["in"].weight.numel()
            if W["in"].bias is not None:
                nb_param += W["in"].bias.numel()

        if OutType.EXT in self.output_type:
            nb_param += W["out"].weight.numel() + W["out"].bias.numel()
            if W["out"].bias is not None:
                nb_param += W["out"].bias.numel()

        nb_param += torch.count_nonzero(sparse_mask) / 2  # Count non-zero elements in the sparse mask
        nb_param += sparse_mask.shape[0]
        return nb_param

    @staticmethod
    def approx_number_of_params(
        group_sizes: list[int],
        archi_type: str,
        input_dim: int,
        output_dim: int,
        input_type: InType = InType.EXT | InType.FULL,
        output_type: OutType = OutType.INT | OutType.FULL,
        self_type: SelfLink = SelfLink.DENSE,
        self_args: dict = {},
        inter_type: InterLink = InterLink.SMALL,
        inter_args: dict = {},
        w_init_type: str = "uniform",
        w_init_var: str = "kaiming",
        w_init_gain: float = 1.0,
        device=config.device,
        *args,
        **kwargs,
    ):
        group_sizes = np.array(group_sizes)
        dim = sum(group_sizes)

        block_sizes = np.outer(group_sizes, group_sizes)

        if archi_type == "layered":
            block_sizes = np.tril(np.triu(block_sizes, k=-1), k=1)
            # print("group sizes:", group_sizes)
            # print("block sizes:", block_sizes)

        if ("empty_first_block" in kwargs) and (kwargs["empty_first_block"]):
            block_sizes[0, 0] = 0

        # intra group weights
        if self_type in SelfLink.DENSE:
            nb = np.sum(np.diag(block_sizes))
        elif self_type in SelfLink.SPARSE:
            self_frac = self_args["frac"]
            nb = np.sum(self_frac * np.diag(block_sizes))
        elif self_type in SelfLink.NONE:
            nb = 0
        else:
            raise NotImplementedError("Self type '{}' is not supported yet".format(self_type))

        # inter group weights
        np.fill_diagonal(block_sizes, 0)
        if inter_type in InterLink.DENSE:
            nb += np.sum((block_sizes).astype(int))
            # print("inter dense param _size: ", np.sum((block_sizes).astype(int)))
        elif inter_type in InterLink.SMALL or inter_type in InterLink.SPARSE:
            inter_frac = inter_args["frac"]
            nb += np.sum((inter_frac * block_sizes).astype(int))
        elif inter_type in InterLink.NONE:
            pass
        else:
            raise NotImplementedError("Inter type '{}' is not supported yet".format(inter_type))

        nb /= 2
        # input weights
        if (InType.NONE in input_type) or (InType.INT in input_type):
            pass
        elif InType.FULL in input_type:
            nb += dim * input_dim
        elif InType.FIRST in input_type:
            nb += group_sizes[0] * input_dim
        else:
            raise NotImplementedError("Input type '{}' is not supported yet".format(input_type))

        # output weights

        if OutType.FULL in output_type:
            nb += dim * output_dim
        elif OutType.LAST in output_type:
            nb += group_sizes[-1] * output_dim
        elif OutType.NONE in output_type:
            pass
        else:
            raise NotImplementedError("Output type '{}' is not supported yet".format(output_type))

        # bias
        # input bias
        if (InType.NONE in input_type) or (InType.INT in input_type):
            pass
        elif InType.EXT in input_type:
            if InType.FULL in input_type:
                nb += dim
            elif InType.FIRST in input_type:
                nb += group_sizes[0]
            else:
                raise NotImplementedError("Input type '{}' is not supported yet".format(input_type))
        else:
            raise NotImplementedError("Input type '{}' is not supported yet".format(input_type))

        # output bias
        if (OutType.NONE in output_type) or (OutType.SOFT in output_type):
            pass
        elif OutType.INT in output_type:
            nb += output_dim
        else:
            raise NotImplementedError("Output type '{}' is not supported yet".format(output_type))

        # hidden bias
        nb += np.sum(group_sizes)
        return int(nb)
