import math
import torch
import time
import numpy as np
import torch.nn.init as init


def bi_normal_init(weights:torch.Tensor, mean1:float=-1.0, mean2:float=None, std1:float=0.1, std2:float=None):
    if mean2 is None:
        mean2 = -mean1
    if std2 is None:
        std2 = std1
    mean = torch.tensor([mean1, mean2])
    std = torch.tensor([std1, std2])
    init.normal_(weights, mean=mean, std=std)
    return weights


def bimodal_normal_init(tensor, mean1:float=-1.0, mean2:float=None, std1:float=0.2, std2:float=None, mixing_prob=0.5):
    """
    Initialize tensor weights using a mixture of two normal distributions.

    Args:
        tensor: torch.Tensor to initialize
        mean1: mean of first normal distribution
        mean2: mean of second normal distribution
        std1: standard deviation of first normal distribution
        std2: standard deviation of second normal distribution
        mixing_prob: probability of sampling from first distribution
    """
    if mean2 is None:
        mean2 = -mean1
    if std2 is None:
        std2 = std1
    with torch.no_grad():
        # Generate mask for which values come from which distribution
        mask = torch.rand_like(tensor) < mixing_prob

        # Generate samples from both distributions
        dist1 = torch.randn_like(tensor) * std1 + mean1
        dist2 = torch.randn_like(tensor) * std2 + mean2

        # Combine the distributions using the mask
        tensor.data = torch.where(mask, dist1, dist2)

    return tensor



def init_weights(
    weights: torch.Tensor = None,
    shape: tuple = None,
    distrib_type: str = 'uniform',
    var: float | str = 'kaiming',
    gain: float = 1.0,
    seed: int = None,
    bias: torch.Tensor = None,
) -> torch.Tensor:
    if seed is not None:
        torch.manual_seed(seed)
    else:
        torch.manual_seed(int(time.time()))

    assert weights is not None or shape is not None, "weights or shape must be provided"
    assert (isinstance(var, (float, int)) or (var in ['xavier', 'kaiming', 'hopfield', 'spectral', 'glorot-bengio'])), \
        f"var ({var}) must be a float or one of ['xavier', 'kaiming', 'hopfield', 'spectral', 'glorot-bengio']"

    if shape is not None:
        weights = torch.zeros(shape)

    # Weight initialization
    if var == 'glorot-bengio':
        var = np.sqrt(6 / (weights.shape[0] + weights.shape[1]))

    if distrib_type == 'uniform':
        if isinstance(var, (float, int)):
            init.uniform_(weights, a=-var*gain, b=var*gain)
        elif var == 'xavier':
            init.xavier_uniform_(weights, gain=gain)
        elif var == 'kaiming':
            if gain != 1.0:
                raise NotImplementedError("kaiming uniform initialization doesn't yet support gain != 1.0")
            init.kaiming_uniform_(weights, mode='fan_out')

    elif distrib_type == 'normal':
        if isinstance(var, (float, int)):
            init.normal_(weights, mean=0, std=var*gain)
        elif var == 'xavier':
            init.xavier_normal_(weights, gain=gain)
        elif var == 'kaiming':
            if gain != 1.0:
                raise NotImplementedError("kaiming normal initialization doesn't yet support gain != 1.0")
            init.kaiming_normal_(weights, mode='fan_out')


    elif distrib_type == 'orthogonal':
        init.orthogonal_(weights, gain=gain)

    elif distrib_type == 'binormal':
        if gain != 1.0:
            raise NotImplementedError("bimodal normal initialization doesn't yet support gain != 1.0")
        weights = bimodal_normal_init(weights, mean1=-0.2, mean2=None, std1=0.05)

    elif distrib_type == 'custom':
        def custom_init(tensor):
            with torch.no_grad():
                tensor.data = torch.from_numpy(np.random.laplace(0, 1, tensor.shape))
            return tensor
        weights = custom_init(weights)

    elif distrib_type == 'None':
        pass

    else:
        raise ValueError(f"Unknown distribution type: {distrib_type}")

    # Bias initialization
    if bias is not None:
        fan_in, fan_out = init._calculate_fan_in_and_fan_out(weights)
        if var == 'kaiming':
            bias_scale = 1 / math.sqrt(fan_in)  # or sqrt(2/fan_in) for Kaiming-like scaling
        elif var == 'xavier':
            fan_avg = (fan_in + fan_out) / 2
            bias_scale = 1 / math.sqrt(fan_avg)
        elif isinstance(var, (float, int)):
            bias_scale = var  # or var/10 to keep biases smaller
        else:
            bias_scale = 1.0  # default

        bound = bias_scale
        init.uniform_(bias, -bound, bound)

    return weights



#%% Weight distribution initialization
def init_linear_layer(layer:torch.nn.Linear, distrib_type:str='uniform', var:float|str='kaiming', gain:float=1.0, seed=None)->torch.nn.Linear:
    init_weights(weights=layer.weight, distrib_type=distrib_type, var=var, gain=gain, seed=seed, bias=layer.bias)
    return layer
