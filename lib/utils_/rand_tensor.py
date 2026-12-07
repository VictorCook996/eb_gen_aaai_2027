import torch
from typing import Optional


def random_tensor(shape:tuple[int,...], range:Optional[tuple[float, float]]=None, dist:str="normal", device:str="cpu", requires_grad:bool=False):

    if dist == "normal":
        if range is None:
            range = (-1.0, 1.0)
        new_tensor = torch.distributions.Normal((range[1] + range[0])/2, abs(range[1] - range[0])).sample(shape).to(device).to(torch.float32)

    elif dist == "uniform":
        if range is None:
            range = (-1.0, 1.0)
        new_tensor = torch.distributions.Uniform(min(range), max(range)).sample(shape).to(device).to(torch.float32)
    elif dist == "null":
        new_tensor = torch.zeros(shape, device=device, requires_grad=False)
    else:
        raise ValueError("Unknown value distribution for tensor")

    new_tensor.requires_grad_(requires_grad)

    return new_tensor
