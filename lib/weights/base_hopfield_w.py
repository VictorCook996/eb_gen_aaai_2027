
from lib.flags_dataclass import InType, OutType
import torch
from lib import config

from abc import ABC, abstractmethod
class HopfieldWeights(torch.nn.Module, ABC):
    def __init__(self, input_dim:int, output_dim:int,
                 input_type:InType=InType.EXT|InType.FULL, output_type:OutType=OutType.INT|OutType.FULL,
                 w_init_type:str="uniform", w_init_var:str="kaiming", w_init_gain:float=1.0, device=config.device,
                 *args, **kwargs):
        super(HopfieldWeights, self).__init__(*args, **kwargs)
        self.w_init_type = w_init_type
        self.w_init_var = w_init_var
        self.w_init_gain = w_init_gain
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.input_type = InType.from_names(input_type) if not isinstance(input_type, InType) else input_type
        self.output_type = OutType.from_names(output_type) if not isinstance(output_type, OutType) else output_type
        self.device = device

    @abstractmethod
    def get_dimensions(self, with_io=False):
        raise NotImplementedError

    @abstractmethod
    def reset_weights(self, *args, **kwargs)-> tuple[torch.nn.ModuleList, torch.Tensor]:
        raise NotImplementedError

    @abstractmethod
    def get_param_number(self):
        raise NotImplementedError

    @abstractmethod
    def to_dict(self):
        return {
            'w_init_type': self.w_init_type,
            'w_init_var': self.w_init_var,
            'w_init_gain': self.w_init_gain,
            'input_dim': self.input_dim,
            'output_dim': self.output_dim,
            'input_type': self.input_type.to_names(),
            'output_type': self.output_type.to_names()
        }


    @classmethod
    def from_dict(cls, data, check=False):

        if check:
            assert all(k in data for k in ['w_init_type', 'w_init_var', 'w_init_gain', 'input_dim', 'output_dim',
                                     'input_type', 'output_type', 'device'])

        data['input_type'] = InType.from_names(data['input_type'])
        data['output_type'] = OutType.from_names(data['output_type'])

        return cls(**data)
