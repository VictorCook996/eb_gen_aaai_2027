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

import abc

import torch

class CEnergy(abc.ABC):
    """
    Abstract base class for all supervised learning cost functions.

    Attributes:
        beta: Scalar weighting factor of the cost function
        target: Current target tensor for the cost function
    """
    def __init__(self, beta, permut=[], **kwargs):
        super(CEnergy, self).__init__()
        self.beta = beta
        self.target = None
        self.permut = permut

    @abc.abstractmethod
    def compute_energy(self, u_last, beta=None):
        """
        Compute energy/loss given a prediction.

        Args:
            Activation of the last layer, i.e. the prediction
        """
        return

    def set_permut(self, permut=[]):
        self.permut = permut

    def set_target(self, target):
        """
        Set new target tensor for the cost function.

        Args:
            target: target tensor
        """

        if target is not None:
            if len(self.permut) == 0:
                self.permut = list(range(target.shape[1]))
            self.target = target[:, self.permut]
        else:
            self.target = None
            
    def __str__(self):
        return f'(beta={self.beta}, permut={self.permut})'
            
    def to_dict(self):
        return {'beta': self.beta}
    
    @classmethod
    def from_dict(cls, data):
        return cls(**data)


# 
class BinaryCrossEntropy(CEnergy):
    """
    Cross entropy cost function.
    """
    def __init__(self, beta, **kwargs):
        super(BinaryCrossEntropy, self).__init__(beta, **kwargs)
        
    def __str__(self):
        return 'BinaryCrossEntropy' + super().__str__()

    def compute_energy(self, u_last, beta=None):
        """
        Compute cross-entropy loss given a prediction.
        Args:
            Activation of the last layer, i.e. the prediction
        """
        # doc says input should be unnormalized logits, therefore no softmax needed

        if beta is None:
            beta = self.beta
        if self.target is not None:
            loss = torch.nn.functional.binary_cross_entropy_with_logits(u_last, self.target, reduction='none')  
            return beta * loss
        else:
            return torch.zeros(u_last.shape)

    def set_target(self, target):
        super(BinaryCrossEntropy, self).set_target(target)
        # if self.target is not None:
        #     # Need to transform target for the F.cross_entropy function
        #     self.target = self.target.argmax(dim=1)
        pass
            
    def to_dict(self):
        data = super().to_dict()
        data['name'] = 'binary_cross_entropy'
        return data


class CrossEntropy(CEnergy):
    """
    Cross entropy cost function.
    """
    def __init__(self, beta, **kwargs):
        super(CrossEntropy, self).__init__(beta, **kwargs)
        
    def __str__(self):
        return 'CrossEntropy' + super().__str__()

    def compute_energy(self, u_last, beta=None):
        """
        Compute cross-entropy loss given a prediction.
        Args:
            Activation of the last layer, i.e. the prediction
        """
        # doc says input should be unnormalized logits, therefore no softmax needed

        if beta is None:
            beta = self.beta
        if self.target is not None:
            loss = torch.nn.functional.cross_entropy(u_last, self.target, reduction='none')  
            return beta * loss
        else:
            return torch.zeros(u_last.shape[0])

    def set_target(self, target):
        super(CrossEntropy, self).set_target(target)
        if self.target is not None:
            # Need to transform target for the F.cross_entropy function
            self.target = self.target.argmax(dim=1)
            
    def to_dict(self):
        data = super().to_dict()
        data['name'] = 'cross_entropy'
        return data

class SquaredError(CEnergy):
    """
    Squared energy cost function.
    """
    def __init__(self, beta, add_L1=False, **kwargs):
        super(SquaredError, self).__init__(beta, **kwargs) 
        self.add_L1 = add_L1

    def __str__(self):
        return 'SquaredError' + super().__str__()


    def compute_energy(self, u_last, beta=None):
        """
        Compute mean squared error loss given a prediction.

        Args:
            Activation of the last layer, i.e. the prediction
        """
        if beta is None:
            beta = self.beta

        loss = torch.zeros_like(u_last)
        
        if self.add_L1:
            loss += torch.nn.functional.l1_loss(u_last, torch.zeros_like(u_last))
    
        if self.target is not None:
            loss += torch.nn.functional.mse_loss(u_last, self.target.to(u_last), reduction='none')
        else:
            loss += torch.zeros_like(u_last)
        
        return beta * 0.5 * torch.sum(loss, dim=1)

    def to_dict(self):
        data = super().to_dict()
        data['name'] = 'squared_error'
        return data
    
class SparseCost(CEnergy):
    """
    Squared energy cost function.
    """
    def __init__(self, beta, **kwargs):
        super(SparseCost, self).__init__(beta, **kwargs) 


    def __str__(self):
        return 'SparseCost' + super().__str__()


    def compute_energy(self, u_last, beta=None):
        """
        Compute mean squared error loss given a prediction.

        Args:
            Activation of the last layer, i.e. the prediction
        """
        if beta is None:
            beta = self.beta

        loss = torch.nn.functional.l1_loss(u_last, torch.zeros_like(u_last))
        
        return beta * loss

    def to_dict(self):
        data = super().to_dict()
        data['name'] = 'sparse_cost'
        return data




#%% Avalanche custom criterions