import torch
import math
from torch.optim import Optimizer
from lib.config import device



class MatrixAdam(Optimizer):
    def __init__(self, params, lr=0.001, betas=(0.9, 0.999), eps=1e-8):
        """
        lr, betas, and eps can be Tensors matching the shape of params.
        betas should be a tuple of (beta1_tensor, beta2_tensor).
        """
        lr = torch.tensor(lr)
        eps = eps
        betas = (betas[0], betas[1])

        defaults = dict(lr=lr, betas=betas, eps=eps)
        super(MatrixAdam, self).__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            # Hyperparameters for this group
            lr = group['lr'].to(device)
            beta1, beta2 = group['betas']
            beta1, beta2 = torch.tensor(beta1, device=device), torch.tensor(beta2, device=device) 
            eps = torch.tensor(group['eps'], device=device) 

            for p in group['params']:
                if p.grad is None:
                    continue
                
                grad = p.grad
                state = self.state[p]

                # State initialization
                if len(state) == 0:
                    state['step'] = 0
                    state['exp_avg'] = torch.zeros_like(p, )
                    state['exp_avg_sq'] = torch.zeros_like(p)

                exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']
                state['step'] += 1

                # 1. Update biased first moment estimate
                # m = beta1 * m + (1 - beta1) * grad
                exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)

                # 2. Update biased second raw moment estimate
                # v = beta2 * v + (1 - beta2) * grad^2
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

                # 3. Bias corrections (These become tensors if betas are tensors)
                bias_correction1 = 1 - beta1 ** state['step']
                bias_correction2 = 1 - beta2 ** state['step']

                # 4. Compute adaptive learning rate scale
                # denom = (sqrt(v / bias2) + eps)
                denom = (exp_avg_sq.sqrt() / torch.sqrt(bias_correction2)).add_(eps)

                # 5. Final Update
                # p = p - lr * (m / bias1) / denom
                step_size = lr / bias_correction1
                p.addcdiv_(exp_avg, denom, value=-step_size if isinstance(step_size, float) else -1.0)
                
                # If step_size is a tensor, we multiply manually
                if torch.is_tensor(step_size):
                     p.add_((exp_avg / denom) * step_size, alpha=-1.0)

        return loss