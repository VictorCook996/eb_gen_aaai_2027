# MIT License
# Improved Energy-Based Model Implementation for Equilibrium Propagation

from enum import Enum
import json
import os

import torch
import torch.nn as nn

from lib import utils, w_init as w_init, config, cost, flags_dataclass, cost
from .w_init import InType, OutType, CarvedSparseMatWeights

import datetime
import copy

import math

#%% ActivationAvl class



EnergyElem = flags_dataclass.EnergyElem


class ActivationAvl(torch.nn.Module):
    """Hopfield network state vector manager with energy computation and updates."""
    def __init__(self, phi_str:str, in_cost:cost.SquaredError, out_cost:cost.CEnergy, batch_size, dimensions, dt,
                 input_dim, output_dim, tau=1.0, optimizer_str:str|None=None, optim_params:dict={},
                 input_type:w_init.InType=w_init.InType.FULL|w_init.InType.EXT, e_flag:EnergyElem=None,
                 state_range:tuple[float,float]|None=None, input_act=False, output_act=True,
                 *args, **kwargs):
        super(ActivationAvl, self).__init__()

        self.hidden_dims = dimensions
        self.dim = sum(dimensions)
        self.input_type = input_type
        self.input_dim = input_dim
        self.output_dim = output_dim

        self.in_cost = in_cost
        self.out_cost = out_cost
        self.batch_size = batch_size

        self.e_flag = e_flag

        self.is_input = False

        self.phi_str = phi_str
        # print("phi_str:", phi_str)
        if isinstance(phi_str, list):
            for nl in phi_str:
                if nl != "id":
                    break

        else:
            nl = phi_str

        if state_range is None:
            if nl == "sigmoid" or nl == "hard_sigmoid":
                state_range = (-0.5, 0.5)
            elif nl == "tanh":
                state_range = (-0.5, 0.5)
            else:
                state_range = (-1.0, 1.0)

        self.state_range = state_range

        self.input_act = input_act
        self.output_act = output_act

        self.phi = utils.create_activations(phi_str, 3, input_act=input_act, output_act=output_act)


        # self.state = torch.nn.Parameter(torch.zeros((self.batch_size, self.dim), device=config.device), requires_grad=True)

        self.register_buffer( "state",
            torch.zeros((batch_size, self.dim), device=config.device)
        )

        self.state_mask = torch.zeros((batch_size, self.dim), device=config.device).fill_(float('nan'))

        self.reset_state(None)


        self.state_grad = None

        self.dt = dt
        self.tau = tau

        # print("before creating state optimizer")


        self.optimizer: torch.optim.Optimizer | None
        if optimizer_str is None:
            self.optimizer = None
        else:
            self.optimizer = utils.create_optimizer(self, optimizer_name=optimizer_str, lr=dt/tau, **optim_params)

        self.batch_E = None
        self.hidden_idx = 1

    def __str__(self):

        return "Activation Object:\n\tfull state dimenson:{}, batch size:{}, hidden state layers dimensions:{}, input dimension:{}, output dimension:{}\
            \n\tstate range: {}\n\tinput cost: {}, output_cost: {}\n\tactivation function(s): {}, dt: {}, state optimizer: {}"\
            .format(self.dim, self.batch_size, self.hidden_dims, self.input_dim, self.output_dim, self.state_range,
                    self.in_cost, self.out_cost,  self.phi_str, self.dt, self.tau, self.optimizer)

    def set_batch_size(self, batch_size):
        self.batch_size = batch_size

    def freeze_state(self):
        self.state.requires_grad_(False)

    def unfreeze_state(self):
        self.state.requires_grad_(True)

    def random_state(self, state_range:tuple[float,float]|None=None, freeze:bool=False, dist:str="normal"):
        if state_range is None:
            state_range = self.state_range
        return utils.random_tensor((self.get_batch_size(), self.dim), state_range, dist, device=config.device, requires_grad=not freeze)

    def _set_state(self, state:torch.Tensor, force=False, freeze:bool=False):
        # Checks if new state is of correct shape and sets state accordingly
        # Only method allowed to explicitely set the state variable, all other methods should use it to change the state

        # print("Setting state with shape:{}, model shape:{}".format(state.shape, (self.get_batch_size(), self.dim)))

        if len(state.shape) == 1: # batch size is 1
            state = state.unsqueeze(0)
        elif len(state.shape) == 2:
            pass
        elif len(state.shape) == 3:
            state = state.flatten(1)
        else:
            raise ValueError("State must have shape (batch_size, dim) or (dim,), here has shape {}".format(state.shape))

        with torch.no_grad():
            if not force:
                assert tuple(state.shape) == (self.state.shape[0], self.dim), "State shape (shape: {}) does not match model state shape (shape: {})".format(tuple(state.shape), (self.state.shape[0], self.dim))
            else:
                new_batch_size = state.shape[0]
                assert state.shape[1] == self.dim, "new state feature size ({}) should corespond to state object dim ({})".format(state.shape[0], self.dim)
                if new_batch_size != self.state.shape[0]:
                    # print("Changing batch size from {} to {}".format(self.state.shape[0], new_batch_size))
                    self.set_batch_size(new_batch_size)
                    self.state = torch.nn.Parameter(torch.zeros((self.batch_size, self.dim), device=config.device, requires_grad=False))
                    self.state_mask = utils.resize_tensor(self.state_mask, self.batch_size, copy_scheme="repeat")
                    if self.optimizer is not None:
                        self.optimizer = type(self.optimizer)(self.parameters(), **self.optimizer.defaults)

            # self.state.copy_(state).to(config.device)
            # out-of-place operation, doesn't break grad operations
            self.state.data = state
            if not freeze:
                self.state.requires_grad_(True)

    def set_state(self, state:torch.Tensor|None, state_range:tuple[float,float]|None=None, force:bool=False, freeze:bool=False):

        if state is None:
            state = self.random_state(state_range=state_range)

        self._set_state(state, force=force, freeze=freeze)

    def clamp_state(self, state_mask:torch.Tensor|None=None, state:torch.Tensor|None=None, unclamp:bool=False, force:bool=False, freeze:bool=False):
        # Sets clamped state units (none 'NaN' units in <state_mask>) to their corresponding valus in state_mask
        if state is None:
            state = self.get_state()

        if state_mask is not None:
            assert state_mask.shape[0] == self.batch_size, \
                "State batch size (shape: {}) does not match model batch size ({})".format(state_mask.shape, self.batch_size)
            if len(state_mask.shape)>2:
                state_mask = state_mask.flatten(1)
            self.state_mask = state_mask.to(config.device)

        if ((state_mask is None) and (self.state_mask is None)) or (unclamp):
            self.state_mask = torch.zeros_like(state)
            self.state_mask[:,:] = float('nan')

        if force and (self.state_mask.shape[0] != state.shape[0]):
            self.state_mask = utils.resize_tensor(self.state_mask, self.batch_size, copy_scheme="repeat")


        self._set_state(torch.where(torch.isnan(self.state_mask), state, self.state_mask), force=force, freeze=freeze)
        return

    def reset_state(self, state:torch.Tensor|None=None, state_range:tuple[float,float]|None=None,
                    force:bool=False, freeze:bool=False):

        if state is None:
            state = self.random_state(state_range=state_range, freeze=freeze)

        self.clamp_state(state=state, force=force, freeze=freeze)

        # self.zero_grad() #TODO comment and see if it still works

    def reset_input_state(self, input:torch.Tensor|None=None, state_range:tuple[float,float]|None=None, freeze:bool=False):

        if input is None:
            input = self.random_state(state_range=state_range)

        assert input.shape == (self.batch_size, self.input_dim), "Input shape ({}) does not match model input shape ({})".format(input.shape,  (self.batch_size, self.input_dim))

        new_state = self.get_state().clone() # is the clone necessary?

        new_state[:,:self.input_dim] = input
        # updates state vector, applies clamping
        self.reset_state(new_state, freeze=freeze)

    def get_input_state(self, state:torch.Tensor|None=None):
        # backward compatibility
        if state is None:
            state = self.state
        return state[:,:self.input_dim]

    def get_output_state(self, state:torch.Tensor|None=None):
        # backward compatibility
        if state is None:
            state = self.state
        if self.output_dim == 0:
            return torch.zeros((self.batch_size, 0), device=config.device)
        else:
            return state[:, -self.output_dim:]

    # @torch.compile # compiles well
    def get_state_slice(self, state:torch.Tensor|None=None, flag="full") -> torch.Tensor:
        # flag: "full", "hidden", "input", "output", "input_hidden", "hidden_output"
        if flag == "full":
            return state
        elif flag == "input":
            return self.get_input_state(state)
        elif flag == "hidden":
            return state[:, self.input_dim:self.dim-self.output_dim]
        elif flag == "output":
            return self.get_output_state(state)
        elif flag == "input_hidden":
            return state[:, :self.dim-self.output_dim]
        elif flag == "hidden_output":
            return state[:, self.input_dim:]
        else:
            raise ValueError("Invalid flag: {}. Use 'full' or 'hidden'.".format(flag))

    # @torch.compile # compiles well
    def get_state(self, flag="full", state:torch.Tensor|None=None) -> torch.Tensor:
        if state is None:
            state = self.state
        return self.get_state_slice(state, flag)

    def get_state_mask(self, flag="full", state_mask:torch.Tensor|None=None)->torch.Tensor:
        if state_mask is None:
            state_mask = self.state_mask
        # flag: "full" or "hidden"
        return self.get_state_slice(state_mask, flag)

    # @torch.compile
    def get_activated_state(self, flag="full", state:torch.Tensor|None=None)->torch.Tensor:
        if state is None:
            state = self.state

        if flag == "full":
            input_activated_state = self.phi[0](self.get_state_slice(state, "input"))
            hidden_activated_state = self.phi[1](self.get_state_slice(state, "hidden"))
            if len(self.phi) > 2:
                output_activated_state = self.phi[2](self.get_state_slice(state, "output"))
            else:
                output_activated_state = self.phi[1](self.get_state_slice(state, "output"))
            return torch.cat((input_activated_state, hidden_activated_state, output_activated_state), dim=1)
        elif flag == "input":
            return self.phi[0](self.get_state_slice(state, "input"))
        elif flag == "hidden":
            return self.phi[1](self.get_state_slice(state, "hidden"))
        elif flag == "output":
            if len(self.phi) > 2:
                return self.phi[2](self.get_state_slice(state, "output"))
            else:
                return self.phi[1](self.get_state_slice(state, "output"))
        elif flag == "input_hidden":
            input_activated_state = self.phi[0](self.get_state_slice(state, "input"))
            hidden_activated_state = self.phi[1](self.get_state_slice(state, "hidden"))
            return torch.cat((input_activated_state, hidden_activated_state), dim=1)
        elif flag == "hidden_output":
            if len(self.phi) > 2:
                hidden_activated_state = self.phi[1](self.get_state_slice(state, "hidden"))
                output_activated_state = self.phi[2](self.get_state_slice(state, "output"))
                return torch.cat((hidden_activated_state, output_activated_state), dim=1)
            else:
                return self.phi[1](self.get_state_slice(state, "hidden_output"))
        else:
            raise ValueError("Invalid flag: {}. Use 'full', 'input', 'hidden', or 'output'.".format(flag))

    def get_batch_size(self) -> int:
        return self.batch_size


    def get_input_mask(self, state_mask:torch.Tensor|None=None):
        # backward compatibility
        if state_mask is None:
            state_mask = self.state_mask
        return state_mask[:,:self.input_dim]

    def get_output_mask(self, state_mask:torch.Tensor|None=None):
        # backward compatibility
        if state_mask is None:
            state_mask = self.state_mask
        return state_mask[:, -self.output_dim:]

    def _set_mask(self, mask:torch.Tensor, state:torch.Tensor|None=None):
        if len(mask[0].shape) > 1: mask = mask.flatten(1)

        assert mask.shape[1] == self.dim, \
            "Input mask shape (shape: {}) does not match model input dim ({})".format(mask.shape, self.dim)

        if mask.shape[0] == self.get_batch_size():
            current_mask = self.state_mask
        else: # If input batch size changes, the entire state mask must be reset
            self.set_batch_size(mask.shape[0])
            current_mask = torch.full((self.get_batch_size(), self.state_mask.shape[1]), float('nan'), device=config.device)


        new_state_mask = mask.where(~torch.isinf(mask), current_mask)

        current_state = self.get_state().detach()
        if current_state.shape[0] != self.get_batch_size():
            new_state = self.random_state(freeze=True)
        else:
            new_state = current_state

        if state is not None:
            assert state.shape[0] == self.get_batch_size()

            new_state[:,:state.shape[1]] = state

        self.clamp_state(new_state_mask.to(config.device), state=new_state, force=True)

    def _set_hidden_mask(self, mask:torch.Tensor, state:torch.Tensor|None=None):
        # Checks if mask is of correct shape and sets state mask accordingly
        # if batch_size doesn't correspond to model's, sets new batch_size, resets state and state mask accordingly,
        #     puts input mask to mask ans rest of state mask to nan (free)
        #     then applies mask to state

        if len(mask[0].shape) > 1:
            mask = mask.flatten(1)

        hidden_dim = self.dim - self.input_dim - self.output_dim
        assert mask.shape[1] == hidden_dim, \
            "Input mask shape (shape: {}) does not match model input dim ({})".format(mask.shape, hidden_dim)

        new_state_mask = torch.full((mask.shape[0], self.dim), fill_value=float("inf"), device=config.device)
        new_state_mask[:,self.input_dim:-self.output_dim] = mask

        self._set_mask(new_state_mask, state)

    def _set_input_mask(self, input_mask:torch.Tensor, input_state:torch.Tensor|None=None):
        # Checks if input_mask is of correct shape and sets state mask accordingly
        # if batch_size doesn't correspond to model's, sets new batch_size, resets state and state mask accordingly,
        #     puts input mask to input_mask ans rest of state mask to nan (free)
        #     then applies mask to state

        if len(input_mask[0].shape) > 1:
            input_mask = input_mask.flatten(1)

        assert input_mask.shape[1] == self.input_dim, \
            "Input mask shape (shape: {}) does not match model input dim ({})".format(input_mask.shape, self.input_dim)

        new_state_mask = input_mask.new_full((input_mask.shape[0], self.dim), float("inf"))

        new_state_mask[:,:self.input_dim] = input_mask

        self._set_mask(new_state_mask, input_state)

    def set_input(self, input=None, is_input:bool=True, clamp="hard"):
        # set input for relaxation.
        self.is_input = is_input

        assert clamp in ["soft", "hard", "soft_joint", "init"], "Invalid clamp value: {}. Use 'soft', 'soft_joint', 'init' or 'hard'.".format(clamp)

        if input is None:
            if clamp in ["soft", "soft_joint"]:
                self.set_input_target(None)
            input_mask = torch.full_like(self.get_input_mask(), float('nan'), device=config.device)
        else:
            if clamp in ["soft", "soft_joint"]:
                assert not torch.any(torch.isnan(input)), "For soft clamping, input can't be damaged"
                self.set_input_target(input)
                input_mask = torch.full_like(input, float('nan'), device=config.device)
            elif clamp == "hard":
                input_mask = input
            elif clamp == "init":
                input_mask = torch.full_like(input, float('nan'), device=config.device)
            else:
                raise ValueError("Invalid clamp value: {}".format(clamp))

        if clamp == "init":
            input_state = input
        else:
            input_state = None

        self._set_input_mask(input_mask, input_state)

    def _set_output_mask(self, output_mask:torch.Tensor, output_state:torch.Tensor|None=None):
        # Checks if output_mask is of correct shape and sets state mask accordingly
        # if batch_size doesn't correspond to model's, sets new batch_size, resets state and state mask accordingly,
        #     puts output mask to output_mask ans rest of state mask to nan (free)
        #     then applies mask to state

        if len(output_mask[0].shape) > 1:
            output_mask = output_mask.flatten(1)

        assert output_mask.shape[1] == self.output_dim, \
            "Output mask shape (shape: {}) does not match model output dim ({})".format(output_mask.shape, self.output_dim)

        new_state_mask = torch.full((output_mask.shape[0], self.dim), fill_value=float("inf"), device=config.device)
        new_state_mask[:,:self.output_dim] = output_mask

        self._set_mask(new_state_mask, output_state)

    def set_output(self, output=None, clamp="hard"):
        # set output for relaxation.

        assert clamp in ["soft", "hard", "soft_joint", "init"], "Invalid clamp value: {}. Use 'soft', 'soft_joint', 'init' or 'hard'.".format(clamp)

        if output is None:
            if clamp in ["soft", "soft_joint"]:
                self.set_output_target(None)
            output_mask = torch.zeros_like(self.get_output_mask()).fill_(float('nan'))
        else:
            if clamp in ["soft", "soft_joint"]:
                assert not torch.any(torch.isnan(output)), "For soft clamping, output can't be damaged"
                self.set_output_target(output)
                output_mask = torch.zeros_like(output).fill_(float('nan'))
            elif clamp == "hard":
                output_mask = output
            elif clamp == "init":
                output_mask = torch.zeros_like(output).fill_(float('nan'))
            else:
                raise ValueError("Invalid clamp value: {}".format(clamp))

        if clamp == "init":
            output_state = output
        else:
            output_state = None

        self._set_output_mask(output_mask, output_state)

    def set_C_target(self, target):
        # Backward compatibility for set_C_target
        self.set_output_target(target)

    def set_output_target(self, target:torch.Tensor|None):
        if target is not None:
            if target.device != config.device:
                target = target.to(config.device)
            target = target.flatten(1)
        self.out_cost.set_target(target)

    def set_output_beta(self, beta):
        self.out_cost.beta = beta

    def set_input_target(self, target:torch.Tensor|None):

        if target is not None:
            if target.device != config.device:
                target = target.to(config.device)
            target = target.flatten(1)
        self.in_cost.set_target(target)

    def set_input_beta(self, beta=None):
        if beta is None:
            self.in_cost.beta = 10*self.out_cost.beta
        else:
            self.in_cost.beta = beta


    # @torch.compile(dynamic=True) # not compiling well
    def interaction_E(self, W:torch.nn.Linear, state:torch.Tensor|None=None):

        if InType.EXT in self.input_type:
            weight = W.weight
            bias = W.bias
        else:
            weight = W.weight[self.input_dim:, self.input_dim:]
            bias = None if W.bias is None else W.bias[self.input_dim:]

        hidden_output_state = self.get_activated_state("hidden_output", state)

        hidden_output_E = 0

        # Linear operation is computed twice: backward and forward
        self_hidden_output_interaction_E = 0.5*torch.einsum("bi,ij,bj->b", hidden_output_state, weight, hidden_output_state)
        hidden_output_E += self_hidden_output_interaction_E

        if bias is not None:
            hidden_output_bias_E = torch.einsum("bi,i->b", hidden_output_state, bias)
            hidden_output_E += hidden_output_bias_E

        return hidden_output_E


    # @torch.compile # compile bien
    def reg_E(self, state=None):
        if self.is_input:
            state_flag="full"
        else:
            state_flag="hidden_output"

        state = self.get_state(state_flag, state)

        return 0.5*torch.sum(state ** 2, dim=1)


    # @torch.compile() # compile bien
    def out_cost_E(self, target=None, state=None):
        if target is not None:
            save_target = self.out_cost.target
            self.out_cost.set_target(target)

        if self.out_cost.target is not None:
            cost_energy = self.out_cost.compute_energy(self.get_output_state(state=state))
        else:
            cost_energy = torch.zeros(self.get_batch_size() if state is None else state.shape[0], device=config.device)

        if target is not None:
            self.out_cost.set_target(save_target)

        return cost_energy

    # @torch.compile() # compile bien
    def in_cost_E(self, target=None, state=None):
        if target is not None:
            save_target = self.in_cost.target
            self.set_input_target(target)
        if self.in_cost.target is not None:
            cost_energy = self.in_cost.compute_energy(self.get_input_state(state=state))
        else:
            cost_energy = torch.zeros(self.get_batch_size() if state is None else state.shape[0], device=config.device)
        if target is not None:
            self.set_input_target(save_target)
        return cost_energy

    # @torch.compile() # compile pas bien
    def input_E(self, W: nn.ModuleDict, input=None, state=None):
        # Computes the input interaction and bias energy given the input state and full state (input+hidden+output
        # In the EXT case, the actual full state dimension depends on the input weight Matrix' input dimension

        if self.is_input or (InType.EXT not in self.input_type): # If the the model is curently taking an input signal, then an Input Energy is computed

            if InType.EXT in self.input_type:
                in_bias = W["in"].bias
                in_hidden_weight = W["in"].weight
            else:
                in_in_weight = W['hidden'].weight[:self.input_dim, :self.input_dim]
                in_bias = None if W['hidden'].bias is None else W['hidden'].bias[:self.input_dim]
                in_hidden_weight = W['hidden'].weight[:self.input_dim, self.input_dim:]

            if input is not None:
                self.reset_input_state(input, freeze=False)

            # state = self.get_state(flag="hidden_output", state=state)

            input_state = self.get_activated_state("input", state=state)
            hidden_output_state = self.get_activated_state("hidden_output", state=state)

            input_E = torch.zeros(input_state.shape[0], device=config.device) # , requires_grad=True)

            if InType.EXT not in self.input_type:
                self_input_energy = 0.5*torch.einsum("bi,ij,bj->b", input_state, in_in_weight, input_state)
                input_E += self_input_energy

            # Linear operation is computed twice: backward and forward
            input_hidden_interaction_E = 0.5*torch.einsum("bi,ij,bj->b", input_state, in_hidden_weight, hidden_output_state[:,:in_hidden_weight.shape[1]])
            input_E += input_hidden_interaction_E

            if in_bias is not None:
                input_bias_E = torch.einsum("bi,i->b", input_state, in_bias)
                input_E += input_bias_E

        # print("input_energy.requires_grad: ", input_energy.requires_grad)
        # print("input_energy: ", input_energy.mean().item())
        return input_E

    def forward(self, W:torch.nn.ModuleDict, state:torch.Tensor=None, return_components:bool=False,
                e_flag:EnergyElem|None=None):


        e_flag = e_flag if e_flag is not None else self.e_flag

        batch_size = state.shape[0] if state is not None else self.get_batch_size()

        # Compute energy without modifying u's requires_grad
        batch_E = torch.zeros(batch_size, device=config.device)

        if EnergyElem.INPUT in e_flag:
            batch_in_E = self.input_E(W, state=state)
        else: batch_in_E = torch.zeros(batch_size, device=config.device)

        if EnergyElem.INCOST in e_flag:
            batch_incost_E = self.in_cost_E(target=None, state=state)
        else: batch_incost_E = torch.zeros(batch_size, device=config.device)

        if EnergyElem.INTERACTION in e_flag:
            batch_inter_E = self.interaction_E(W["hidden"], state=state)
        else: batch_inter_E = torch.zeros(batch_size, device=config.device)


        if EnergyElem.REGULARIZATION in e_flag:
            batch_reg_E = self.reg_E(state=state)
        else:
            batch_reg_E = torch.zeros(batch_size, device=config.device)


        if EnergyElem.OUTCOST in e_flag:
            batch_cost_E = self.out_cost_E(target=None, state=state)
        else:
            batch_cost_E = torch.zeros(batch_size, device=config.device)

        batch_E = \
            - batch_inter_E \
            - batch_in_E \
            + batch_incost_E \
            + batch_reg_E \
            + batch_cost_E

        if not return_components:
            return batch_E
        else:
            return batch_E, batch_in_E, batch_incost_E, batch_reg_E, batch_inter_E, batch_cost_E

    def update_energy(self, W:torch.nn.ModuleList,
                e_flag:EnergyElem=None):
        # Ensure proper gradient computation
        self.zero_grad()
        W.zero_grad()

        self.batch_E, self.batch_in_E, self.batch_incost_E, self.batch_reg_E, self.batch_inter_E, self.batch_cost_E = \
            self(W, return_components=True, e_flag=e_flag)


    def get_E(self, W=None, training=False, update:bool=False, batched:bool=False, return_components:bool=False,
              e_flag:EnergyElem=None):

        if update:
            assert W is not None, "W must be provided if update is True"
            self.update_energy(W, e_flag=e_flag)

        if training:
            return self.batch_E

        if return_components:
            if batched:
                return self.batch_E.detach().clone(), self.batch_in_E.detach().clone(), self.batch_incost_E.detach().clone(), self.batch_reg_E.detach().clone(), self.batch_inter_E.detach().clone(), self.batch_cost_E.detach().clone()
            else:
                return self.batch_E.detach().mean(), self.batch_in_E.detach().mean(), self.batch_incost_E.detach().mean(), self.batch_reg_E.detach().mean(), self.batch_inter_E.detach().mean(), self.batch_cost_E.detach().mean()
        if batched:
            return self.batch_E.detach()
        return self.batch_E.detach().mean()



    def u_step(self, W, dt=None, tau=None, use_optimizer=False, return_grad=False, verbose=0,
                e_flag:EnergyElem=None, langevin:bool=False, noise_sigma:float=0.1):

        # Ensure proper gradient computation
        # if self.optimizer is None:
        #     use_optimizer = False
        # Compute energy with gradient tracking

        dt = self.dt if dt is None else dt
        tau = self.tau if tau is None else tau

        self.batch_E = self(W, e_flag=e_flag)

        init_grads = torch.ones(self.batch_size, dtype=torch.float, device=config.device, requires_grad=False)

        grad = torch.autograd.grad(
            # self.batch_E.sum(),
            self.batch_E,
            self.state,
            create_graph=False,
            retain_graph=False,
            grad_outputs=init_grads
        )[0]

        no_input_noise = False

        # Mask clamped units
        grad = grad * torch.isnan(self.state_mask)

        self.state_grad = grad

        previous_state = self.state.detach().clone()

        # Euler update (no graph!)
        with torch.no_grad():

            new_state = self.state.data - (dt / tau) * grad

            self.state.data = torch.where(torch.isnan(self.state_mask), new_state, self.state.data).requires_grad_(True)

            if langevin: # ULA update: x <- x - (step_size / (2 T)) * grad + sqrt(step_size) * N(0,1)
                noise = torch.randn_like(self.state, device=config.device) * noise_sigma
                if no_input_noise:
                    noise[:, :self.input_dim] = 0.0
                self.state.data += math.sqrt(2 * dt / tau) * noise * torch.isnan(self.state_mask)

        du_norm = (previous_state - self.state.detach().clone()).norm(dim=1).mean().item()

        # Clear gradients for next iteration
        self.zero_grad()

        if return_grad:
            raise NotImplementedError("return_grad=True but input state grad will not be returned")
            return du_norm, grad
        return du_norm

    def get_nb_clamped_input(self):
        return torch.sum(~torch.isnan(self.get_input_mask())).item()

    def get_nb_free_input(self):
        return torch.sum(torch.isnan(self.get_input_mask())).item()

    def numel(self):
        return self.state.numel()

    def zero_grad(self):
        """Zero gradients for parameters."""
        super().zero_grad()
        if self.state.grad is not None:
            self.state.grad.detach_()
            self.state.grad.zero_()



# %%

#%% Hopfield with Sparse weight matrix



from lib.weights.carved_sparse_w.sparse_mat_w import make_hidden_lr_matrices

class SparseMatHopNetAvl(torch.nn.Module):
    def __init__(self, batch_size, phi_str, dt,
                 out_cost, in_cost, out_beta:float|None=None, in_beta:float=-1,
                 method="ep", weight_wrapper:w_init.CarvedSparseMatWeights=None,
                 state_optimizer:str|None=None, state_optim_params:dict={},
                 tau=1.0, n_relax=50, nudge_n_relax=-1 , tol=1e-5, langevin_noise: float = 0.0,
                 gen_chain_len: int = 1, gen_relax_tol=-1, gen_n_relax=500,
                 # activation_class=ActivationAvl,
                 input_act=False, output_act=True, state_range:tuple[float, float]|None=None,
                 e_flag:EnergyElem=EnergyElem.NEWFULL, *args, **kwargs):
        super(SparseMatHopNetAvl, self).__init__()

        self.dt = dt
        self.tau = tau
        self.n_relax = n_relax
        self.tol = tol
        self.dynamics = {
            "dt": dt,
            "tau": tau,
            "n_relax": n_relax,
            "tol": tol,
        }
        self.langevin_noise = langevin_noise

        self.gen_chain_len = gen_chain_len
        self.gen_relax_tol = gen_relax_tol
        self.gen_n_relax = gen_n_relax

        self.nudge_n_relax = n_relax if nudge_n_relax == -1 else nudge_n_relax

        self._weight_wrapper = weight_wrapper
        self.input_dim = self._weight_wrapper.input_dim
        self.output_dim = self._weight_wrapper.output_dim
        self.W:torch.ModuleDict = None
        self.reset_W(*args, **kwargs)

        self.W_train_params = {"in":None,"hidden":None,"out":None}

        self.method = method
        self.E = None

        self.state_optimizer = state_optimizer

        if isinstance(out_cost, str):
            out_cost = utils.create_cost(out_cost, beta=out_beta)
        if isinstance(in_cost, str):
            in_cost = utils.create_cost(in_cost, beta=in_beta)

        # self.state = activation_class(
        self.state = ActivationAvl(
            phi_str=phi_str, global_dim=sum(self.dimensions),
            in_cost=in_cost, out_cost=out_cost,
            state_range=state_range,
            dimensions=self.dimensions, batch_size=batch_size,
            dt=self.dt, optimizer_str=state_optimizer,
            input_dim=self.input_dim, output_dim=self.output_dim,
            input_type=self._weight_wrapper.input_type, optim_params=state_optim_params,
            input_act=input_act, output_act=output_act, e_flag=e_flag)

        self.input_type = self._weight_wrapper.input_type
        self.output_type = self._weight_wrapper.output_type


        self.set_input_target(None)
        self.set_output_target(None)

        self.set_input_beta(in_beta)
        self.clamp_parameters(False)
        self.reset_state(*args, **kwargs)

    def reset_W(self, *args, **kwargs):
        self.W, self.sparse_mask = self._weight_wrapper.reset_weights(*args, **kwargs)
        # print(self.W)

        self.dimensions = self._weight_wrapper.get_dimensions(with_io=True)
        self.global_dim = sum(self.dimensions)

    def get_parameters_for_optimizer(self, lr_list=None, lr=None):
        print(f"lr_list: {lr_list}, lr: {lr}")

        hidden_dimensions = self.dimensions

        W = self.W


        assert lr is not None or lr_list is not None

        if lr is not None and lr_list is None:
            lr_list = [lr] * (1 + int(InType.EXT in self.input_type) + int(OutType.EXT in self.output_type))

        hidden_lr_list = lr_list

        param_groups = []

        if InType.EXT in self.input_type:
            param_groups.append({
                "lr":torch.tensor(lr_list[0], device=config.device),
                "params": W["in"].weight
            })
            if W["in"].bias is not None:
                param_groups.append({
                    "lr":torch.tensor(lr_list[0], device=config.device),
                    "params": W["in"].bias
                })
            hidden_lr_list = hidden_lr_list[1:]
            hidden_dimensions = hidden_dimensions[1:]

        first_hidden_bias_layer_lr = lr_list[0]

        if OutType.EXT in self.output_type:
            param_groups.append({
                "lr":torch.tensor(lr_list[-1], device=config.device),
                "params": W["out"].weight
            })
            if W["out"].bias is not None:
                param_groups.append({
                    "lr":torch.tensor(lr_list[-1], device=config.device),
                    "params": W["out"].bias
                })
            hidden_lr_list = hidden_lr_list[:-1]
            hidden_dimensions = hidden_dimensions[:-1]

        if len(hidden_lr_list) == 1:
            param_groups.append({"lr":hidden_lr_list[0],
                                "params": W["hidden"].weight})

            param_groups.append({"lr":hidden_lr_list[0],
                                "params": W["hidden"].bias})

        else:
            raise NotImplementedError("Provided hidden weight matrix lr_list: " + str(hidden_lr_list) + " - Block matrix learning rate -based optimization isn't functionnal yet")
            hidden_w_lrs, hidden_b_lrs = make_hidden_lr_matrices(hidden_dimensions=hidden_dimensions, hidden_lrs=hidden_lr_list,
                                                                first_bias_layer_lr=first_hidden_bias_layer_lr)

            param_groups.append({"lr":hidden_w_lrs,
                                "params": W["hidden"].weight})

            param_groups.append({"lr":hidden_b_lrs,
                                "params": W["hidden"].bias})

        print("optimizer summary: ", {f"group n°{i}":f"param shape - {dict_['params'].shape}; lr - {dict_['lr']}" for i, dict_ in enumerate(param_groups)})

        return param_groups

    def named_parameters(self, prefix = "", recurse = True, remove_duplicate = True):
        return self.W.named_parameters(prefix, recurse, remove_duplicate)

    def parameters(self, recurse = True):
        return self.W.parameters(recurse)

    def named_static_parameters(self):
        """returns weight parameters"""
        for name, param in self.W.named_parameters():
            yield name, param

    def static_parameters(self):
        """returns weight parameters"""
        for _, param in self.named_static_parameters():
            yield param

    def named_trainable_parameters(self):
        """Only return weight parameters that require gradients"""
        for name, param in self.named_static_parameters():
            if param.requires_grad:
                yield name, param

    def trainable_parameters(self):
        """Only return weight parameters that require gradients"""
        for _, param in self.named_trainable_parameters():
            yield param

    def clamp_parameters(self, clamp:bool=True):
        for param in self.static_parameters():
            param.requires_grad_(not clamp)
        if (w_init.InType.SOFT in self.input_type):
            self.W['in'].requires_grad_(False)

    def get_state(self, flag:str="full", state=None):
        return self.state.get_state(flag, state=state)

    def get_activated_state(self, flag:str="full", state=None):
        return self.state.get_activated_state(flag, state=state)

    def update_energy(self, W=None, update=False, e_flag:EnergyElem=None):
        """Updates value of E (size: (batch_size,)) based on current state and weights."""
        if W is None:
            W = self.W
        # Clear previous gradients
        self.zero_grad()
        if update:
            self.state.update_energy(W, e_flag=e_flag)
        self.E = self.state.batch_E

    def get_E(self, training=False, update=False, batched=True, return_components=False, e_flag:EnergyElem=None):
        """Returns value of E (size: (batch_size,)) based on current state and weights."""
        if update:
            W = self.W
        else:
            W = None
        return self.state.get_E(W=W, training=training, update=update, batched=batched,
                                return_components=return_components, e_flag=e_flag)

    def energy(self, state:torch.Tensor|None=None, e_flag:EnergyElem|None=None):
        """Evaluate fresh, graph-connected per-example energies without changing caches.

        An explicit state supports state Hessian/vector products and mixed weight
        derivatives without differentiating through the relaxation trajectory.
        """
        return self.state(self.W, state=state, e_flag=e_flag)

    def get_state_mask(self):
        """Return the full clamp mask; NaN coordinates are free to relax."""
        return self.state.get_state_mask()

    def prepare_batch(self, x_batch, y_batch):

        x_batch = x_batch.view(-1, self.input_dim)

        if y_batch is not None:
            if len(y_batch.shape) == 1:
                y_batch = torch.nn.functional.one_hot(y_batch, num_classes=self.output_dim)
            y_batch = y_batch.to(device=config.device, dtype=next(self.static_parameters()).dtype)

        return x_batch.to(config.device), y_batch

    #%% setters
    def set_output_target(self, target):
        self.state.set_output_target(target)

    def set_C_target(self, target):
        self.set_output_target(target)

    def set_output_beta(self, beta):
        self.state.set_output_beta(beta)

    def set_input_target(self, target):
        self.state.set_input_target(target)

    def set_input_beta(self, beta=None):
        self.state.set_input_beta(beta)

    def set_C_beta(self, beta):
        self.set_output_beta(beta)
        self.set_input_beta(beta)

    def set_input(self, input:torch.Tensor|None, is_input:bool=True, clamp:str="hard"):
        self.state.set_input(input, is_input=is_input, clamp=clamp)

    def set_output(self, output:torch.Tensor|None, clamp:str="hard"):
        self.state.set_output(output, clamp=clamp)

    def clamp_input(self, input:torch.Tensor, is_input:bool=True):
        self.state.clamp_input(input, is_input=is_input)
        # self.state.clamp_values(input_vec, 0)

    def set_dt(self, dt):
        self.dt = dt
        self.dynamics["dt"] = dt
        self.state.dt = dt
        if self.state.optimizer is not None:
            for param_group in self.state.optimizer.param_groups:
                param_group['lr'] = dt/self.tau

    def set_n_relax(self, n_relax):
        self.n_relax = n_relax
        self.dynamics["n_relax"] = n_relax

    def set_tol(self, tol):
        self.tol = tol
        self.dynamics["tol"] = tol

    def set_tau(self, tau):
        self.tau = tau
        self.dynamics["tau"] = tau
        self.state.tau = tau
        if self.state.optimizer is not None:
            for param_group in self.state.optimizer.param_groups:
                param_group['lr'] = self.dt/tau

    def set_batch_size(self, batch_size):
        self.state.set_batch_size(batch_size)

    def reset_input_state(self, input:torch.Tensor, state_range:tuple[float,float]|None=None, freeze:bool=False):
        self.state.reset_input_state(input=input,  state_range=state_range, freeze=freeze)

    def set_state(self, state:torch.Tensor, state_range:tuple[float,float]|None=None, freeze:bool=False, force:bool=False):
        self.state.reset_state(state, state_range=state_range, freeze=freeze, force=force)

    def reset_state(self, state_range:tuple[float, float]|None=None, freeze:bool=False, force:bool=False, *args, **kwargs):
        self.state.reset_state(state_range=state_range, freeze=freeze, force=force)

    #%% getters

    def get_input(self):
        return self.state.input

    def get_state_range(self):
        return self.state.state_range

    def get_input_dim(self):
        return self._weight_wrapper.input_dim

    def get_output_dim(self):
        return self._weight_wrapper.output_dim

    def get_output_beta(self):
        return self.state.out_cost.beta

    def get_in_beta(self):
        return self.state.in_cost.beta

    def get_batch_size(self):
        return self.state.batch_size

    def get_weight_number(self):
        """
        Returns the number of weights (params) in the model
        """
        return self._weight_wrapper.get_param_number()

    def update_state_grad_mask(self, mask):
        self.state.update_state_grad_mask(mask)

    def get_trainable_weight_number(self):
        """
        Returns the number of weights (params) in the model
        """
        weight_nb = torch.count_nonzero(self.sparse_mask)/2 + self.W['hidden'].bias.numel() # Count non-zero elements in the sparse mask
        if not ((w_init.InType.NONE in self.input_type) or (w_init.InType.SOFT in self.input_type)):
            weight_nb += self.W['in'].weight.numel() + self.W['in'].bias.numel()
        return weight_nb.item()

    def get_output_state(self):
        return self.state.get_output_state()

    def get_input_state(self):
        return self.state.get_input_state()

    def get_state_grad(self):
        return self.state.state_grad

    def get_input_mask(self):
        return self.state.get_input_mask()

    def get_true_hidden_dims(self):
        hidden_dims = self.dimensions
        if InType.INT in self.input_type or InType.EXT in self.input_type:
            hidden_dims = hidden_dims[1:]
        if OutType.INT in self.output_type or OutType.EXT in self.output_type:
            hidden_dims = hidden_dims[:-1]
        return hidden_dims

    def get_input_weights(self):
        W = self.W
        input_dim, hidden_dims = self.get_input_dim(), self.get_true_hidden_dims()

        in_W = None
        if InType.EXT in self.input_type:
            in_W = W["in"].weight
        elif InType.INT in self.input_type:
            input_offset = input_dim
            if InType.FULL in self.input_type:
                in_W = W["hidden"].weight[:input_dim, input_dim:input_dim+sum(hidden_dims)]
            elif InType.FIRST in self.input_type:
                in_W = W["hidden"].weight[:input_dim, input_dim:input_dim+hidden_dims[0]]
            else:
                raise ValueError(f"Unknown input type: {self.input_type}")
        elif InType.NONE in self.input_type:
            in_W = None
        else:
            raise ValueError(f"Unknown input type: {self.input_type}")

        return in_W

    def get_hidden_weights(self):
        hidden_W = self.W["hidden"].weight
        input_dim, output_dim = self.get_input_dim(), self.get_output_dim()

        if InType.INT in self.input_type:
            hidden_W = hidden_W[input_dim:, input_dim:]

        if OutType.INT in self.output_type:
            hidden_W = hidden_W[:-output_dim, :-output_dim]

        return hidden_W

    def get_hidden_weight_mask(self):
        hidden_sparse_mask = self.sparse_mask
        input_dim, output_dim = self.get_input_dim(), self.get_output_dim()

        if InType.INT in self.input_type:
            hidden_sparse_mask = hidden_sparse_mask[input_dim:, input_dim:]

        if OutType.INT in self.output_type:
            hidden_sparse_mask = hidden_sparse_mask[:-output_dim, :-output_dim]

        return hidden_sparse_mask

    def get_output_weights(self):
        W = self.W
        input_offset, output_dim, hidden_dims = self.get_input_dim(), self.get_output_dim(), self.get_true_hidden_dims()

        if InType.INT in self.input_type:
            input_offset = self.get_input_dim()
        else:
            input_offset = 0

        if OutType.EXT in self.output_type:
            out_W = W["out"].weight
        elif OutType.INT in self.output_type:
            if OutType.FULL in self.output_type:
                out_W = W["hidden"].weight[-output_dim:, input_offset:-output_dim]
            elif OutType.LAST in self.output_type:
                out_W = W["hidden"].weight[-output_dim:, input_offset+sum(hidden_dims[:-1]):-output_dim]
            else:
                raise ValueError(f"Unknown output type: {self.output_type}")
        elif OutType.NONE in self.output_type:
            out_W = None
        else:
            raise ValueError(f"Unknown output type: {self.output_type}")
        return out_W

    def get_full_flat_weights(self):
        W = self.W

        full_flat_weights = W["hidden"].weight.detach().flatten()[self.sparse_mask.flatten()==1]

        if InType.EXT in self.input_type:
            in_weights = W["in"].weight.detach().flatten()
            full_flat_weights = torch.cat([in_weights, full_flat_weights], dim=0)

        if OutType.EXT in self.output_type:
            out_weights = W["out"].weight.detach().flatten()
            full_flat_weights = torch.cat([full_flat_weights, out_weights], dim=0)

        return full_flat_weights

    def get_full_square_mat_weights(self):
        """
        Returns the squared weights of the model, including input and output weights if applicable.
        Input and output weights are added so the full weight tensor acts like an adjacency matrix for the model's state.
        """

        if self.W["in"] is not None:
            in_w = self.W["in"].weight
            in_in_dim = in_w.shape[0]
            in_out_dim = in_w.shape[1]
        else:
            in_w = torch.zeros((0,0))
            in_in_dim = 0
            in_out_dim = 0

        if self.W["out"] is not None:
            out_w = self.W["out"].weight
            out_in_dim = out_w.shape[0]
            out_out_dim = out_w.shape[1]
        else:
            out_w = torch.zeros((0,0))
            out_in_dim = 0
            out_out_dim = 0

        hidden_w = self.W["hidden"].weight
        hidden_dim = hidden_w.shape[0]

        big_W = torch.zeros((in_in_dim + hidden_dim + out_out_dim, in_in_dim + hidden_dim + out_out_dim))

        big_W[:in_in_dim, in_in_dim:in_in_dim+in_out_dim] = in_w

        big_W[in_in_dim:in_in_dim+hidden_dim, in_in_dim:in_in_dim+hidden_dim] = hidden_w

        big_W[-(out_in_dim+out_out_dim):-out_out_dim, big_W.shape[0]-out_out_dim:] = out_w

        big_W = big_W.triu() + big_W.triu().T

        return big_W

    def get_input_bias(self):
        W = self.W
        input_dim = self.get_input_dim()

        if InType.EXT in self.input_type:
            in_b = W["in"].bias
        elif InType.INT in self.input_type:
            hidden_b = W["hidden"].bias
            in_b = None if hidden_b is None else hidden_b[:input_dim]
        else:
            in_b = None
        return in_b

    def get_hidden_bias(self):
        hidden_b = self.W["hidden"].bias
        if hidden_b is None:
            return None

        input_dim, output_dim = self.get_input_dim(), self.get_output_dim()
        start = input_dim if InType.INT in self.input_type else 0
        end = -output_dim if OutType.INT in self.output_type else None
        return hidden_b[start:end]

    def get_output_bias(self):
        W = self.W
        output_dim = self.get_output_dim()

        if OutType.EXT in self.output_type:
            out_b = W["out"].bias
        elif OutType.INT in self.output_type:
            hidden_b = W["hidden"].bias
            out_b = None if hidden_b is None else hidden_b[-output_dim:]
        else:
            out_b = None
        return out_b

    def get_full_flat_biases(self):
        parts = []
        if InType.EXT in self.input_type:
            parts.append(self.W["in"].bias)
        parts.append(self.get_hidden_bias())
        if OutType.EXT in self.output_type:
            parts.append(self.W["out"].bias)

        parts = [p.detach().flatten() for p in parts if p is not None]
        return torch.cat(parts, dim=0) if parts else None

    def get_nb_clamped_input(self):
        return self.state.get_nb_clamped_input()

    def get_nb_free_input(self):
        return self.state.get_nb_free_input()

    def u_step(self, dt, tau, use_optimizer=False, return_grad=False,
                e_flag:EnergyElem=None, verbose=0,
                langevin:bool=False, noise_sigma:float=0.1):

        return self.state.u_step(self.W, dt=dt, tau=tau, use_optimizer=use_optimizer,
                    return_grad=return_grad, verbose=verbose, e_flag=e_flag,
                    langevin=langevin, noise_sigma=noise_sigma)

    def u_relax(self, dt=None, n_relax=None, tol=None, tau=None, record_E=None, record_du=None, verbose=0, use_optimizer=False,
                e_flag:EnergyElem=None, langevin:bool=False, noise_sigma:float=0.1):
        """
        Relax the neural state variables until a fixed point is obtained.
        """
        dt = self.dt if dt is None else dt
        n_relax = self.n_relax if n_relax is None else n_relax
        tol = self.tol if tol is None else tol
        tau = self.tau if tau is None else tau

        verbose=0
        self.update_energy(update=True)
        E_init, input_E, in_cost_E, reg_E, inter_E, out_cost_E = self.get_E(return_components=True, batched=True)
        E_prev = E_init

        if record_E == "full":
            E_list = [E_init.detach()]
        elif record_E == "free":
            E_list = [(E_init + input_E).detach()]


        self.relax_time = 0
        du_norm = 10000

        du_list = []

        # print("n_relax: ", n_relax)
        for i in range(n_relax):
            # Perform relaxation step
            du_norm = self.u_step(dt, tau, use_optimizer=False, e_flag=e_flag, verbose=verbose,
                                 langevin=langevin, noise_sigma=noise_sigma)

            # print("Relax step {}: input_vec[:2,:10] = {}".format(i, self.get_input_state()[:2,:10]))

            if verbose > 1 and i % max(n_relax // 10, 1) == 0:
                print(f"du_norm at {i}:{du_norm}")

            if i == n_relax - 1 and verbose > 0:
                print(f"du_norm at {i}:{du_norm}")

            # record energy
            E_prev, input_E, in_cost_E, reg_E, inter_E, out_cost_E = self.get_E(return_components=True, batched=True)

            if record_E == "full":
                E_list.append(E_prev.detach())
            elif record_E == "free":
                E_list.append((E_prev + input_E).detach())

            du_list.append(du_norm)

            # Check tolerance
            self.relax_time +=1
            if du_norm < tol:
                if verbose > 1:
                    print(f"tolerance of {tol} exceeded with du_norm:{du_norm}")
                break

        self.du_norm = du_norm

        if verbose > 0:
            print(f"end relax du_norm:{du_norm}")

        if record_du and record_E:
            return torch.sum(E_prev - E_init), E_list, du_list

        if record_du is not None:
            return torch.sum(E_prev - E_init), du_list

        if record_E is not None:
            return torch.sum(E_prev - E_init), E_list
        return torch.sum(E_prev - E_init)

    def forward(self, x:torch.Tensor|None=None, *args, **kwargs):

        self.state.unfreeze_state()

        if x is not None: # else keep whichever input was set before, avoids reseting state between EP phases
            if len(x.shape) > 2:
                x = x.view(-1, self.state.input_dim)

            self.set_input(x)

        self.start_input = self.get_input_state().detach().clone()

        # Get dynamics parameters
        if ("dynamics" in kwargs) and (kwargs["dynamics"] is not None):
            dynamics = {**self.dynamics, **kwargs.pop("dynamics")}
        else: dynamics = self.dynamics

        kwargs["verbose"] = kwargs.get("verbose", 0)

        # Relax to equilibrium
        dE = self.u_relax(**dynamics, **kwargs)

        output = self.get_output_state().detach().clone()
        self.end_input = self.get_input_state().detach().clone()
        if "dE" in args:
            return output, dE
        return output

    def predict(self, x, task_labels=None, *args, **kwargs):
        # Reset state for new batch
        self.reset_state()
        output = self(x, *args, **kwargs)
        output = torch.max(output, dim=1).indices.type(torch.float)
        return output

    def adapt(self, x=None, y=None, task_labels=None, *args, **kwargs):
        # If you want to use online adaptation, implement this
        # For now, just pass
        raise NotImplementedError("Adaptation not implemented for Hopfield Wrapper.")

    def w_get_gradients(self, loss=None, *, parameters=None, allow_unused=False, symmetrize="upper"):
        """Differentiate a scalar and apply the model's weight constraints.

        Defaults retain EP's upper-triangle mirroring. Explicit parameters select
        the derivative scope/order and must be enabled when constructing loss.
        With allow_unused=True, unused parameters (or a constant loss) yield zero.
        symmetrize='average' is the orthogonal symmetric-matrix projection used
        for implicit differentiation, including asymmetric input-block derivatives.
        """
        if symmetrize not in ("upper", "average"):
            raise ValueError("symmetrize must be 'upper' or 'average'")
        self.zero_grad()
        if parameters is None:
            self.clamp_parameters(False)
            params = tuple(self.trainable_parameters())
        else:
            params = tuple(parameters)
        if not params or not {id(param) for param in params}.issubset({id(param) for param in self.static_parameters()}):
            raise ValueError("parameters must be a nonempty subset of the model's weights")
        hidden_weight = dict(self.named_static_parameters()).get("hidden.weight")
        try:
            if loss is None:
                self.update_energy(update=True)
                if not isinstance(self.E, torch.Tensor):
                    raise RuntimeError("The energy cache must be populated before computing weight gradients")
                loss = torch.mean(self.E)

            if allow_unused and not loss.requires_grad:
                w_grads = (None,) * len(params)
            else:
                w_grads = torch.autograd.grad(loss, params, retain_graph=False, allow_unused=allow_unused)
            w_grads = [torch.zeros_like(param) if grad is None else grad for param, grad in zip(params, w_grads)]
            with torch.no_grad():
                for index, param in enumerate(params):
                    if param is hidden_weight:
                        gradient = w_grads[index]
                        if symmetrize == "upper":
                            w_grads[index] = w_init.mirror_weights(gradient * self.sparse_mask, diag=False, side="upper")
                        else:
                            w_grads[index] = self.sparse_mask * (gradient + gradient.T) * 0.5
            return tuple(w_grads)
        finally:
            self.clamp_parameters(True)

    def w_get_gradients_dict(self, loss=None):
        """Compute gradients with respect to weights and return as a dictionary."""
        self.zero_grad()
        self.clamp_parameters(False)

        if loss is None:
            self.update_energy(update=True)
            loss = torch.mean(self.E)

        w_grads = torch.autograd.grad(loss, self.trainable_parameters(), retain_graph=False)


        # Unzip names and params, use names only to locate hidden.weight index
        w_grad_dict = {name: w_grads[idx] for idx, (name, _) in enumerate(self.named_trainable_parameters())}

        self.clamp_parameters(True)
        return w_grad_dict

    def get_avg_std_gradient_dict(self):
        """
        Compute gradients input, hidden and output weight gradient average and return as a dictionary.
        Assumes gradients have already been computed and stored in parameters.
        """

        w_idx_dict = self._weight_wrapper.get_hidden_indice_dict()

        avg_grad_dict = {"input": {"weight":{"avg":None, "std":None}, "bias":{"avg":None, "std":None}},
                      "hidden": {"weight":{"avg":None, "std":None}, "bias":{"avg":None, "std":None}},
                      "output": {"weight":{"avg":None, "std":None}, "bias":{"avg":None, "std":None}}}

        if (InType.EXT in self.input_type):
            W_in_grads = self.W['in'].weight.grad
            b_in_grads = self.W['in'].bias.grad
        elif InType.INT in self.input_type:
            input_in = w_idx_dict['input']["in"]
            input_out = w_idx_dict['input']["out"]
            input_bias = w_idx_dict['input']["bias"]

            W_in_grads = self.W['hidden'].weight.grad[input_in["start"]:input_in["start"]+input_in["dim"],
                                                  input_out["start"]:input_out["start"]+input_out["dim"]]

            b_in_grads = self.W['hidden'].bias.grad[input_bias["start"]:input_bias["start"]+input_bias["dim"]]

        if (InType.EXT in self.input_type) or (InType.INT in self.input_type):
            avg_grad_dict["input"]["weight"]["avg"] = torch.mean(torch.abs(W_in_grads)).item()
            avg_grad_dict["input"]["weight"]["std"] = torch.std(torch.abs(W_in_grads)).item()
            avg_grad_dict["input"]["bias"]["avg"] = torch.mean(torch.abs(b_in_grads)).item()
            avg_grad_dict["input"]["bias"]["std"] = torch.std(torch.abs(b_in_grads)).item()

        if (OutType.EXT in self.output_type):
            W_out_grads = self.W['out'].weight.grad
            b_out_grads = self.W['out'].bias.grad

        elif OutType.INT in self.output_type:
            output_in = w_idx_dict['output']["in"]
            output_out = w_idx_dict['output']["out"]
            output_bias = w_idx_dict['output']["bias"]

            W_out_grads = self.W['hidden'].weight.grad[output_in["start"]:output_in["start"]+output_in["dim"],
                                                  output_out["start"]:output_out["start"]+output_out["dim"]]

            b_out_grads = self.W['hidden'].bias.grad[output_bias["start"]:output_bias["start"]+output_bias["dim"]]

        if (InType.EXT in self.input_type) or (InType.INT in self.input_type):
            avg_grad_dict["output"]["weight"]["avg"] = torch.mean(torch.abs(W_out_grads)).item()
            avg_grad_dict["output"]["weight"]["std"] = torch.std(torch.abs(W_out_grads)).item()
            avg_grad_dict["output"]["bias"]["avg"] = torch.mean(torch.abs(b_out_grads)).item()
            avg_grad_dict["output"]["bias"]["std"] = torch.std(torch.abs(b_out_grads)).item()



        hidden_in = w_idx_dict['hidden']["in"]
        hidden_out = w_idx_dict['hidden']["out"]
        hidden_bias = w_idx_dict['hidden']["bias"]

        b_hidden_grads = self.W['hidden'].bias.grad[hidden_bias["start"]:hidden_bias["start"]+hidden_bias["dim"]]
        avg_grad_dict["hidden"]["bias"]["avg"] = torch.mean(torch.abs(b_hidden_grads)).item()
        avg_grad_dict["hidden"]["bias"]["std"] = torch.std(torch.abs(b_hidden_grads)).item()

        nb_hidden_params = self.sparse_mask[hidden_in["start"]:hidden_in["start"]+hidden_in["dim"],
                                  hidden_out["start"]:hidden_out["start"]+hidden_out["dim"]].count_nonzero()

        W_hidden_grads = self.W['hidden'].weight.grad[hidden_in["start"]:hidden_in["start"]+hidden_in["dim"],
                                              hidden_out["start"]:hidden_out["start"]+hidden_out["dim"]]

        mean_w_hidden_grads = torch.sum(torch.abs(W_hidden_grads))/(2*nb_hidden_params)

        avg_grad_dict["hidden"]["weight"]["avg"] = mean_w_hidden_grads.item()
        avg_grad_dict["hidden"]["weight"]["std"] = torch.sqrt(torch.sum((torch.abs(W_hidden_grads)-mean_w_hidden_grads)**2)/(2*nb_hidden_params-2)).item()

        return avg_grad_dict

    def update_gradients(self, w_grad):
        """Update gradients for weights."""
        self.zero_grad()
        self.clamp_parameters(False)
        # Apply gradients to weights
        for p, w_g in zip(self.trainable_parameters(), w_grad):
            p.grad = w_g
        self.clamp_parameters(True)

    def w_optimize(self, w_grad, w_optimizer:torch.optim.Optimizer, log_grad=False):
        """Update weights using gradients."""

        w_optimizer.zero_grad()
        self.update_gradients(w_grad)
        w_optimizer.step()


    def get_actual_weights(self):
        """
        Returns the actual weights of the model, excluding the sparse mask.
        """
        weight_list = []
        for i in range(self.W['in'].weight.shape[0]):
            for j in range(self.W['in'].weight.shape[1]):
                if self.sparse_mask[i, j] != 0:
                    weight_list.append(self.W['in'].weight[i, j].item())

        return weight_list


    def zero_grad(self):
        """Zero gradients for all parameters."""
        super().zero_grad()
        self.state.zero_grad()

    def to_dict(self, data=None):
        if data is None:
            data = {}
        data["input_dim"] = self.input_dim
        data["output_dim"] = self.output_dim
        data["dt"] = self.dt
        data["tau"] = self.tau
        data["n_relax"] = self.n_relax
        data["tol"] = self.tol
        data["method"] = self.method
        data["input_type"] = str(self.input_type).split(".")[1].split("|")
        data["output_type"] = str(self.output_type).split(".")[1].split("|")
        data["dimensions"] = self.dimensions
        data["state_optimizer"] = self.state_optimizer
        data["batch_size"] = self.state.batch_size

        data["langevin_noise"] = self.langevin_noise

        data["gen_chain_len"] = self.gen_chain_len
        data["gen_relax_tol"] = self.gen_relax_tol
        data["gen_n_relax"] = self.gen_n_relax

        data["nudge_n_relax"] = self.nudge_n_relax

        data["in_cost"] = self.state.in_cost.to_dict()
        data["out_cost"] = self.state.out_cost.to_dict()

        data["phi_str"] = self.state.phi_str
        data["e_flag"] = self.state.e_flag.to_names()
        data["state_range"] = self.state.state_range
        data["input_act"] = self.state.input_act
        data["output_act"] = self.state.output_act

        # data["in_beta"] = self.state.in_cost.beta
        # data["out_beta"] = self.state.out_cost.beta

        data["weight_wrapper"] = self._weight_wrapper.to_dict()
        return data

    @classmethod
    def from_dict(cls, data, check=False):

        if "out_cost" in data:
            data["out_cost"] = utils.create_cost(**data["out_cost"])
        elif "cost" in data:
            data["out_cost"] = utils.create_cost(**data["cost"])
        elif "c_energy" in data:
            data["out_cost"] = utils.create_cost(**data["c_energy"])
        else:
            raise ValueError("No out_cost or cost found in data dictionary.")

        if "in_cost" in data:
            data["in_cost"] = utils.create_cost(**data["in_cost"])
        else:
            data["in_cost"] = utils.create_cost("squared_error", beta=data["out_cost"].beta)


        data["in_beta"] = data["in_cost"].beta
        data["out_beta"] = data["out_cost"].beta

        if "e_flag" in data:
            data["e_flag"] = EnergyElem.from_names(data["e_flag"])
        else:
            data["e_flag"] = EnergyElem.NEWFULL

        data["weight_wrapper"]["device"] = config.device

        # print("/!\/!\Warning/!\/!\ : weight_wrapper is loaded from dict, CarvedSparseMatWeights is used as default class for  weight_wrapper")
        data["weight_wrapper"] = CarvedSparseMatWeights.from_dict(data["weight_wrapper"], check=check)

        return cls(**data)

    def save_model(self, path="", save_folder_name="", date=True):

        if path=="":
            path=os.getcwd()
        if save_folder_name=="":
            save_folder_name = "model_save"
        else:
            save_folder_name = save_folder_name

        if date:
            save_folder_name = save_folder_name + "_" + datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

        save_folder_path = os.path.join(path, save_folder_name)
        if not os.path.exists(save_folder_path):
            os.mkdir(save_folder_path)

        config_dict = self.to_dict()

        with open(os.path.join(save_folder_path, 'config.json'), 'w') as json_file:
            json.dump(config_dict, json_file, indent=4)

        torch.save(self.W.state_dict(), os.path.join(save_folder_path,"W.pth"))
        torch.save(self.sparse_mask, os.path.join(save_folder_path,"sparse_mask.pt"))

        torch.save(self.state.state.clone().detach(), os.path.join(save_folder_path, 'state.pt'))
        self.state.state.requires_grad_(True)

        return save_folder_path

    @classmethod
    def load_model(cls, save_folder_path, old_hp_dict=False, load_state=False):
        # needs to already have right optimization algo and right non-linearity function
        with open(os.path.join(save_folder_path, 'config.json'), 'r') as json_file:
            # print("content of config.json: ", json_file)
            obj = cls.from_dict(json.load(json_file))

        obj.W.load_state_dict(torch.load(os.path.join(save_folder_path, "W.pth")))

        # check if source folder contains sparse_mask.pt
        if os.path.exists(os.path.join(save_folder_path, "sparse_mask.pt")):
            obj.sparse_mask = torch.load(os.path.join(save_folder_path, "sparse_mask.pt"))
        else:
            print("******************************************************\n"+
                  "Warning: sparse_mask.pt not found in source folder\n"+
                  "******************************************************")

        if load_state:
            state = torch.load(os.path.join(save_folder_path, 'state.pt'))
            obj.state.reset_state(state)
        else:
            obj.reset_state()
        return obj

    def generate(self, batch_size=None, condition=None):
        """
        Lets the generator sample random samples.
        Output is either a single sample or, if provided,
        a batch of samples of size "batch_size"

        :param batch_size: Number of samples to generate
        :param condition: Possible condition for a conditional generator
                          (e.g. a class label)
        """

        # Calculate number of relaxations needed to reach batch_size with gen_chain_len samples taken per relaxation
        nb_relaxations = (batch_size // self.gen_chain_len) + 1

        output_clamp = ["soft", "hard"][1]

        if condition is not None:
            raise NotImplementedError("Conditional generation not implemented yet.")

        # input_vec = torch.full((batch_size, self.model.get_input_dim()), float('nan'), device=config.device)
        input_vec = torch.full((nb_relaxations, self.get_input_dim()), float("nan"), device=config.device)

        _, _, gen_data, gen_outputs, gen_preds, _, _ = gen_ps(
            self,
            state_range=self.state.state_range,
            input_vec=input_vec,
            e_flag=EnergyElem.NEWFULL,
            output_target=None,
            output_clamp=output_clamp,
            verbose=0,
            langevin=self.langevin_noise > 0,
            noise_sigma=self.langevin_noise,
            return_history=False,
            nb_save_per_run=self.gen_chain_len,
            tol=self.gen_relax_tol if self.gen_relax_tol > 0 else None,
            n_relax=self.gen_n_relax,
        )

        self.gen_relax_time = self.relax_time


        return gen_data, gen_outputs, gen_preds


    def copy(self):

        config_dict = self.to_dict()

        copied_W = copy.deepcopy(self.W)
        copied_sparse_mask = copy.deepcopy(self.sparse_mask)
        copied_state = self.state.state.data.clone().detach()


        copied = self.__class__.from_dict(config_dict)

        copied.W = copied_W
        copied.sparse_mask = copied_sparse_mask
        copied.state.state = torch.nn.parameter.Parameter(copied_state, requires_grad=True)
        return copied


    def __str__(self):
        return "Hopfield Model with Sparse Weight Matrix:\nWeight Architecture: {}\nState Object: {}\
            \nmax relax steps: {}; and for nudge phase: {}; relax tolerance: {}; state_optimizer: {}"\
            .format(self._weight_wrapper, self.state, self.n_relax, self.nudge_n_relax, self.tol, self.state_optimizer)

    def __repr__(self):
        return self.__str__()

    # def __deepcopy__(self, memo):
    #     copied = super().__deepcopy__(memo)
    #
    #     copied.extra_tensor = copy.deepcopy(self.extra_tensor, memo)
    #     return copied



#%% Main

def load_default_config(energy_type, archi):
    """
    Load default parameter configuration from file.

    Args:
        tasks: String with the energy name

    Returns:
        Dictionary of default parameters for the given energy
    """
    if energy_type == "restr_hopfield":
        default_config = "etc/hopfield_ep_resize.json"
        if archi == "layered_dense":
            default_config = "etc/hopfield_ep_resize.json"
        elif archi == "fully_connected":
            default_config = "etc/hopfield_ep_resize.json"
        elif archi == "fully_connected_free_nodes":
            default_config = "etc/hopfield_ep_resize.json"
    elif energy_type == "cond_gaussian":
        default_config = "etc/energy_cond_gaussian.json"
    else:
        raise ValueError("Energy based model \"{}\" not defined.".format(energy_type))

    with open(default_config) as config_json_file:
        cfg = json.load(config_json_file)

    return cfg

def parse_shell_args_sparse_ebms(args):
    parser = config.parse_shell_args_ebms(args, return_parser=True)
    parser.description="Train an energy-based model on MNIST using Equilibrium Propagation with sparse matrices."
    parser.add_argument("--relax_opti", type=str, default="gd", choices=["gd", "sgd", "adam", "adagrad"],
                        help="Relaxation optimizer")
    return vars(parser.parse_args(args))


from lib.config import RunConfig, DatasetConfig, TrainingConfig, ExpCarvedEBMConfig, InputRegenConfig


def clusterize_model(sparse_model:SparseMatHopNetAvl, cluster_sizes,
                           highway_mode = "dense_random", highway_prop=0.2,
                           device="cpu"):

    weights, mask = w_init.init_clustered_weight_mat(cluster_sizes=cluster_sizes, highway_prop=highway_prop,
                                              distrib_type=sparse_model.w_init_type, distrib_var=sparse_model.w_init_var,
                                              device=device, highway_type=highway_mode)

    sparse_model.W['hidden'].weight.data[:weights.shape[0],:weights.shape[1]] = weights

    sparse_model.sparse_mask[:mask.shape[0], :mask.shape[1]] = mask

    return sparse_model, cluster_sizes

from typing import Tuple


def choose_model(run_cfg:RunConfig, data_cfg:DatasetConfig, train_cfg:TrainingConfig, regen_cfg:InputRegenConfig,
                 model_cfg:ExpCarvedEBMConfig, input_dim=784, output_dim=10, device=config.device) -> Tuple[SparseMatHopNetAvl, int]:

    input_type = InType.from_names(model_cfg.in_type)
    output_type = OutType.from_names(model_cfg.out_type)
    self_type = SelfLink.from_names(model_cfg.self_type)
    inter_type = InterLink.from_names(model_cfg.inter_type)

    group_sizes = model_cfg.dimensions
    print("alleged group sizes:", group_sizes)

    weight_init = CarvedSparseMatWeights(group_sizes=group_sizes, archi_type=model_cfg.archi_type,
                                        input_dim=input_dim, output_dim=output_dim,
                                        self_type=self_type, inter_type=inter_type,
                                        self_args=model_cfg.self_args, inter_args=model_cfg.inter_args,
                                        input_type=input_type, output_type=output_type,
                                        w_init_type=model_cfg.w_init_type, w_init_var=model_cfg.w_init_var, w_init_gain=model_cfg.w_init_gain,
                                        in_bias=model_cfg.in_bias, hidden_bias=not model_cfg.no_hidden_bias,
                                        out_bias=not model_cfg.no_out_bias,
                                        device=device)

    nb_params = weight_init.get_param_number()

    if train_cfg.method == "ep":
        in_beta = regen_cfg.in_beta_ratio*train_cfg.beta
        model = SparseMatHopNetAvl(batch_size=data_cfg.batch_size, phi_str=model_cfg.nonlinearity,
                                    out_cost=model_cfg.cost, in_cost=model_cfg.in_cost,
                                    in_beta=in_beta, out_beta=train_cfg.beta, nudge_n_relax=train_cfg.nudge_n_relax,
                                    dt=model_cfg.dt, n_relax=model_cfg.n_relax, tol=model_cfg.relax_tol,
                                    method=train_cfg.method, weight_wrapper=weight_init, state_optimizer=None,
                                    input_dim=input_dim, output_dim=output_dim,
                                    input_act=model_cfg.input_act, output_act=True, state_range=model_cfg.state_range)

    elif train_cfg.method == "implicit_diff":
        model = SparseMatHopNetAvl(batch_size=data_cfg.batch_size, phi_str=model_cfg.nonlinearity,
                                    out_cost=model_cfg.cost, in_cost=model_cfg.in_cost,
                                    dt=model_cfg.dt, n_relax=model_cfg.n_relax, tol=model_cfg.relax_tol,
                                    method=train_cfg.method, weight_wrapper=weight_init, state_optimizer=None,
                                    input_dim=input_dim, output_dim=output_dim,
                                    input_act=model_cfg.input_act, output_act=True, state_range=model_cfg.state_range)

    else:
        raise ValueError(f"Unknown method")


    return model, nb_params


#%% Choose model
def choose_model_from_sizes(run_cfg:RunConfig, data_cfg:DatasetConfig, train_cfg:TrainingConfig,
                 model_cfg:ExpCarvedEBMConfig, regen_cfg:InputRegenConfig, input_dim=784, output_dim=10
                 ) -> tuple[SparseMatHopNetAvl,int]:

    if model_cfg.load_model is not None:
        model = SparseMatHopNetAvl.load_model(model_cfg.load_model)
        nb_params = model._weight_wrapper.get_param_number()
        print(f"Loaded model from {model_cfg.load_model} with {nb_params} parameters")

    else:
        weight_init = w_init.make_sparsemat_model_from_size(full_size=model_cfg.nb_params, hidden_nb=model_cfg.nb_hidden_blocks, archi_type=model_cfg.archi_type,
                                       input_dim=input_dim, output_dim=output_dim, input_type=model_cfg.in_type, output_type=model_cfg.out_type,
                                       self_type=model_cfg.self_type, self_args=model_cfg.self_args, inter_type=model_cfg.inter_type, inter_args=model_cfg.inter_args,
                                       w_init_type=model_cfg.w_init_type, w_init_var=model_cfg.w_init_var, device=config.device)

        nb_params = weight_init.get_param_number()

        in_beta = regen_cfg.in_beta_ratio*train_cfg.beta

        model = SparseMatHopNetAvl(batch_size=data_cfg.batch_size, phi_str=model_cfg.nonlinearity,
                                   out_cost=model_cfg.cost, in_cost=model_cfg.in_cost,
                                   in_beta=in_beta, out_beta=train_cfg.beta,
                                   dt=model_cfg.dt, n_relax=model_cfg.n_relax, tol=model_cfg.relax_tol,
                                    method=train_cfg.method, weight_wrapper=weight_init, state_optimizer=None,
                                    input_dim=input_dim, output_dim=output_dim,
                                    nudge_n_relax=train_cfg.nudge_n_relax)

    return model, nb_params


from lib.flags_dataclass import SelfLink, InterLink, InType, OutType
