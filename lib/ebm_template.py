# MIT License
# Improved Energy-Based Model Implementation for Equilibrium Propagation


import torch

from lib import utils, cost, flags_dataclass


#%% ActivationAvl class

EnergyElem = flags_dataclass.EnergyElem




# %%

#%% Hopfield with Sparse weight matrix
from abc import ABC, abstractmethod
from lib.weights.base_hopfield_w import HopfieldWeights

class IEnergyBasedModel(torch.nn.Module, ABC):
    def __init__(self, phi_str:str|list, dt,
                 out_cost:cost.CEnergy|str, in_cost:cost.CEnergy|str,
                 weight_wrapper:HopfieldWeights,
                 out_beta:float=None, in_beta:float=-1,
                 method="ep", tau=1.0, n_relax=50, nudge_n_relax=-1, tol=1e-5,
                 state_min:float=None, state_max:float=None,
                 *args, **kwargs):
        super(IEnergyBasedModel, self).__init__()

        self.dt = dt
        self.tau = tau
        self.n_relax = n_relax
        self.nudge_n_relax = n_relax if nudge_n_relax == -1 else nudge_n_relax
        self.tol = tol

        self.dynamics = {
            "dt": dt,
            "tau": tau,
            "n_relax": n_relax,
            "tol": tol,
        }

        self.state_min = state_min
        self.state_max = state_max

        self._weight_wrapper = weight_wrapper
        print("Using weight wrapper: ", self._weight_wrapper)
        self.input_dim = self._weight_wrapper.input_dim
        self.output_dim = self._weight_wrapper.output_dim
        self.reset_W(*args, **kwargs)

        self.arch_dict = self._weight_wrapper.arch_dict

        self.method = method
        self.E = None

        if not isinstance(out_cost, (str, type(None))):
            self.out_cost = out_cost
        else:
            self.out_cost = utils.create_cost(out_cost, out_beta)

        if not isinstance(in_cost, (str, type(None))):
            self.in_cost = in_cost
        else:
            self.in_cost = utils.create_cost(in_cost, in_beta)

        # setup state

        # setup input/output costs
        self.set_input_target(None)
        self.set_output_target(None)

        self.clamp_parameters(False)

    @abstractmethod
    def reset_W(self, *args, **kwargs):
        pass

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

    @abstractmethod
    def clamp_parameters(self, clamp:bool=True):
        pass
        # for param in self.static_parameters():
        #     param.requires_grad_(not clamp)

    @abstractmethod
    def get_state(self, flag:str="full"):
        """flag defines which part of the state we're getting"""
        pass

    @abstractmethod
    def energy(self, state:torch.Tensor|None=None, e_flag:EnergyElem|None=None):
        """Return fresh, graph-connected per-example energies without mutating caches."""
        pass

    @abstractmethod
    def update_energy(self, W=None, update=False, e_flag:EnergyElem=EnergyElem.NEWFULL):
        """Updates value of E (size: (batch_size,)) based on current state and weights."""
        pass

    @abstractmethod
    def get_E(self, training=False, update=False, batched=True, return_components=False, e_flag:EnergyElem=EnergyElem.FULL):
        """Returns value of E (size: (batch_size,)) based on current state and weights.

        Args:
            training (bool, optional): wether model is in training mode. Defaults to False.
            update (bool, optional): Whether to update energy before returning it. Defaults to False.
            batched (bool, optional): Whether Energy should be return in a batch or be already aggregated. Defaults to True.
            return_components (bool, optional): Whether to return energy components separately. Defaults to False.
            e_flag (EnergyElem, optional): Which energy components to compute (defaults to all). Defaults to EnergyElem.FULL.
        Raises:
            NotImplementedError: _description_

        Returns:
            torch.Tensor: contains energy values, batched or aggregated.
        """
        pass


    #%% setters
    @abstractmethod
    def set_output_target(self, target):
        pass

    @abstractmethod
    def set_C_target(self, target):
        pass

    @abstractmethod
    def set_output_beta(self, beta):
        pass

    @abstractmethod
    def set_input_target(self, target):
        pass

    @abstractmethod
    def set_input_beta(self, beta=None):
        pass


    def prepare_batch(self, x_batch, y_batch=None):
        """Default flat-input/one-hot preparation; shaped models may override it."""
        if x_batch.ndim > 2:
            x_batch = x_batch.reshape(-1, self.get_input_dim())
        if y_batch is not None:
            if y_batch.ndim == 1:
                y_batch = torch.nn.functional.one_hot(y_batch, num_classes=self.get_output_dim())
            y_batch = y_batch.float()
        return x_batch, y_batch

    def set_input(self, input:torch.Tensor, is_input:bool=True, clamp:str="hard"):
        """Set an input mask. Override to support soft clamping or initialization."""
        if clamp != "hard":
            raise NotImplementedError(f"{type(self).__name__} does not support {clamp!r} clamping")
        self.clamp_input(input, is_input=is_input)

    @abstractmethod
    def clamp_input(self, input:torch.Tensor, is_input:bool=True):
        """ Set network input

        Args:
            input (torch.Tensor): tensor representing the input.
            is_input (bool, optional): Whether input energy must be computed. Defaults to True.

        Raises:
            NotImplementedError: _description_
        """

        pass


    def set_dt(self, dt):
        self.dt = dt
        self.dynamics["dt"] = dt

    def set_n_relax(self, n_relax):
        self.n_relax = n_relax
        self.dynamics["n_relax"] = n_relax

    def set_tol(self, tol):
        self.tol = tol
        self.dynamics["tol"] = tol

    def set_tau(self, tau):
        self.tau = tau
        self.dynamics["tau"] = tau

    @abstractmethod
    def set_batch_size(self, batch_size):
        pass

    @abstractmethod
    def reset_input_state(self, input:torch.Tensor, state_range:tuple[int]=None, freeze:bool=False):
        """Sets free input nodes values to corresponding "input" values.

        Args:
            input (torch.Tensor): New input tensor (for free nodes), if none, is chosen randomly inside "state_range"
            state_range (tuple[int], optional): _description_. Defaults to None.
            freeze (bool, optional): whether the input state should require grad. Defaults to False.
        """
        pass

    @abstractmethod
    def set_state(self, state:torch.Tensor, state_range:tuple[int]=None, freeze:bool=False):
        """sets free state nodes to given state.

        Args:
            state (torch.Tensor): New state tensor (for free nodes), if none, is chosen randomly inside "state_range"
            state_range (tuple[int], optional): _description_. Defaults to None.
            freeze (bool, optional): whether the state should require grad. Defaults to False.
        """
        pass

    @abstractmethod
    def reset_state(self, state_range:tuple[int]=None, freeze:bool=False, *args, **kwargs):
        """sets free state nodes to random state.

        Args:
            state_range (tuple[int], optional): _description_. Defaults to None.
            freeze (bool, optional): _description_. Defaults to False.
        """
        pass

    #%% getters
    @abstractmethod
    def get_input(self):
        pass

    @abstractmethod
    def get_state_range(self):
        pass

    @abstractmethod
    def get_input_dim(self) -> int:
        pass

    @abstractmethod
    def get_output_dim(self) -> int:
        pass

    @abstractmethod
    def get_output_beta(self) -> float:
        pass

    @abstractmethod
    def get_in_beta(self) -> float:
        pass

    @abstractmethod
    def get_batch_size(self):
        pass

    @abstractmethod
    def get_weight_number(self):
        """
        Returns the number of weights (params) in the model
        """
        pass

    @abstractmethod
    def update_state_grad_mask(self, mask):
        pass

    @abstractmethod
    def get_trainable_weight_number(self):
        """
        Returns the number of actually trainable weights (params) in the model
        """
        pass

    @abstractmethod
    def get_output_state(self) -> torch.Tensor:
        pass

    @abstractmethod
    def get_input_state(self) -> torch.Tensor:
        pass

    @abstractmethod
    def get_state_mask(self) -> torch.Tensor:
        """Return the full clamp mask: NaN denotes a free coordinate."""
        pass

    @abstractmethod
    def get_input_mask(self) -> torch.Tensor:
        """Return the input clamp mask: NaN denotes a free coordinate."""
        pass

    def get_nb_free_input(self) -> int:
        return int(torch.isnan(self.get_input_mask()).sum().item())

    @abstractmethod
    def u_step(self, dt, tau,  return_grad=False,
                e_flag:EnergyElem=EnergyElem.NEWFULL, verbose=0,
                langevin:bool=False, noise_sigma:float=0.1):
        """Single state update step following standard euler approximation of gradient descent

        Args:
            dt (float): time step size
            tau (float): time constant
            return_grad (bool, optional): _description_. Defaults to False.
            e_flag (EnergyElem, optional): _description_. Defaults to EnergyElem.NEWFULL.
            verbose (int, optional): _description_. Defaults to 0.
            langevin (bool, optional): whether to add langevin noise. Defaults to False.
            noise_sigma (float, optional): Langevin noise amplitude. Defaults to 0.1.

        Returns:
            float: average state change norm over batch
        """
        pass


    def u_relax(self, dt=None, n_relax=None, tol=None, tau=None, record_E=None, record_du=None, verbose=0, use_optimizer=False,
                e_flag:EnergyElem=EnergyElem.NEWFULL):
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

        if record_E == "full":
            E_list = [E_init.detach()]
        elif record_E == "free":
            E_list = [(E_init + input_E).detach()]

        self.relax_time = 0
        du_norm = 10000

        du_list = []

        for i in range(n_relax):
            # Perform relaxation step
            du_norm = self.u_step(dt, tau, use_optimizer=False, e_flag=e_flag)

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


        if verbose > 0:
            print(f"end relax du_norm:{du_norm}")

        if record_du and record_E:
            return torch.sum(E_prev - E_init), E_list, du_list

        if record_du is not None:
            return torch.sum(E_prev - E_init), du_list

        if record_E is not None:
            return torch.sum(E_prev - E_init), E_list
        return torch.sum(E_prev - E_init)

    def clamp_state(self):
        pass

    def smart_init(self):
        pass

    def forward(self, x:torch.Tensor=None, *args, **kwargs):
        """sets input and relaxes model

        Args:
            x (torch.Tensor, optional): _description_. Defaults to None.

        Returns:
            _type_: _description_
        """


        if x is not None: # else keep whichever input was set before, avoids reseting state between EP phases
            if len(x.shape) > 2:
                x = x.view(-1, self.get_input_dim())

            self.clamp_input(x)

            # self.smart_init()

        self.start_input = self.get_input_state().detach().clone()

        # Get dynamics parameters
        if ("dynamics" in kwargs) and (kwargs["dynamics"] is not None):
            dynamics = {**self.dynamics, **kwargs["dynamics"]}
        else: dynamics = self.dynamics

        verbose = kwargs.get("verbose", 0)

        # Relax to equilibrium
        dE = self.u_relax(**dynamics, verbose=verbose)
        output = self.get_output_state().detach().clone()
        self.end_input = self.get_input_state().detach().clone()

        if "dE" in args:
            return output, dE
        return output


    def predict(self, x, task_labels=None, *args, **kwargs):
        """Performs inference and returns class outputs

        Args:
            x (_type_): _description_
            task_labels (_type_, optional): _description_. Defaults to None.

        Returns:
            _type_: _description_
        """

        # Reset state for new batch
        self.reset_state()
        output = self(x, *args, **kwargs)
        output = torch.max(output, dim=1).indices.type(torch.float)
        return output


    def adapt(self, x=None, y=None, task_labels=None, *args, **kwargs):
        # If you want to use online adaptation, implement this
        # For now, just pass
        raise NotImplementedError("Adaptation not implemented for Hopfield Wrapper.")

    def w_get_gradients(self, loss=None):
        """Compute gradients with respect to weights."""

        self.zero_grad()
        self.clamp_parameters(False)

        if loss is None:
            self.update_energy(update=True)
            loss = torch.mean(self.E)

        # print("Loss for weight gradients: ", loss)

        w_grads = torch.autograd.grad(loss, self.trainable_parameters(), retain_graph=False)
        self.clamp_parameters(True)
        return w_grads

    def w_get_gradients_dict(self, loss=None):
        """Compute gradients with respect to weights and return as a dictionary."""
        self.zero_grad()
        self.clamp_parameters(False)

        if loss is None:
            self.update_energy(update=True)
            loss = torch.mean(self.E)

        w_grads = torch.autograd.grad(loss, self.trainable_parameters(), retain_graph=False)

        # Unzip names and params, use names only to locate hidden.weight index
        w_grad_dict = {name: w_grads[idx] for idx, (name, _) in enumerate(zip(*self.named_trainable_parameters()))}

        self.clamp_parameters(True)
        return w_grad_dict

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


    def zero_grad(self):
        """Zero gradients for all parameters."""
        super().zero_grad()
