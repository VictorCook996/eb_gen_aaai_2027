
from lib.flags_dataclass import EnergyElem
from typing import Optional, Callable, Tuple
import torch
from lib import config
import numpy as np

from lib.data.utils import _one_hot

from lib.sample_selection import NaiveSelector

import time
from copy import deepcopy

from lib.sparse_mat_hopfield_model import SparseMatHopNetAvl
from lib import utils

def record_relaxation(
    model:SparseMatHopNetAvl,
    n_relax: int,
    tol: float,
    dt: Optional[float] = None,
    tau: Optional[float] = None,
    e_flag: EnergyElem = EnergyElem.NEWFULL,
    verbose: int = 0,
    noise_sigma: float = 0.1,
    nb_save_per_run: int = -1,
):
    """
    Generate the energy landscape for given model and input.
    Args:
        model (SparseMatHopNetAvl): The model to use for energy computation.
        e_flag (EnergyElem, optional): Energy components to compute. Defaults to EnergyElem.FULL.
        verbose (int, optional): Verbosity level. Defaults to 0.
        noise_sigma (float, optional): Noise sigma for Langevin dynamics. Defaults to 0.1.
        nb_save_per_run (int, optional): Number of states saved per run, from last to first. Defaults to 1.

    Returns:
        Tuple: Energy matrix dictionary, end state vector, end input state, end output state, initial input, first step input.
    """

    nb_save_per_run = n_relax+1 if nb_save_per_run == -1 else nb_save_per_run

    # Start relaxation
    model.update_energy(update=True, e_flag=e_flag)
    E_init, input_E, in_cost_E, reg_E, inter_E, out_cost_E = model.get_E(return_components=True, batched=True, update=True)

    input_E_list, in_cost_list, reg_E_list, inter_E_list, out_cost_list = (
        [input_E],
        [in_cost_E],
        [reg_E],
        [inter_E],
        [out_cost_E],
    )

    E_list = [E_init]

    state_vec_history = model.get_state().detach().clone().unsqueeze(0)

    u_grad_list = []
    du_norm = np.inf

    for i in range(n_relax):
        # Perform relaxation step
        du_norm = model.u_step(
            dt, tau,
            use_optimizer=False,
            e_flag=e_flag,
            verbose=0,
            langevin=noise_sigma>0.0,
            noise_sigma=noise_sigma
        )

        u_grad_list.append(model.get_state_grad().detach().clone())

        if (verbose > 1 and i % max(n_relax // 4, 1) == 0) or verbose > 2:
            print(f"du_norm:{du_norm}")

        if i == n_relax - 1 and verbose > 0:
            print(f"du_norm at {i}:{du_norm}")

        # Check tolerance
        if du_norm < tol and i > nb_save_per_run:
            if verbose > 1:
                print(f"tolerance exceeded with du_norm:{du_norm}")
            break

        # Update energy and record
        E_prev, input_E, in_cost_E, reg_E, inter_E, out_cost_E = model.get_E(
            update=True, return_components=True, batched=True
        )

        E_list.append(E_prev)
        input_E_list.append(input_E)
        in_cost_list.append(in_cost_E.detach().clone())
        reg_E_list.append(reg_E)
        inter_E_list.append(inter_E)
        out_cost_list.append(out_cost_E)

        state_vec = model.get_state().detach().clone().unsqueeze(0)

        state_vec_history = torch.cat((state_vec_history, state_vec), dim=0)

        state_vec_history = state_vec_history[
            -min(int(nb_save_per_run), len(state_vec_history)) :
        ]

        model.relax_time = i

    E_mat_dict = {
        "full": torch.vstack(E_list).cpu().numpy().T,
        "input": torch.vstack(input_E_list).cpu().numpy().T,
        "input_cost": torch.vstack(in_cost_list).cpu().numpy().T,
        "reg": torch.vstack(reg_E_list).cpu().numpy().T,
        "inter": torch.vstack(inter_E_list).cpu().numpy().T,
        "output_cost": torch.vstack(out_cost_list).cpu().numpy().T,
    }

    return E_mat_dict, state_vec_history, u_grad_list, du_norm


def record_relaxation_wrapper(
    model:SparseMatHopNetAvl,
    n_relax: int,
    tol: float,
    dt: Optional[float] = None,
    tau: Optional[float] = None,
    state_range: Optional[Tuple[int,int]] = None,
    state_dist: str = "normal",
    input_vec: Optional[torch.Tensor] = None,
    state_init: Optional[torch.Tensor] = None,
    input_target: Optional[torch.Tensor] = None,
    input_degradation: Callable = lambda x: x,
    e_flag: EnergyElem = EnergyElem.NEWFULL,
    output_target=None,
    verbose: int = 0,
    noise_sigma: float = 0.1,
    nb_save_per_run: int = -1,
    batch_size: int = 256,
    seed: Optional[int] = None
):
    """
    Generate the energy landscape for given model and input.
    Args:
        model (SparseMatHopNetAvl): The model to use for energy computation.
        state_range (Tuple[int], optional): Range of states to consider. Defaults to None.
        input_vec (torch.Tensor, optional): Input vector. Defaults to None.
        input_target (torch.Tensor, optional): Input target vector. Defaults to None.
        input_degradation (Callable, optional): Function to degrade input. Defaults to identity function.
        e_flag (EnergyElem, optional): Energy components to compute. Defaults to EnergyElem.FULL.
        output_target (torch.Tensor, optional): Output target vector. Defaults to None.
        output_clamp (str, optional): Output clamping method. Defaults to "soft".
        verbose (int, optional): Verbosity level. Defaults to 0.
        langevin (bool, optional): Whether to use Langevin dynamics. Defaults to False.
        noise_sigma (float, optional): Noise sigma for Langevin dynamics. Defaults to 0.1.
        return_history (bool, optional): Whether to return energy history. Defaults to False.
        nb_save_per_run (int, optional): Number of states saved per run, from last to first. Defaults to 1.
        conditional_phase (bool, optional): Whether to obtain real equilibrium outputs associated with an input vector or not. Defaults to false.

    Returns:
        Tuple: Energy matrix dictionary, end state vector, end input state, end output state, initial input, first step input.
    """

    if seed is None:
        seed = time.time()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if input_vec is not None:
        input_vec = input_degradation(input_vec)

    if input_vec is None:
        if input_target is not None:
            new_batch_size = input_target.shape[0]
        elif output_target is not None:
            new_batch_size = output_target.shape[0]
        elif batch_size is not None:
            new_batch_size = batch_size
        else:
            new_batch_size = model.get_batch_size()
        input_vec = torch.full((new_batch_size, model.get_input_dim()), float("nan"), device=config.device)

    model.set_input(input_vec)

    if state_init is not None:
        assert state_init.shape[0] == input_vec.shape[0], f"state_init batch_size {state_init.shape[0]} must have the same batch size as input_vec {input_vec.shape[0]}"
        model.set_state(state=state_init, freeze=False, force=True)
    else:
        model.reset_state(state_range, freeze=False, force=True)

    model.set_input_target(input_target)
    model.set_output_target(output_target)

    initial_state_vec = model.get_state().clone().detach()

    # Start relaxation
    E_mat_dict, state_vec_history, u_grad_list, du_norm = record_relaxation(
        model, n_relax=n_relax, tol=tol, dt=dt, tau=tau,
        e_flag=e_flag, verbose=verbose, noise_sigma=noise_sigma,
        nb_save_per_run=nb_save_per_run,
    )

    end_state_vec = model.get_state().clone().detach()

    return E_mat_dict, end_state_vec, state_vec_history, initial_state_vec, u_grad_list, du_norm


def gen_ps(
    model,
    state_range: Tuple[int] = None,
    input_vec: Optional[torch.Tensor] = None,
    state_init: Optional[torch.Tensor] = None,
    input_target: Optional[torch.Tensor] = None,
    input_degradation: Callable = lambda x: x,
    e_flag: EnergyElem = EnergyElem.NEWFULL,
    output_target=None,
    verbose: int = 0,
    noise_sigma: float = 0.1,
    nb_save_per_run: int = -1,
    nb_gen=None,
    batch_size: int = 256,
    dt: float | None = None,
    n_relax: int | None = None,
    tol: float | None = None,
    tau: float | None = None,
    gen_eq_outputs: bool = False,
    selector: NaiveSelector|None = None,
    selector_args: dict = {},
):
    """
    Generate the energy landscape for given model and input.
    Args:
        model (SparseMatHopNetAvl): The model to use for energy computation.
        state_range (Tuple[int], optional): Range of states to consider. Defaults to None.
        input_vec (torch.Tensor, optional): Input vector. Defaults to None.
        input_target (torch.Tensor, optional): Input target vector. Defaults to None.
        input_degradation (Callable, optional): Function to degrade input. Defaults to identity function.
        e_flag (EnergyElem, optional): Energy components to compute. Defaults to EnergyElem.FULL.
        output_target (torch.Tensor, optional): Output target vector. Defaults to None.
        verbose (int, optional): Verbosity level. Defaults to 0.
        noise_sigma (float, optional): Noise sigma for Langevin dynamics. Defaults to 0.1.
        nb_save_per_run (int, optional): Number of states saved per run, from last to first. Defaults to 1.

    Returns:
        Tuple: Energy matrix dictionary, end state vector, end input state, end output state, initial input, first step input.
    """

    seed = time.time()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    dt = dt if dt is not None else model.dynamics["dt"]
    n_relax = n_relax if n_relax is not None else model.dynamics["n_relax"]
    if n_relax < nb_save_per_run:
        n_relax = nb_save_per_run
    tol = tol if tol is not None else model.dynamics["tol"]
    tau = tau if tau is not None else model.dynamics["tau"]

    E_mat_dict, end_state_vec, state_vec_history, initial_state_vec, u_grad_list, du_norm = record_relaxation_wrapper(
        model, dt=dt, n_relax=n_relax, tol=tol, tau=tau, state_range=state_range,
        input_vec=input_vec, state_init=state_init, input_target=input_target,
        input_degradation=input_degradation, e_flag=e_flag, output_target=output_target,
        verbose=verbose, noise_sigma=noise_sigma, nb_save_per_run=nb_save_per_run,
        batch_size=batch_size, seed=seed)


    input_gen_relax_time = model.relax_time


    input_vec_history = state_vec_history[:, :, :model.input_dim]
    output_vec_history = state_vec_history[:, :, -max(model.get_output_dim(),1):]

    pred_vec_history = model(
        input_vec_history[0],
        dynamics={"dt": dt, "tau": tau, "n_relax": min(50, n_relax), "tol": tol},
        e_flag=e_flag
    ).detach().clone().unsqueeze(0)

    E_batch = model.get_E(update=True, return_components=False, batched=True)

    if selector is None:
        selector = NaiveSelector(class_list=list(range(model.get_output_dim())), final_sample_size=nb_gen)

    output_selector = selector
    pred_selector = deepcopy(selector)

    output_selector.add(input_vec_history[0], output_vec_history[0], E_batch, **selector_args)
    pred_selector.add(input_vec_history[0], pred_vec_history[0], E_batch, **selector_args)

    avg_output_gen_relax_time = 0

    for input_batch, output_batch in zip(input_vec_history[1:], output_vec_history[1:]):
        pred_batch = model(
            input_batch.requires_grad_(True),
            dynamics={"dt": dt, "tau": tau, "n_relax": min(50, n_relax), "tol": tol},
            e_flag=e_flag
        ).detach().clone().unsqueeze(0)

        E_batch = model.get_E(return_components=False, batched=True, update=True)

        output_selector.add(input_batch, output_batch, E_batch.clone(), **selector_args)
        pred_selector.add(input_batch, pred_batch[0], E_batch.clone(), **selector_args)

        avg_output_gen_relax_time += model.relax_time

    avg_output_gen_relax_time = int(avg_output_gen_relax_time / len(input_vec_history))

    model.relax_time = input_gen_relax_time + avg_output_gen_relax_time

    ps_inputs, ps_outputs = output_selector.get()
    ps_inputs_bis, ps_preds = pred_selector.get()

    # if nb_save_per_run == 1:
    # print("end gen_ps: ",ps_outputs)
    return E_mat_dict, end_state_vec, ps_inputs, ps_outputs, ps_inputs_bis, ps_preds, initial_state_vec
