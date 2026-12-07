from lib.logger import Logger
from lib.ep_trainer import EqPropTrainer
from lib.config import *
from lib.flags_dataclass import CLStrat
from lib import config

import torch

from lib.sparse_mat_hopfield_model import choose_model
from lib import data, utils

from lib.feature_extraction import get_feature_extractor
from lib.data import create_avalanche_benchmark

import datetime

from lib.avalanche_custom import (
    TaskBatchAccuracyAndInputErrorPlugin,
    TrainingProgressPlugin,
    EqPropLossPlugin,
    EqPropRelaxTimePlugin,
    ModelSaverPlugin,
)

from lib.avalanche_custom.metrics import (
    GenReplayDiversityIndexPlugin,
    GenReplayClassCertaintiesPlugin,
    GenReplayClassProportionsPlugin

)

from avalanche.training.plugins import EvaluationPlugin
from avalanche.evaluation.metrics import accuracy_metrics

from lib.utils import input_damage_func

from dataclasses import dataclass
import argparse
import json
import os

from lib.logger import Tee
import sys


@dataclass
class LocalConfig(config.IConfig):
    feature_extraction: str | None = None
    gen_in_beta_ratio: float = 0.0
    hard_label_prop: float = 0.0
    prob_label_prop: float = 0.0
    sample_selection: str = "naive"
    save_at: str = "x_times_every_ep"

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser):
        super().add_arguments(parser)
        parser.add_argument(
            "--feature_extraction",
            type=str,
            default=argparse.SUPPRESS,
            choices=[None, "none", "resnet18", "resnet50", "resnet152", "cifar10_vgg13_bn", "cifar10_vgg13_bn_small", "mobilenetv3"],
            help="Which feature extractor to use if any. Choose 'none' for no extraction.",
        )
        parser.add_argument(
            "--gen_in_beta_ratio",
            type=float,
            default=argparse.SUPPRESS,
            help="Input beta ratio between for generation, provide if using an input target during generation."
        )
        parser.add_argument(
            "--hard_label_prop",
            type=float,
            default=argparse.SUPPRESS,
            help="Proportion of pseudo outputs replaced with pseudo-label (argmax of predicted logits)."
        )
        parser.add_argument(
            "--prob_label_prop",
            type=float,
            default=argparse.SUPPRESS,
            help="Proportion of pseudo outputs replaced with pseudo-probabilities (softmax of predicted logits)."
        )
        parser.add_argument(
            "--sample_selection",
            type=str,
            default=argparse.SUPPRESS,
            choices=["class_balanced", "energy_min_cb", "energy_max_cb", "certainty_min_cb", "certainty_max_cb",
                "naive", "energy_min", "energy_max", "certainty_min", "certainty_max"],
            help="Sample selection strategy."
        )

    @classmethod
    def from_json(cls, file_path: str="default_cfg.json", etc=True):
        if "_cfg.json" not in file_path:
            file_path = os.path.join(file_path, "local_cfg.json")
        if etc:
            return super().from_json(os.path.join("etc", "local", file_path))
        else:
            return super().from_json(file_path)


    def process(self):
        super().process()
        assert (self.hard_label_prop==0.0) or (self.prob_label_prop==0.0), \
            "Can't have both hard and probabilistic generated labels (not implemented that way)"

# %% main
def main(
    run_cfg: RunConfig,
    data_cfg: DataStreamConfig,
    model_cfg: ExpCarvedEBMConfig,
    train_cfg: EqPropConfig,
    cl_cfg: ContinualLearnerConfig,
    regen_cfg: InputRegenConfig,
    dist_cfg: SDistConfig,
    local_cfg: LocalConfig,
    logg: Logger = None,
):

    save_folder_name = model_cfg.save_model
    if model_cfg.save_model is not None:

        # save config dicts to json files in the model save folder
        save_configs_folder = os.path.join(save_folder_name, "configs")
        os.makedirs(save_configs_folder, exist_ok=True)

        run_cfg.to_json(os.path.join(save_configs_folder, "run_cfg.json"))
        data_cfg.to_json(os.path.join(save_configs_folder, "data_cfg.json"))
        train_cfg.to_json(os.path.join(save_configs_folder, "train_cfg.json"))
        model_cfg.to_json(os.path.join(save_configs_folder, "model_cfg.json"))
        cl_cfg.to_json(os.path.join(save_configs_folder, "cl_cfg.json"))
        regen_cfg.to_json(os.path.join(save_configs_folder, "regen_cfg.json"))
        dist_cfg.to_json(os.path.join(save_configs_folder, "dist_cfg.json"))
        local_cfg.to_json(os.path.join(save_configs_folder, "local_cfg.json"))

        print(f"Saved config files to {save_configs_folder}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("=============== Ressource info ===============")
    print(f"Trial is running on: {device}")

    print(run_cfg, "\n", data_cfg, "\n", train_cfg, "\n", model_cfg, "\n",
          cl_cfg, "\n", regen_cfg, "\n", dist_cfg, "\n", local_cfg)

    # logg = Logger(mode="wandb" if run_cfg.wandb_log else "none")
    if logg is None:
        logg = Logger(mode=[])

    logg.update_config(
        {
            **run_cfg.for_logger(),
            **data_cfg.for_logger(),
            **train_cfg.for_logger(),
            **model_cfg.for_logger(),
            **cl_cfg.for_logger(),
            **regen_cfg.for_logger(),
            **(dist_cfg.for_logger() if dist_cfg.kl_div or dist_cfg.sw_dist else {}),
            **local_cfg.for_logger(),
        },
        allow_val_change=True,
    )

    class_order = data.class_order(data_cfg=data_cfg, seed=run_cfg.seed)

    if logg is not None:
        from lib.data import get_class_labels

        class_label_dict = get_class_labels(data_cfg.dataset)

        class_strs = [class_label_dict[label] for label in class_order]
        logg.dict_({"class_labels": class_strs}, summary=True)


    if local_cfg.feature_extraction is None:
        if "cifar10" in data_cfg.dataset:
            extractor = "resnet18"
        elif ("imagenet" in data_cfg.dataset) or ("cifar100" in data_cfg.dataset):
            extractor = "resnet50"
        elif "mnist" in data_cfg.dataset:
            extractor = "none"
        else:
            raise ValueError(
                "dataset {} isn't supported by this script, choose wan derived from 'cifar10', 'cifar100' or 'imagenet'"
            )
    else:
        extractor = local_cfg.feature_extraction

    logg.update_config({"feature_extraction": extractor}, allow_val_change=True)

    feature_extractor, preprocess = get_feature_extractor(extractor)

    if data_cfg.pre_scaled:
        preprocess = None

    benchmark = create_avalanche_benchmark(
        dataset=data_cfg.dataset,
        data_prop=data_cfg.data_frac,
        train_val_split=data_cfg.train_val_split,
        resize=data_cfg.resize,
        seed=run_cfg.seed,
        mean=data_cfg.mean,
        std=data_cfg.std,
        class_order=class_order,
        transforms=preprocess,
        pre_scaled=data_cfg.pre_scaled,
        num_tasks=data_cfg.n_tasks
    )

    for i, exp in enumerate(benchmark.train_stream):
        print(f"Training Experience {i} has {len(exp.dataset)} samples")

    for i, exp in enumerate(benchmark.test_stream):
        print(f"Test Experience {i} has {len(exp.dataset)} samples")

    if data_cfg.amputated_n_tasks is not None:
        if data_cfg.amputated_n_tasks < data_cfg.n_tasks:
            benchmark.train_stream = benchmark.train_stream[
                : data_cfg.amputated_n_tasks
            ]
            # TOREMOVE
            # benchmark.test_stream = benchmark.test_stream[:data_cfg.amputated_n_tasks]
            print(f"Amputated the number of tasks to {data_cfg.amputated_n_tasks}")


    batch = list(benchmark.train_stream)[0].dataset[0]
    channel_nb = batch[0].shape

    batch_x, batch_y, batch_t = batch[0], batch[1], batch[2]
    with torch.no_grad():
        batch_x = (
            batch_x.requires_grad_(False).view(1, *batch_x.shape).to(config.device)
        )
        x_features = feature_extractor(batch_x)

    feature_size = x_features.shape[1:]
    feature_len = x_features.flatten(1).shape[1]

    from lib.data.vars import DATASET_CLASS_LABELS, DATASET_FROM_ALIASE

    output_dim = len(set(DATASET_CLASS_LABELS[DATASET_FROM_ALIASE[data_cfg.dataset]].values()))

    print("input_dim: {}, output_dim: {}".format(feature_len, output_dim))

    # define model

    hopfield_model, nb_params = choose_model(
        run_cfg=run_cfg,
        data_cfg=data_cfg,
        train_cfg=train_cfg,
        model_cfg=model_cfg,
        regen_cfg=regen_cfg,
        input_dim=feature_len,
        output_dim=output_dim,
    )

    print("hopfield_model: ", hopfield_model.W)

    hopfield_model.reset_W(seed=run_cfg.seed)

    logg.dict_({"real_param_nb": nb_params})
    print("real parameter number: ", nb_params)

    cl_strat = CLStrat.from_names(cl_cfg.cl_strat)

    strat_cl_plugin = []

    from avalanche.training.plugins import (
        ReplayPlugin,
        EWCPlugin,
        SynapticIntelligencePlugin,
    )


    if CLStrat.ER in cl_strat:
        replay_size_ratio = cl_cfg.replay_size_ratio
        if replay_size_ratio >= 1.0:
            old_bs = int(data_cfg.batch_size * replay_size_ratio)
            curr_bs = data_cfg.batch_size
        elif 0.0 < replay_size_ratio < 1.0:
            old_bs = int(data_cfg.batch_size * replay_size_ratio)
            curr_bs = data_cfg.batch_size - old_bs
        else:
            raise ValueError(
                "replay_size_ratio must be >0.0, currently: {}".format(
                    replay_size_ratio
                )
            )

        print("curr_bs:", curr_bs, " old_bs:", old_bs)
        strat_cl_plugin.append(
            ReplayPlugin(
                batch_size=curr_bs,
                batch_size_mem=old_bs,
                mem_size=cl_cfg.replay_mem_size,
            )
        )
    if CLStrat.EWC in cl_strat:
        strat_cl_plugin.append(
            EWCPlugin(
                ewc_lambda=cl_cfg.reg_lambda,
                mode="online",
                # decay_factor=0.9,
                decay_factor=cl_cfg.reg_decay,
            )
        )
    if CLStrat.SI in cl_strat:
        strat_cl_plugin.append(
            SynapticIntelligencePlugin(
                si_lambda=cl_cfg.reg_lambda, excluded_parameters=["state.u"], eps=1e-7
            )
        )

    from lib.avalanche_custom.training.plugins import GenerativeReplayPlugin

    if CLStrat.GEN_REPLAY in cl_strat:
        strat_cl_plugin.append(
            GenerativeReplayPlugin(untrained_solver=True,
                                   batch_size=data_cfg.batch_size,
                                   replay_size=cl_cfg.replay_size_ratio,
                                   increasing_replay_size=cl_cfg.replay_size_increase,
                                   is_weighted_replay=False,
                                   strategy_is_generator=True,
                                   hard_labels=False)
        )

    from lib.avalanche_custom.custom_replay import CustomGenerativeReplayPlugin as CustomGenReplayPlugin


    print("strat_cl_plugin:", strat_cl_plugin)

    eval_plugin = EvaluationPlugin(
        accuracy_metrics(experience=True),
        # add as many metrics as you like
        loggers=[],
    )
    criterion = torch.nn.MSELoss()

    freq = 5

    update_every = max(1, len(benchmark.train_stream[0].dataset) // data_cfg.batch_size // freq)
    w_optimizer = utils.create_optimizer(
        hopfield_model,
        train_cfg.optimizer,
        lr_list=train_cfg.lr_list,
        lr=train_cfg.lr
    )

    print("update_every:", update_every)

    logg.update_config({"update_every": update_every}, allow_val_change=True)

    test_dataloaders = []
    for experience in benchmark.test_stream:
        dataloader = torch.utils.data.DataLoader(
            experience.dataset,
            batch_size=data_cfg.batch_size,
            shuffle=False,
        )
        # print("len(test_loader): ", len(dataloader))
        test_dataloaders.append(dataloader)

    from lib.avalanche_custom.eqprop_strategy import EqPropStrategy

    DL_KWARGS = data.DL_KWARGS
    dl_params = {
        "pin_memory": DL_KWARGS["pin_memory"],
        "num_workers": DL_KWARGS["num_workers"],
        "persistent_workers": DL_KWARGS["persistent_workers"],
        "shuffle": True,
    }

    print("dl_params: ", dl_params)


    if CLStrat.EB_GEN_REPLAY in cl_strat:
        if isinstance(cl_cfg.replay_size_ratio, list):
            replay_size_ratio_list = cl_cfg.replay_size_ratio
            old_bs = [
                int(data_cfg.batch_size * replay_size_ratio)
                for replay_size_ratio in replay_size_ratio_list
            ]
            curr_bs = data_cfg.batch_size
            strat_cl_plugin.append(
                CustomGenReplayPlugin(
                    replay_size_ratio_list=replay_size_ratio_list,
                    weight_replay_loss=cl_cfg.weight_replay_loss,
                    weight_replay_loss_factor=cl_cfg.weight_replay_loss_factor,
                    batch_size=curr_bs,
                    # is_weighted_replay=cl_cfg.is_weighted_replay,
                    is_weighted_replay=False,
                    untrained_solver=not cl_cfg.is_trained,
                    # untrained_solver=False,
                    gen_eq_pred_ratio=float(cl_cfg.gen_eq_outputs),
                    plugins=[GenReplayDiversityIndexPlugin(update_every=update_every, logg=logg),
                             GenReplayClassCertaintiesPlugin(n_classes=output_dim, update_every=update_every, logg=logg),
                             GenReplayClassProportionsPlugin(n_classes=output_dim, update_every=update_every, logg=logg)],
                    delay=cl_cfg.replay_delay

                )
            )
            print(
                "Using Generative Replay with batch size ",
                curr_bs,
                " and replay batch size ",
                old_bs,
            )
        else:
            replay_size_ratio = cl_cfg.replay_size_ratio
            old_bs = int(data_cfg.batch_size * replay_size_ratio)
            curr_bs = data_cfg.batch_size
            strat_cl_plugin.append(
                CustomGenReplayPlugin(
                    replay_size_ratio=replay_size_ratio,
                    replay_size_increase=cl_cfg.replay_size_increase,
                    weight_replay_loss=cl_cfg.weight_replay_loss,
                    weight_replay_loss_factor=cl_cfg.weight_replay_loss_factor,
                    batch_size=curr_bs,
                    # is_weighted_replay=cl_cfg.is_weighted_replay,
                    is_weighted_replay=False,
                    untrained_solver=not cl_cfg.is_trained,
                    # untrained_solver=False,
                    gen_eq_pred_ratio=float(cl_cfg.gen_eq_outputs),
                    plugins=[GenReplayDiversityIndexPlugin(update_every=update_every, logg=logg),
                            GenReplayClassCertaintiesPlugin(n_classes=output_dim, update_every=update_every, logg=logg),
                            GenReplayClassProportionsPlugin(n_classes=output_dim, update_every=update_every, logg=logg)]
                )
            )
            print(
                "Using Generative Replay with batch size ",
                curr_bs,
                " and replay batch size ",
                old_bs,
            )

    else:
        curr_bs = data_cfg.batch_size


    trainer = EqPropTrainer(
        model=hopfield_model,
        w_optimizer=w_optimizer,
        train_input=regen_cfg.input_target,
        damage_func=lambda x: input_damage_func(x, nan_frac=regen_cfg.damage_frac),
        neg_input_beta=regen_cfg.neg_input_beta,
        clamp=train_cfg.clamp,
        reduced_bias=train_cfg.reduced_bias,
    )
    strategy = EqPropStrategy(
        trainer=trainer,
        criterion=criterion,
        eval_mb_size=data_cfg.batch_size,
        evaluator=eval_plugin,
        plugins=[
            # basin_stab,
            # state_mouv,
            TaskBatchAccuracyAndInputErrorPlugin(
                nb_train_tasks=len(benchmark.train_stream),
                nb_epochs=train_cfg.epochs,
                test_stream=benchmark.test_stream,
                nb_batches=4,
                batch_size=data_cfg.batch_size,
                clamp=train_cfg.clamp,
                input_damage_func=lambda x: input_damage_func(x, nan_frac=0.1),
                # input_damage_func=lambda x: input_damage_func(x, nan_frac=0.1),
                logg=logg,
                update_every=update_every,
                # full_input_acc=regen_cfg.damage_frac != 0.0,
                full_input_acc=True,
                pin_memory=DL_KWARGS["pin_memory"],
                num_workers=DL_KWARGS["num_workers"],
                persistent_workers=DL_KWARGS["persistent_workers"],
            ),
            TrainingProgressPlugin(logg=logg, update_every=update_every),
            # EqPropArchiWeightGradPlugin(update_every=update_every, logg=logg),
            # EqPropEnergyPlugin(update_every=update_every, logg=logg),
            # EqPropRelaxEnergyDiffPlugin(update_every=update_every, logg=logg),
            EqPropLossPlugin(update_every=update_every, logg=logg),
            EqPropRelaxTimePlugin(logg=logg, update_every=update_every),
        ]
        + strat_cl_plugin
        + ([ModelSaverPlugin(save_folder=model_cfg.save_model, save_at=local_cfg.save_at, x=5)] if model_cfg.save_model else []),
        logg=logg,

        train_epochs=train_cfg.epochs,
        langevin_noise=regen_cfg.langevin_noise,
        gen_relax_tol=regen_cfg.gen_relax_tol,
        gen_chain_len=regen_cfg.gen_chain_len,
        gen_n_relax=regen_cfg.gen_n_relax,
        update_every=update_every,
        feature_extractor=feature_extractor,
        sample_selector=local_cfg.sample_selection,
        device=config.device,
        train_mb_size=data_cfg.batch_size,
        dl_params=dl_params,
        gen_in_beta_ratio=local_cfg.gen_in_beta_ratio,
        hard_label_prop=local_cfg.hard_label_prop,
        prob_label_prop=local_cfg.prob_label_prop,
    )

    strategy.train(benchmark.train_stream)



# %% config setup functions


def set_base_config():
    wandb_cfg = WandBConfig(project="new_continual_learning", wandb_tags={})

    run_cfg = RunConfig(wandb_log=False, quick_exec=False, log_dir="log/tmp")

    dist_cfg = SDistConfig(
        nb_tests=2048,
        clamped_input=False,
        sigma=0.5,
        sw_dist=False,
        kl_div=False,
        num_projections=50,
        p=1,
        use_pca=True,
        take_ref_at="first",
    )
    data_cfg = DataStreamConfig(
        batch_size=256,
        dataset="split_cifar10",
        n_tasks=5,
        data_frac=1,
        amputated_n_tasks=5,
        mean=-1,
        std=-1,
    )
    train_cfg = EqPropConfig(
        lr=0.01, lr_list=[0.01,0.01], epochs=2, beta=1.0, nudge_n_relax=100
    )
    model_cfg = ExpCarvedEBMConfig(
        cost="squared_error",
        archi_type="layered",
        w_init_type="uniform",
        dimensions=[512],
        hidden_size=None,
        input_act=False,
        self_type="none",
        inter_type="dense",
        in_type=["ext", "first"],
        out_type=["int", "last"],
        nonlinearity="tanh",
        dt=0.1,
        n_relax=500,
        relax_tol=1e-3,
        nb_hidden_blocks=1,
        nb_params=None,
        save_model=None,
    )

    cl_cfg = ContinualLearnerConfig(
        replay_size_ratio=2.0,
        cl_strat=["ER"],
        replay_mem_size=500,
        is_weighted_replay=False,
        weight_replay_loss=1.0,
        weight_replay_loss_factor=1.0,
        replay_size_increase=1.0,
        gen_eq_outputs=False
    )

    regen_cfg = InputRegenConfig(
        damage_frac=0.0,
        input_target=False,
        langevin_noise=0.0,
        gen_relax_tol=0.0,
        in_beta_ratio=1.0,
        gen_chain_len=20,
        gen_n_relax=20,
    )

    local_cfg = LocalConfig(feature_extraction="none")

    return (
        wandb_cfg,
        run_cfg,
        data_cfg,
        train_cfg,
        model_cfg,
        cl_cfg,
        regen_cfg,
        dist_cfg,
        local_cfg,
    )


def set_and_update_config_from_dict(
    wandb_cfg: WandBConfig,
    run_cfg: RunConfig,
    data_cfg: DataStreamConfig,
    train_cfg: EqPropConfig,
    model_cfg: ExpCarvedEBMConfig,
    cl_cfg: ContinualLearnerConfig,
    regen_cfg: InputRegenConfig,
    dist_cfg: SDistConfig,
    local_cfg: LocalConfig,
    _dict: dict,
):

    wandb_cfg = WandBConfig.from_dict({**wandb_cfg.to_dict(), **_dict})
    run_cfg = RunConfig.from_dict({**run_cfg.to_dict(), **_dict})
    data_cfg = DataStreamConfig.from_dict({**data_cfg.to_dict(), **_dict})
    train_cfg = EqPropConfig.from_dict({**train_cfg.to_dict(), **_dict})
    model_cfg = ExpCarvedEBMConfig.from_dict({**model_cfg.to_dict(), **_dict})
    cl_cfg = ContinualLearnerConfig.from_dict({**cl_cfg.to_dict(), **_dict})
    regen_cfg = InputRegenConfig.from_dict({**regen_cfg.to_dict(), **_dict})
    dist_cfg = SDistConfig.from_dict({**dist_cfg.to_dict(), **_dict})
    local_cfg = LocalConfig.from_dict({**local_cfg.to_dict(), **_dict})

    (
        wandb_cfg.process(),
        run_cfg.process(),
        data_cfg.process(),
        train_cfg.process(),
        model_cfg.process(),
        cl_cfg.process(),
        regen_cfg.process(),
        dist_cfg.process(),
        local_cfg.process(),
    )

    process_configs(data_cfg, model_cfg, train_cfg, run_cfg)

    return (
        wandb_cfg,
        run_cfg,
        data_cfg,
        train_cfg,
        model_cfg,
        cl_cfg,
        regen_cfg,
        dist_cfg,
        local_cfg,
    )



def get_cli_args_parser():
    parser = argparse.ArgumentParser()
    WandBConfig.add_arguments(parser)
    RunConfig.add_arguments(parser)
    DataStreamConfig.add_arguments(parser)
    EqPropConfig.add_arguments(parser)
    ExpCarvedEBMConfig.add_arguments(parser)
    ContinualLearnerConfig.add_arguments(parser)
    InputRegenConfig.add_arguments(parser)
    SDistConfig.add_arguments(parser)
    LocalConfig.add_arguments(parser)
    return parser



def run_from_dict(_dict: dict, output_dir: str | None = None, logg: Logger | None = None, dry_run: bool = False):
    """Run the continual-learning experiment from a flat config dict.

    This is the single entry point used by ``run.py`` and by the CLI.
    """
    _dict = dict(_dict)
    _dict.setdefault("wandb_log", False)

    (
        wandb_cfg, run_cfg, data_cfg, train_cfg, model_cfg,
        cl_cfg, regen_cfg, dist_cfg, local_cfg,
    ) = set_base_config()

    (
        wandb_cfg, run_cfg, data_cfg, train_cfg, model_cfg,
        cl_cfg, regen_cfg, dist_cfg, local_cfg,
    ) = set_and_update_config_from_dict(
        wandb_cfg, run_cfg, data_cfg, train_cfg, model_cfg,
        cl_cfg, regen_cfg, dist_cfg, local_cfg, _dict,
    )

    if output_dir is not None:
        model_cfg.save_model = output_dir

    cfg = {
        **run_cfg.for_logger(),
        **data_cfg.for_logger(),
        **train_cfg.for_logger(),
        **model_cfg.for_logger(),
        **regen_cfg.for_logger(),
        **cl_cfg.for_logger(),
        **(dist_cfg.for_logger() if dist_cfg.kl_div or dist_cfg.sw_dist else {}),
        **local_cfg.for_logger(),
    }

    if dry_run:
        print(json.dumps(cfg, indent=2, default=str))
        return

    save_folder_name = model_cfg.save_model
    if save_folder_name is not None:
        if save_folder_name == "":
            save_folder_name = "saved_models/{}_{}_{}/{}".format(
                data_cfg.dataset,
                model_cfg.archi_type,
                "_".join([cl.lower() for cl in cl_cfg.cl_strat]),
                datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S"),
            )
        elif output_dir is None:
            save_folder_name = os.path.join(
                save_folder_name, datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            )

        model_cfg.save_model = save_folder_name
        os.makedirs(save_folder_name, exist_ok=True)

        output_file_path = os.path.join(save_folder_name, "stdout.log")
        output_file = open(output_file_path, "a")
        sys.stdout = Tee(sys.stdout, output_file)
    else:
        output_file = None

    if save_folder_name is not None:
        with open(os.path.join(save_folder_name, "resolved_config.json"), "w") as f:
            json.dump(cfg, f, indent=2, default=str)

    if logg is None:
        if save_folder_name is not None:
            logg = Logger(mode=["jsonl"], file_path=os.path.join(save_folder_name, "metrics.jsonl"))
        else:
            logg = Logger(mode="none")

    if run_cfg.wandb_log:
        import wandb

        print("Initializing new wandb run")
        with wandb.init(
            project=wandb_cfg.project,
            config=cfg,
            entity=wandb_cfg.entity,
            tags=wandb_cfg.wandb_tags,
        ):
            wandb_cfg.run_id = wandb.run.id
            wandb_cfg.run_name = wandb.run.name
            print(wandb_cfg)
            wandb_logger = Logger(
                mode=["wandb", "jsonl"] if save_folder_name is not None else ["wandb"],
                wandb_run=wandb.run,
                file_path=os.path.join(save_folder_name, "metrics.jsonl") if save_folder_name is not None else None,
            )
            main(
                run_cfg=run_cfg,
                data_cfg=data_cfg,
                train_cfg=train_cfg,
                model_cfg=model_cfg,
                cl_cfg=cl_cfg,
                regen_cfg=regen_cfg,
                dist_cfg=dist_cfg,
                local_cfg=local_cfg,
                logg=wandb_logger,
            )
    else:
        main(
            run_cfg=run_cfg,
            data_cfg=data_cfg,
            train_cfg=train_cfg,
            model_cfg=model_cfg,
            cl_cfg=cl_cfg,
            regen_cfg=regen_cfg,
            dist_cfg=dist_cfg,
            local_cfg=local_cfg,
            logg=logg,
        )

    if output_file is not None:
        sys.stdout = sys.__stdout__
        output_file.close()


if __name__ == "__main__":
    parser = get_cli_args_parser()
    args = parser.parse_args()
    print("cli args:", args)
    run_from_dict(vars(args))
