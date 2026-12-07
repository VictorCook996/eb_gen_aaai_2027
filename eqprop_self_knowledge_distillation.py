import torch

import json
import os

from dataclasses import dataclass
import argparse

from lib.config import *
from lib.config import IConfig

from lib import utils, config, data

from lib.logger import Logger

from lib.sparse_mat_hopfield_model import SparseMatHopNetAvl

from lib.utils import input_damage_func

from lib.avalanche_custom import (
    OfflineValBatchAccuracyInputErrorPlugin,
    TrainingProgressPlugin,
    EqPropLossPlugin,
    EqPropRelaxTimePlugin,
)

from lib.avalanche_custom.metrics import (
    GenReplayDiversityIndexPlugin,
    GenReplayClassCertaintiesPlugin,
    GenReplayClassProportionsPlugin

)

from avalanche.training.plugins import EvaluationPlugin
from avalanche.evaluation.metrics import accuracy_metrics

from lib.data.vars import DATASET_FROM_ALIASE, DATASET_CLASS_LABELS

from lib.feature_extraction import get_feature_extractor
from lib.data import create_avalanche_benchmark

@dataclass
class LocalConfig(IConfig):
    restore_dir: str = ""
    model_subdir: str = ""
    config_subdir: str = "configs"
    source_run_id: str = ""
    source_project: str = ""

    gen_dt: float = 0.1
    distil_epochs: int = 1
    feature_extraction: str|None = None
    gen_in_beta_ratio: float = 0.0
    hard_label_prop: float = 0.0
    prob_label_prop: float = 0.0
    sample_selection: str = "naive"
    gen_eq_outputs: bool = False

    @classmethod
    def add_arguments(cls, parser:argparse.ArgumentParser):
        super().add_arguments(parser)
        parser.add_argument("--restore_dir", type=str, default=argparse.SUPPRESS,
                            help="Path to a checkpoint file to restore from")
        parser.add_argument("--model_subdir", type=str, default=argparse.SUPPRESS,
                            help="Subdirectory within the restore folder to load the model from")
        parser.add_argument("--config_subdir", type=str, default=argparse.SUPPRESS,
                            help="Subdirectory within the restore folder to load the config from")
        parser.add_argument("--source_run_id", type=str, default=argparse.SUPPRESS,
                            help="wandb run id of the source model")
        parser.add_argument("--source_project", type=str, default=argparse.SUPPRESS,
                            help="wandb project of the source model")

        parser.add_argument("--batch_size", type=int, default=argparse.SUPPRESS,
                            help="Size of mini batches during training.")
        parser.add_argument("--dt", type=float, default=argparse.SUPPRESS,
                            help="timestep during dynamical system state relaxation.")
        parser.add_argument("--distil_epochs", type=int, default=argparse.SUPPRESS,
                        help="Number of epochs to distil.")
        parser.add_argument(
            "--feature_extraction",
            type=str,
            default=argparse.SUPPRESS,
            choices=[None, "none", "resnet18", "resnet50", "resnet152", "cifar10_vgg13_bn", "cifar10_vgg13_bn_small"],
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
                "energy_min", "energy_max", "certainty_min", "certainty_max", "naive"],
            help="Sample selection strategy."
        )
        parser.add_argument(
            "--gen_eq_outputs",
            type=bool,
            default=argparse.SUPPRESS,
            help="Whether to insure generated samples have reached equilibrium."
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

    def for_logger(self):
        d = super().for_logger()

        d["restore"] = {
            "dir": d["restore_dir"],
            "model_subdir": d["model_subdir"],
            "config_subdir": d["config_subdir"],
        }
        d.pop("restore_dir")
        d.pop("model_subdir")
        d.pop("config_subdir")

        d["distil"] = {
            "dt": d["gen_dt"],
            "epochs": d["distil_epochs"],
            "feature_extraction": d["feature_extraction"],
        }
        d.pop("gen_dt")
        d.pop("distil_epochs")
        d.pop("feature_extraction")

        d["gen"] = {
            "in_beta_ratio": d["gen_in_beta_ratio"],
            "hard_label_prop": d["hard_label_prop"],
            "prob_label_prop": d["prob_label_prop"],
            "sample_selection": d["sample_selection"],
            "eq_outputs": d["gen_eq_outputs"],
        }

        d.pop("gen_in_beta_ratio")
        d.pop("hard_label_prop")
        d.pop("prob_label_prop")
        d.pop("sample_selection")
        d.pop("gen_eq_outputs")

        return d

def main(run_cfg:RunConfig, data_cfg:DatasetConfig, train_cfg:TrainingConfig, model_cfg:ModelConfig, regen_cfg:InputRegenConfig, local_cfg:LocalConfig, logg:Logger=Logger("none")):


    saved_model_addr = os.path.join(model_cfg.load_model, local_cfg.model_subdir)
    teacher_model = SparseMatHopNetAvl.load_model(saved_model_addr)

    print("Generation state range: ", teacher_model.state.state_range)

    if local_cfg.feature_extraction is None:
        if "cifar10" in data_cfg.dataset or "cifar100" in data_cfg.dataset:
            extractor = "resnet18"
        elif "imagenet" in data_cfg.dataset:
            extractor = "resnet50"
        elif "mnist" in data_cfg.dataset:
            extractor = "none"
        else:
            raise ValueError(f"dataset {data_cfg.dataset} isn't supported buy this script, choose wan derived from 'cifar10', 'cifar100' or 'imagenet'")
    else:
        extractor = local_cfg.feature_extraction

    feature_extractor, preprocess = get_feature_extractor(extractor)

    benchmark = create_avalanche_benchmark(
        dataset=data_cfg.dataset,
        data_prop=data_cfg.data_frac,
        train_val_split=data_cfg.train_val_split,
        resize=int(data_cfg.resize),
        seed=run_cfg.seed,
        mean=data_cfg.mean,
        std=data_cfg.std,
        transforms=preprocess,
        pre_scaled=data_cfg.pre_scaled
    )

    dataset_key = DATASET_FROM_ALIASE.get(data_cfg.dataset, data_cfg.dataset)
    classes = list(DATASET_CLASS_LABELS[dataset_key])
    output_dim = len(classes)

    student_model = teacher_model.copy()
    student_model.clamp_parameters(False)
    student_model.reset_W()
    w_optimizer = utils.create_optimizer(student_model, train_cfg.optimizer, lr_list=train_cfg.lr_list)

    update_every = 4
    from lib.avalanche_custom.eqprop_strategy import EqPropStrategy
    from lib.ep_trainer import EqPropTrainer
    eval_plugin = EvaluationPlugin(
        accuracy_metrics(experience=True),
        # add as many metrics as you like
        loggers=[],
    )
    criterion = torch.nn.MSELoss()

    DL_KWARGS = data.DL_KWARGS
    dl_params = {
        "pin_memory": DL_KWARGS["pin_memory"],
        "num_workers": DL_KWARGS["num_workers"],
        "persistent_workers": DL_KWARGS["persistent_workers"],
        "shuffle": True,
    }

    print("dl_params: ", dl_params)

    teacher_trainer = EqPropTrainer(
        model=teacher_model,
        w_optimizer=utils.create_optimizer(teacher_model, train_cfg.optimizer, lr_list=train_cfg.lr_list),
        train_input=regen_cfg.input_target,
        neg_input_beta=regen_cfg.neg_input_beta,
        clamp=train_cfg.clamp,
    )
    teacher_strategy = EqPropStrategy(
        trainer=teacher_trainer,
        criterion=criterion,
        train_mb_size=data_cfg.batch_size,
        eval_mb_size=data_cfg.batch_size,
        train_epochs=local_cfg.distil_epochs,
        logg=logg,
        langevin_noise=regen_cfg.langevin_noise,
        gen_relax_tol=regen_cfg.gen_relax_tol,
        gen_chain_len=regen_cfg.gen_chain_len,
        gen_n_relax=regen_cfg.gen_n_relax,
        update_every=update_every,
        feature_extractor=feature_extractor,
        sample_selector=local_cfg.sample_selection,
        device=config.device,
        dl_params=dl_params,
        gen_in_beta_ratio=local_cfg.gen_in_beta_ratio,
        hard_label_prop=local_cfg.hard_label_prop,
        prob_label_prop=local_cfg.prob_label_prop,
        seen_classes=classes,
    )

    from lib.avalanche_custom.custom_replay import KnowledgeDistillationPlugin
    replay_plugin = KnowledgeDistillationPlugin(
        generator_strategy=teacher_strategy,
        batch_size=data_cfg.batch_size,
        replay_bs=data_cfg.batch_size,
        is_weighted_replay=False,
        untrained_solver=False,
        # untrained_solver=False,
        gen_eq_pred_ratio=float(local_cfg.gen_eq_outputs),
        plugins=[GenReplayDiversityIndexPlugin(update_every=update_every, logg=logg),
                GenReplayClassCertaintiesPlugin(n_classes=output_dim, update_every=update_every, logg=logg),
                GenReplayClassProportionsPlugin(n_classes=output_dim, update_every=update_every, logg=logg)],
    )

    student_trainer = EqPropTrainer(
        model=student_model,
        w_optimizer=w_optimizer,
        train_input=regen_cfg.input_target,
        damage_func=lambda x: input_damage_func(x, nan_frac=regen_cfg.damage_frac),
        neg_input_beta=regen_cfg.neg_input_beta,
        clamp=train_cfg.clamp,
    )

    student_strategy = EqPropStrategy(
        trainer=student_trainer,
        criterion=criterion,
        train_mb_size=data_cfg.batch_size,
        eval_mb_size=data_cfg.batch_size,
        evaluator=eval_plugin,
        plugins=[
            replay_plugin,
            OfflineValBatchAccuracyInputErrorPlugin(
                nb_epochs=local_cfg.distil_epochs,
                experience=benchmark.test_stream[0],
                nb_batches=4,
                batch_size=data_cfg.batch_size,
                pin_memory=DL_KWARGS["pin_memory"],
                num_workers=DL_KWARGS["num_workers"],
                persistent_workers=DL_KWARGS["persistent_workers"],
                clamp=train_cfg.clamp,
                input_damage_func=lambda x: input_damage_func(x, nan_frac=0.1),
                update_every=update_every,
                logg=logg,
                full_input_acc=True,
            ),
            TrainingProgressPlugin(logg=logg, update_every=update_every),
            # EqPropArchiWeightGradPlugin(update_every=update_every, logg=logg),
            # EqPropEnergyPlugin(update_every=update_every, logg=logg),
            # EqPropRelaxEnergyDiffPlugin(update_every=update_every, logg=logg),
            EqPropRelaxTimePlugin(update_every=update_every, logg=logg),
            EqPropLossPlugin(update_every=update_every, logg=logg),
            # WeightNormsPlugin(logg=logg, layer_list=["in", "hid", "out"], p_list=[2], update_every=update_every),
            EqPropRelaxTimePlugin(logg=logg, update_every=update_every)
        ],
        logg=logg,
        train_epochs=local_cfg.distil_epochs,
        update_every=update_every,
        feature_extractor=feature_extractor,
        device=config.device,
        dl_params=dl_params,
    )

    student_strategy.train(benchmark.train_stream)



def set_base_config():
    wandb_cfg = WandBConfig(project="new_knowledge_distillation")
    run_cfg = RunConfig(quick_exec=False, verbose = 1, wandb_log=False, )
    regen_cfg = InputRegenConfig(damage_frac=None, input_target=None,
                                 langevin_noise=None, gen_relax_tol=None,
                                 gen_n_relax=None, gen_chain_len=None,
                                 in_beta_ratio=None, neg_input_beta=None)
    local_cfg = LocalConfig(restore_dir="./saved_models/offline_mnist_layered/2026-05-26_19-14-00",
        model_subdir="_task0/_epoch0", config_subdir="configs")

    return wandb_cfg, run_cfg, regen_cfg, local_cfg

def update_loaded_config_from_dict(run_cfg:RunConfig, data_cfg:DatasetConfig, train_cfg:TrainingConfig, model_cfg:ExpCarvedEBMConfig, _dict:dict):

    run_cfg = RunConfig.from_dict({**run_cfg.to_dict(), **_dict})
    data_cfg = DatasetConfig.from_dict({**data_cfg.to_dict(), **_dict})
    train_cfg = TrainingConfig.from_dict({**train_cfg.to_dict(), **_dict})
    model_cfg = ExpCarvedEBMConfig.from_dict({**model_cfg.to_dict(), **_dict})

    run_cfg.process(), data_cfg.process(), train_cfg.process(), model_cfg.process()

    process_configs(data_cfg, model_cfg, train_cfg, run_cfg)

    return run_cfg, data_cfg, train_cfg, model_cfg


def load_configs(saved_config_dir:str):
    data_cfg = DatasetConfig.from_json(saved_config_dir, etc=False)
    train_cfg = TrainingConfig.from_json(saved_config_dir, etc=False)
    model_cfg = ExpCarvedEBMConfig.from_json(saved_config_dir, etc=False)
    regen_cfg = InputRegenConfig.from_json(saved_config_dir, etc=False)
    return data_cfg, train_cfg, model_cfg, regen_cfg


def get_cli_args_parser():
    parser = argparse.ArgumentParser()
    WandBConfig.add_arguments(parser)
    RunConfig.add_arguments(parser)
    InputRegenConfig.add_arguments(parser)
    LocalConfig.add_arguments(parser)
    return parser


def run_from_dict(_dict: dict, output_dir: str | None = None, logg: Logger | None = None, dry_run: bool = False):
    """Run the self-knowledge distillation experiment from a flat config dict."""
    _dict = dict(_dict)
    _dict.setdefault("wandb_log", False)
    wandb_cfg, run_cfg, regen_cfg, local_cfg = set_base_config()

    optional_keys = ["damage_frac", "input_target", "langevin_noise", "in_beta_ratio", "neg_input_beta"]
    none_keys = []
    for k in optional_keys:
        if k not in _dict:
            _dict[k] = None
            none_keys.append(k)

    # prepare wandb, run, local, regen configs
    wandb_cfg = WandBConfig.from_dict({**wandb_cfg.to_dict(), **_dict})
    run_cfg = RunConfig.from_dict({**run_cfg.to_dict(), **_dict})
    local_cfg = LocalConfig.from_dict({**local_cfg.to_dict(), **_dict})
    regen_cfg = InputRegenConfig.from_dict({**regen_cfg.to_dict(), **_dict})

    wandb_cfg.process(), run_cfg.process(), local_cfg.process(), regen_cfg.process()

    # load and update teacher model configs
    saved_config_dir = os.path.join(local_cfg.restore_dir, local_cfg.config_subdir)
    data_cfg, train_cfg, model_cfg, loaded_regen_cfg = load_configs(saved_config_dir)

    loaded_regen_cfg.process()
    run_cfg, data_cfg, train_cfg, model_cfg = \
        update_loaded_config_from_dict(run_cfg=run_cfg, data_cfg=data_cfg,
                                       train_cfg=train_cfg, model_cfg=model_cfg,
                                       _dict=_dict)

    # replace regen_cfg with loaded_regen_cfg values if they were not provided
    for key in none_keys:
        regen_cfg.__setattr__(key, loaded_regen_cfg.__getattribute__(key))

    model_cfg.load_model = local_cfg.restore_dir
    model_cfg.save_model = None

    cfg = {**wandb_cfg.for_logger(), **run_cfg.for_logger(), **data_cfg.for_logger(), **train_cfg.for_logger(),
           **model_cfg.for_logger(), **regen_cfg.for_logger()}

    print(run_cfg, "\n", data_cfg, "\n", train_cfg, "\n", model_cfg, "\n", regen_cfg, "\n", local_cfg)

    if dry_run:
        print(json.dumps(cfg, indent=2, default=str))
        return

    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, "resolved_config.json"), "w") as f:
            json.dump(cfg, f, indent=2, default=str)

    if logg is None:
        if output_dir is not None:
            logg = Logger(mode=["jsonl"], file_path=os.path.join(output_dir, "metrics.jsonl"))
        else:
            logg = Logger(mode="none")

    if run_cfg.wandb_log:
        import wandb

        print("Initializing new wandb run")
        with wandb.init(project=wandb_cfg.project, config=cfg, entity=wandb_cfg.entity, tags=wandb_cfg.wandb_tags):
            wandb_cfg.run_id = wandb.run.id
            wandb_cfg.run_name = wandb.run.name
            print(wandb_cfg)
            wandb_logger = Logger(
                mode=["wandb", "jsonl"] if output_dir is not None else ["wandb"],
                wandb_run=wandb.run,
                file_path=os.path.join(output_dir, "metrics.jsonl") if output_dir is not None else None,
            )
            wandb_logger.update_config(cfg, allow_val_change=True)
            main(run_cfg=run_cfg, data_cfg=data_cfg, train_cfg=train_cfg, model_cfg=model_cfg,
                 regen_cfg=regen_cfg, local_cfg=local_cfg, logg=wandb_logger)
    else:
        main(run_cfg=run_cfg, data_cfg=data_cfg, train_cfg=train_cfg, model_cfg=model_cfg,
             regen_cfg=regen_cfg, local_cfg=local_cfg, logg=logg)


if __name__ == "__main__":
    parser = get_cli_args_parser()
    args = parser.parse_args()
    run_from_dict(vars(args))
