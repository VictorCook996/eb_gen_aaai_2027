import json
import os
import sys

import torch

try:
    import numpy as np
except ImportError:  # numpy is a hard dependency elsewhere, but keep this module importable
    np = None


def _jsonable(value):
    """Convert tensors/arrays/tuples into JSON-serializable values."""
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu()
        return value.item() if value.numel() == 1 else value.tolist()
    if np is not None and isinstance(value, np.ndarray):
        return value.tolist()
    if np is not None and isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


class Logger:
    """Small logging facade.

    Modes:
        "none"  : no-op
        "wandb" : log to the active wandb run
        "ray"   : buffer values for ray tune
        "jsonl" : append every logged dict to ``file_path`` as JSON lines
    """

    def __init__(self, mode: str | list[str] = "none", wandb_run=None, file_path: str | None = None):
        if isinstance(mode, str):
            mode = [mode]
        self.mode = mode
        self.file_path = file_path

        if wandb_run is None:
            try:
                import wandb
                self.wandb_run = wandb.run
            except ImportError:
                self.wandb_run = None
        else:
            self.wandb_run = wandb_run

        self.ray_report_buffer = {}

        if "jsonl" in self.mode and self.file_path:
            os.makedirs(os.path.dirname(os.path.abspath(self.file_path)), exist_ok=True)

    def __call__(self, data, ray_report=False, **kwargs):
        """Allows calling logg(data_dict)"""
        if isinstance(data, dict):
            self.dict_(data, ray_report=ray_report, **kwargs)
        else:
            raise ValueError("Logger only supports dict data for now.")

    def dict_(self, data: dict, ray_report=False, summary=False, **kwargs):
        for key, value in data.items():
            if isinstance(value, torch.Tensor):
                if value.numel() == 1:
                    data[key] = value.item()
                else:
                    data[key] = value.detach().cpu().numpy()

        if "wandb" in self.mode:
            if self.wandb_run is not None:
                if summary:
                    self.wandb_run.summary.update(data, **kwargs)
                else:
                    self.wandb_run.log(data, **kwargs)

        if "jsonl" in self.mode and self.file_path:
            with open(self.file_path, "a") as f:
                f.write(json.dumps(_jsonable(data)) + "\n")

    def ray_report(self, data: dict, commit=False, **kwargs):
        """Stores data to be reported to ray via tune.report()."""
        if "ray" not in self.mode:
            return
        from ray import tune  # lazy import: ray is optional

        if commit:
            data_to_report = {**self.ray_report_buffer, **data}
            tune.report(data_to_report, **kwargs)
            self.ray_report_buffer = {}
        else:
            self.ray_report_buffer.update(data)

    def update_config(self, config: dict, **kwargs):
        if "wandb" in self.mode:
            if self.wandb_run is not None:
                self.wandb_run.config.update(config, **kwargs)


class Tee:
    def __init__(self, *files):
        self.files = files
        self.encoding = getattr(files[0], "encoding", "utf-8") if files else "utf-8"

    def write(self, obj):
        for f in self.files:
            f.write(obj)
            f.flush()  # Ensure the output is written immediately

    def flush(self):
        for f in self.files:
            f.flush()
