from __future__ import annotations

from torch import nn

from vfipipeline.config.schema import ModelConfig
from vfipipeline.utils.imports import import_object


def build_model(cfg: ModelConfig) -> nn.Module:
    cls = import_object(cfg.target)
    return cls(**cfg.args)


def build_output_adapter(path: str):
    cls = import_object(path)
    return cls()
