from __future__ import annotations

from typing import Any

from torch import nn

from vfipipeline.config.schema import ModelConfig
from vfipipeline.utils.selectors import resolve_selector


def forward_model(model: nn.Module, batch: dict[str, Any], cfg: ModelConfig) -> Any:
    """Call a model according to the configured batch/model contract."""

    if cfg.forward_mode == "batch":
        return model(batch)
    if cfg.forward_mode == "selectors":
        root = {"batch": batch}
        args = [resolve_selector(root, selector) for selector in cfg.forward_inputs]
        kwargs = {name: resolve_selector(root, selector) for name, selector in cfg.forward_kwargs.items()}
        return model(*args, **kwargs)
    raise ValueError(f"unknown model.forward_mode {cfg.forward_mode!r}")
