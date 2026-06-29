from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from vfipipeline.config.schema import EvalMetricConfig
from vfipipeline.losses.basic import ConvNeXtPerceptualLoss
from vfipipeline.utils.selectors import resolve_selector, tensor_summary


@dataclass
class EvalMetricCheck:
    pred: dict[str, Any]
    target: dict[str, Any]


class ConfiguredEvalMetric(nn.Module):
    def __init__(self, cfg: EvalMetricConfig) -> None:
        super().__init__()
        self.cfg = cfg
        if cfg.type in {"perceptual", "convnext_perceptual", "lpips_style"}:
            self.metric = ConvNeXtPerceptualLoss(**cfg.args)
        else:
            raise ValueError(f"unknown eval metric type {cfg.type!r}")

    @torch.no_grad()
    def forward(self, root: dict[str, Any]) -> torch.Tensor:
        pred = resolve_selector(root, self.cfg.pred)
        target = resolve_selector(root, self.cfg.target)
        values = self.metric.distance(pred, target)
        if values.ndim != 1:
            raise ValueError(f"eval metric {self.cfg.name} must return one value per sample")
        return values

    def check(self, root: dict[str, Any], batch_size: int) -> EvalMetricCheck:
        pred = resolve_selector(root, self.cfg.pred)
        target = resolve_selector(root, self.cfg.target)
        if not isinstance(pred, torch.Tensor):
            raise ValueError(f"eval metric {self.cfg.name} pred selector did not resolve to a tensor")
        if not isinstance(target, torch.Tensor):
            raise ValueError(f"eval metric {self.cfg.name} target selector did not resolve to a tensor")
        if pred.shape[0] != batch_size:
            raise ValueError(f"eval metric {self.cfg.name} pred batch dim {pred.shape[0]} != target batch dim {batch_size}")
        if target.shape[0] != batch_size:
            raise ValueError(f"eval metric {self.cfg.name} target batch dim {target.shape[0]} != target batch dim {batch_size}")
        return EvalMetricCheck(pred=tensor_summary(pred), target=tensor_summary(target))


class EvalMetricComputer(nn.Module):
    def __init__(self, configs: list[EvalMetricConfig]) -> None:
        super().__init__()
        self.metrics = nn.ModuleList([ConfiguredEvalMetric(cfg) for cfg in configs])

    @torch.no_grad()
    def forward(self, root: dict[str, Any]) -> dict[str, torch.Tensor]:
        return {item.cfg.name: item(root) for item in self.metrics}

    def check(self, root: dict[str, Any], batch_size: int) -> dict[str, Any]:
        return {item.cfg.name: item.check(root, batch_size).__dict__ for item in self.metrics}
