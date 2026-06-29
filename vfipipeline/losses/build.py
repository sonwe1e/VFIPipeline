from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from vfipipeline.config.schema import LossConfig
from vfipipeline.utils.selectors import resolve_selector, zero_anchor

from .registry import LOSS_REGISTRY
from . import basic as _basic  # noqa: F401


@dataclass
class LossResult:
    total: torch.Tensor
    values: dict[str, float]
    anchors: torch.Tensor


class ConfiguredLoss(nn.Module):
    def __init__(self, cfg: LossConfig) -> None:
        super().__init__()
        self.cfg = cfg
        cls = LOSS_REGISTRY.get(cfg.type)
        self.loss = cls(**cfg.args)

    def forward(self, root: dict[str, Any], step: int, force_active: bool = False) -> tuple[torch.Tensor, torch.Tensor, bool]:
        pred = resolve_selector(root, self.cfg.pred)
        active = force_active or (step % self.cfg.interval == 0)
        anchor = zero_anchor(pred)
        if not active:
            return anchor, anchor, False
        target = resolve_selector(root, self.cfg.target) if self.cfg.target else None
        mask = resolve_selector(root, self.cfg.mask) if self.cfg.mask else None
        value = self.loss(pred, target, mask=mask, ohem=self.cfg.ohem)
        return value * self.cfg.weight, anchor, True


class LossComputer(nn.Module):
    def __init__(self, configs: list[LossConfig]) -> None:
        super().__init__()
        self.losses = nn.ModuleList([ConfiguredLoss(cfg) for cfg in configs])

    def forward(self, root: dict[str, Any], step: int, force_active: bool = False) -> LossResult:
        totals: list[torch.Tensor] = []
        anchors: list[torch.Tensor] = []
        values: dict[str, float] = {}
        for item in self.losses:
            value, anchor, active = item(root, step=step, force_active=force_active)
            totals.append(value)
            anchors.append(anchor)
            values[item.cfg.name] = float(value.detach().cpu()) if active else 0.0
        if totals:
            total = totals[0]
            for value in totals[1:]:
                total = total + value
        else:
            device = _first_tensor_device(root["outputs"])
            total = torch.zeros((), device=device)
        if anchors:
            anchor_total = anchors[0]
            for anchor in anchors[1:]:
                anchor_total = anchor_total + anchor.to(anchor_total.device)
        else:
            anchor_total = torch.zeros_like(total)
        total = total + anchor_total
        values["total"] = float(total.detach().cpu())
        return LossResult(total=total, values=values, anchors=anchor_total)


def _first_tensor_device(value: Any) -> torch.device:
    if isinstance(value, torch.Tensor):
        return value.device
    if isinstance(value, dict):
        for child in value.values():
            try:
                return _first_tensor_device(child)
            except ValueError:
                continue
    if isinstance(value, (list, tuple)):
        for child in value:
            try:
                return _first_tensor_device(child)
            except ValueError:
                continue
    raise ValueError("could not find a tensor device")
