from __future__ import annotations

from fnmatch import fnmatch

import torch
from torch import nn

from vfipipeline.config.schema import OptimizerConfig, SchedulerConfig


def build_optimizer(model: nn.Module, cfg: OptimizerConfig) -> torch.optim.Optimizer:
    params = build_param_groups(model, cfg)
    if cfg.type.lower() == "adamw":
        return torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    if cfg.type.lower() == "adam":
        return torch.optim.Adam(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    if cfg.type.lower() == "sgd":
        return torch.optim.SGD(params, lr=cfg.lr, weight_decay=cfg.weight_decay, momentum=0.9)
    raise ValueError(f"Unknown optimizer type {cfg.type!r}")


def build_param_groups(model: nn.Module, cfg: OptimizerConfig) -> list[dict]:
    named_params = [(name, param) for name, param in model.named_parameters()]
    if not named_params:
        raise ValueError("model has no parameters")
    assigned: dict[str, str] = {}
    groups: list[dict] = []
    for index, group_cfg in enumerate(cfg.param_groups):
        patterns = _coerce_patterns(group_cfg.get("patterns"))
        name = str(group_cfg.get("name", f"group_{index}"))
        params = []
        for param_name, param in named_params:
            if not any(fnmatch(param_name, pattern) for pattern in patterns):
                continue
            if param_name in assigned:
                raise ValueError(f"parameter {param_name!r} matched both optimizer groups {assigned[param_name]!r} and {name!r}")
            assigned[param_name] = name
            params.append(param)
        if not params:
            raise ValueError(f"optimizer param group {name!r} did not match any parameters")
        group = {"params": params, "name": name}
        if "lr" in group_cfg:
            group["lr"] = float(group_cfg["lr"])
        if "weight_decay" in group_cfg:
            group["weight_decay"] = float(group_cfg["weight_decay"])
        groups.append(group)
    default_params = [param for param_name, param in named_params if param_name not in assigned]
    if default_params:
        groups.insert(0, {"params": default_params, "name": "default"})
    return groups


def _coerce_patterns(value: object) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list) and value and all(isinstance(item, str) and item for item in value):
        return value
    raise ValueError("param group patterns must be a non-empty string list")


class WarmupWrapper:
    def __init__(self, optimizer: torch.optim.Optimizer, scheduler: object | None, warmup_steps: int, base_lrs: list[float]) -> None:
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.warmup_steps = warmup_steps
        self.base_lrs = base_lrs
        self.step_count = 0
        if self.warmup_steps > 0:
            self._set_lr_for_update(1)

    def step(self) -> None:
        self.step_count += 1
        if self.warmup_steps > 0 and self.step_count < self.warmup_steps:
            self._set_lr_for_update(self.step_count + 1)
        elif self.warmup_steps > 0 and self.step_count == self.warmup_steps:
            self._set_base_lrs()
        elif self.scheduler is not None:
            self.scheduler.step()

    def state_dict(self) -> dict:
        return {
            "step_count": self.step_count,
            "scheduler": self.scheduler.state_dict() if self.scheduler is not None else None,
        }

    def load_state_dict(self, state: dict) -> None:
        self.step_count = int(state.get("step_count", 0))
        if self.scheduler is not None and state.get("scheduler") is not None:
            self.scheduler.load_state_dict(state["scheduler"])

    def _set_lr_for_update(self, update_index: int) -> None:
        scale = min(self.warmup_steps, max(1, update_index)) / self.warmup_steps
        for group, lr in zip(self.optimizer.param_groups, self.base_lrs):
            group["lr"] = lr * scale

    def _set_base_lrs(self) -> None:
        for group, lr in zip(self.optimizer.param_groups, self.base_lrs):
            group["lr"] = lr


def build_scheduler(optimizer: torch.optim.Optimizer, cfg: SchedulerConfig) -> WarmupWrapper:
    kind = cfg.type.lower()
    scheduler = None
    if kind == "none":
        scheduler = None
    elif kind == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, **cfg.args)
    elif kind == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, **cfg.args)
    else:
        raise ValueError(f"Unknown scheduler type {cfg.type!r}")
    base_lrs = [group["lr"] for group in optimizer.param_groups]
    return WarmupWrapper(optimizer, scheduler, cfg.warmup_steps, base_lrs)
