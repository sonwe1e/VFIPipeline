from __future__ import annotations

from fnmatch import fnmatch
from typing import Any

from torch import nn


class FreezeScheduler:
    """Applies freeze/unfreeze schedules with explicit DDP-safe strategies."""

    def __init__(self, model: nn.Module, schedules: list[dict[str, Any]], strategy: str = "requires_grad") -> None:
        if strategy not in {"requires_grad", "grad_mask"}:
            raise ValueError("freeze strategy must be one of: requires_grad, grad_mask")
        self.strategy = strategy
        self.schedules = [schedule for schedule in schedules if schedule.get("enabled", True)]
        self.params = list(model.named_parameters())
        self.base_requires_grad = {name: param.requires_grad for name, param in self.params}
        self._validate_matches()

    def apply(self, step: int) -> None:
        if self.strategy == "grad_mask":
            for name, param in self.params:
                param.requires_grad_(self.base_requires_grad[name])
            return
        for name, param in self.params:
            trainable = self.base_requires_grad[name]
            if trainable and self._frozen_at(name, step):
                trainable = False
            param.requires_grad_(trainable)

    def clear_frozen_grads(self, step: int) -> None:
        if self.strategy != "grad_mask":
            return
        for name, param in self.params:
            if self.base_requires_grad[name] and self._frozen_at(name, step):
                param.grad = None

    def frozen_parameter_names(self, step: int) -> list[str]:
        return [name for name, _ in self.params if self.base_requires_grad[name] and self._frozen_at(name, step)]

    def _frozen_at(self, name: str, step: int) -> bool:
        for schedule in self.schedules:
            until = int(schedule.get("freeze_until_step", 0))
            if step < until and any(fnmatch(name, pattern) for pattern in _coerce_patterns(schedule["patterns"])):
                return True
        return False

    def _validate_matches(self) -> None:
        names = [name for name, _ in self.params]
        for index, schedule in enumerate(self.schedules):
            patterns = _coerce_patterns(schedule["patterns"])
            if not any(fnmatch(name, pattern) for name in names for pattern in patterns):
                raise ValueError(f"freeze schedule {index} did not match any parameters")


def _coerce_patterns(value: object) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list) and value and all(isinstance(item, str) and item for item in value):
        return value
    raise ValueError("freeze schedule patterns must be a non-empty string list")
