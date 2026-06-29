from __future__ import annotations

import copy
from contextlib import contextmanager
from typing import Iterator

import torch
from torch import nn


class ModelEma:
    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = decay
        self.module = copy.deepcopy(_unwrap(model)).eval()
        for param in self.module.parameters():
            param.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        source = _unwrap(model).state_dict()
        target = self.module.state_dict()
        for key, value in target.items():
            if value.dtype.is_floating_point:
                value.mul_(self.decay).add_(source[key].detach(), alpha=1.0 - self.decay)
            else:
                value.copy_(source[key])

    def state_dict(self) -> dict:
        return self.module.state_dict()

    def load_state_dict(self, state: dict) -> None:
        self.module.load_state_dict(state)

    @contextmanager
    def apply_to(self, model: nn.Module) -> Iterator[None]:
        with torch.no_grad():
            module = _unwrap(model)
            backup = {key: value.detach().clone() for key, value in module.state_dict().items()}
            module.load_state_dict(self.module.state_dict())
            try:
                yield
            finally:
                module.load_state_dict(backup)


def _unwrap(model: nn.Module) -> nn.Module:
    return model.module if hasattr(model, "module") else model
