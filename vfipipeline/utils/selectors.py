from __future__ import annotations

from dataclasses import is_dataclass, asdict
from typing import Any

import torch


class SelectorError(KeyError):
    pass


def _get_child(obj: Any, token: str) -> Any:
    if isinstance(obj, dict):
        if token not in obj:
            raise SelectorError(f"Missing key {token!r}; available keys: {sorted(obj)}")
        return obj[token]
    if isinstance(obj, (list, tuple)):
        raise SelectorError("Numeric list/tuple indexing is intentionally disabled; use semantic dict keys")
    if is_dataclass(obj):
        obj = asdict(obj)
        if token not in obj:
            raise SelectorError(f"Missing dataclass field {token!r}; available fields: {sorted(obj)}")
        return obj[token]
    if hasattr(obj, token):
        return getattr(obj, token)
    raise SelectorError(f"Cannot resolve {token!r} on object of type {type(obj).__name__}")


def resolve_selector(root: dict[str, Any], selector: str) -> Any:
    current: Any = root
    for token in selector.split("."):
        if not token:
            raise SelectorError(f"Empty token in selector {selector!r}")
        current = _get_child(current, token)
    return current


def zero_anchor(value: Any) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.sum() * 0.0
    if isinstance(value, dict):
        anchors = [zero_anchor(v) for v in value.values()]
    elif isinstance(value, (tuple, list)):
        anchors = [zero_anchor(v) for v in value]
    else:
        anchors = []
    if not anchors:
        return torch.zeros(())
    total = anchors[0]
    for item in anchors[1:]:
        total = total + item.to(total.device)
    return total


def tensor_summary(t: torch.Tensor) -> dict[str, Any]:
    return {
        "shape": list(t.shape),
        "dtype": str(t.dtype).replace("torch.", ""),
        "device": str(t.device),
        "requires_grad": bool(t.requires_grad),
    }
