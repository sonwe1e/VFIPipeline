from __future__ import annotations

from dataclasses import asdict, is_dataclass
from collections.abc import Mapping
from typing import Any

import torch


class DefaultOutputAdapter:
    """Normalize arbitrary model output into semantic dict-of-dicts."""

    def __call__(self, output: Any) -> dict[str, dict[str, Any]]:
        if isinstance(output, torch.Tensor):
            return {"scale1": {"imgt_pred": output}}
        if is_dataclass(output):
            output = asdict(output)
        if isinstance(output, dict):
            return self._normalize_dict(output)
        if isinstance(output, tuple):
            if len(output) == 1:
                return self(output[0])
            return {f"scale{i + 1}": {"imgt_pred": item} for i, item in enumerate(output)}
        if hasattr(output, "__dict__"):
            return self._normalize_dict(vars(output))
        raise TypeError(f"Cannot adapt model output of type {type(output).__name__}")

    def _normalize_dict(self, value: dict[str, Any]) -> dict[str, dict[str, Any]]:
        if all(isinstance(v, dict) for v in value.values()):
            return {str(k): dict(v) for k, v in value.items()}
        if "imgt_pred" in value or any(isinstance(v, torch.Tensor) for v in value.values()):
            return {"scale1": value}
        return {str(k): {"value": v} for k, v in value.items()}


class StrictDictOutputAdapter:
    """Production adapter that requires semantic dict-of-dict model outputs."""

    def __call__(self, output: Any) -> dict[str, dict[str, Any]]:
        if not isinstance(output, Mapping):
            raise TypeError(
                "StrictDictOutputAdapter requires model output to be dict-like with semantic scale keys; "
                f"got {type(output).__name__}"
            )
        normalized: dict[str, dict[str, Any]] = {}
        for scale_key, values in output.items():
            if not isinstance(scale_key, str):
                raise TypeError(f"output scale key must be str, got {type(scale_key).__name__}")
            if not isinstance(values, Mapping):
                raise TypeError(
                    f"outputs.{scale_key} must be a dict of semantic tensor names, got {type(values).__name__}"
                )
            normalized[scale_key] = dict(values)
        if not normalized:
            raise ValueError("model output must contain at least one semantic scale")
        return normalized
