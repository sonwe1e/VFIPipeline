from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import torch
from torch import nn


def _unwrap(model: nn.Module) -> nn.Module:
    return model.module if hasattr(model, "module") else model


class CheckpointManager:
    def __init__(self, run_dir: Path, keep_last: int = 3, monitor: str = "val/psnr_frame", mode: str = "max") -> None:
        self.dir = run_dir / "checkpoints"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.keep_last = keep_last
        self.monitor = monitor
        self.mode = mode
        self.best_value: float | None = None
        self.best_checkpoint: str | None = None
        self.last_checkpoint: str | None = None
        self.history: list[Path] = []

    def save(
        self,
        name: str,
        model: nn.Module,
        optimizer: torch.optim.Optimizer | None,
        scheduler: Any,
        scaler: Any,
        ema: Any,
        state: dict[str, Any],
        metric: float | None = None,
    ) -> Path:
        path = self.dir / name
        removed: list[Path] = []
        self.last_checkpoint = name
        if name.startswith("step_"):
            self.history.append(path)
            removed = self._trim_history()
        best_updated = metric is not None and self._is_better(metric)
        if best_updated:
            self.best_value = metric
            self.best_checkpoint = name
        payload = {
            "model": _unwrap(model).state_dict(),
            "optimizer": optimizer.state_dict() if optimizer is not None else None,
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "scaler": scaler.state_dict() if scaler is not None else None,
            "ema": ema.state_dict() if ema is not None else None,
            "state": state,
            "checkpoint_metadata": self._metadata_dict(),
        }
        self._atomic_save(payload, path)
        last = self.dir / "last.ckpt"
        self._atomic_copy(path, last)
        if best_updated:
            self._atomic_copy(path, self.dir / "best.ckpt")
        for old in removed:
            if old.exists():
                old.unlink()
        self._save_metadata()
        return path

    def load(
        self,
        path: str | Path,
        model: nn.Module,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: Any = None,
        scaler: Any = None,
        ema: Any = None,
        weights_only: bool = False,
        map_location: str | torch.device = "cpu",
    ) -> dict[str, Any]:
        payload = torch.load(path, map_location=map_location, weights_only=False)
        _unwrap(model).load_state_dict(payload["model"])
        if weights_only:
            return {}
        self._restore_metadata(payload.get("checkpoint_metadata"), Path(path).parent)
        if optimizer is not None and payload.get("optimizer") is not None:
            optimizer.load_state_dict(payload["optimizer"])
        if scheduler is not None and payload.get("scheduler") is not None:
            scheduler.load_state_dict(payload["scheduler"])
        if scaler is not None and payload.get("scaler") is not None:
            scaler.load_state_dict(payload["scaler"])
        if ema is not None and payload.get("ema") is not None:
            ema.load_state_dict(payload["ema"])
        return dict(payload.get("state", {}))

    def _is_better(self, value: float) -> bool:
        if self.best_value is None:
            return True
        return value > self.best_value if self.mode == "max" else value < self.best_value

    def _trim_history(self) -> list[Path]:
        removed: list[Path] = []
        while len(self.history) > self.keep_last:
            removed.append(self.history.pop(0))
        return removed

    def _metadata_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "best_value": self.best_value,
            "best_checkpoint": self.best_checkpoint,
            "last_checkpoint": self.last_checkpoint,
            "history": [path.name for path in self.history],
            "keep_last": self.keep_last,
            "monitor": self.monitor,
            "mode": self.mode,
        }

    def _save_metadata(self) -> None:
        self._atomic_write_json(self._metadata_dict(), self.dir / "checkpoint_meta.json")

    def _restore_metadata(self, metadata: dict[str, Any] | None, source_dir: Path) -> None:
        if metadata is None:
            metadata = self._read_metadata_file(source_dir)
        if not metadata:
            return
        self.best_value = metadata.get("best_value")
        self.best_checkpoint = metadata.get("best_checkpoint")
        self.last_checkpoint = metadata.get("last_checkpoint")
        if source_dir.resolve() != self.dir.resolve():
            self.history = []
            return
        history = []
        for name in metadata.get("history", []):
            if isinstance(name, str):
                path = self.dir / name
                if path.exists():
                    history.append(path)
        self.history = history[-self.keep_last :]

    @staticmethod
    def _read_metadata_file(source_dir: Path) -> dict[str, Any] | None:
        path = source_dir / "checkpoint_meta.json"
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def _atomic_save(payload: dict[str, Any], path: Path) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        try:
            torch.save(payload, tmp)
            tmp.replace(path)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise

    @staticmethod
    def _atomic_copy(src: Path, dst: Path) -> None:
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        try:
            shutil.copy2(src, tmp)
            tmp.replace(dst)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise

    @staticmethod
    def _atomic_write_json(payload: dict[str, Any], path: Path) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        try:
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            tmp.replace(path)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise


IGNORED_RESUME_CONFIG_PATHS = {
    "trainer.resume",
    "trainer.weights_only",
    "trainer.max_steps",
    "logging.run_name",
    "logging.run_root",
}


def diff_configs(saved: dict[str, Any], current: dict[str, Any]) -> list[str]:
    diffs: list[str] = []
    _diff_recursive(saved, current, "", diffs)
    return diffs


def _diff_recursive(saved: Any, current: Any, path: str, diffs: list[str]) -> None:
    if path in IGNORED_RESUME_CONFIG_PATHS:
        return
    if isinstance(saved, dict) and isinstance(current, dict):
        keys = sorted(set(saved) | set(current))
        for key in keys:
            child_path = f"{path}.{key}" if path else key
            if child_path in IGNORED_RESUME_CONFIG_PATHS:
                continue
            if key not in saved:
                diffs.append(f"{child_path}: added in current config")
            elif key not in current:
                diffs.append(f"{child_path}: missing in current config")
            else:
                _diff_recursive(saved[key], current[key], child_path, diffs)
        return
    if saved != current:
        diffs.append(f"{path}: checkpoint={saved!r} current={current!r}")
