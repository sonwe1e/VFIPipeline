from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

from vfipipeline.config.schema import Config


def resolve_run_dir(cfg: Config, prefix: str = "") -> Path:
    override = os.environ.get("VFIPIPELINE_RUN_DIR")
    if override:
        return Path(override)
    if _uses_shared_ddp_dir(cfg):
        return _ddp_run_dir(cfg, prefix)
    base = _single_process_run_dir(cfg, prefix)
    return _first_available(base)


def create_run_dir(cfg: Config, prefix: str = "") -> Path:
    override = os.environ.get("VFIPIPELINE_RUN_DIR")
    if override:
        path = Path(override)
        path.mkdir(parents=True, exist_ok=True)
        return path
    if _uses_shared_ddp_dir(cfg):
        path = _ddp_run_dir(cfg, prefix)
        path.mkdir(parents=True, exist_ok=True)
        return path
    return _create_first_available(_single_process_run_dir(cfg, prefix))


def _uses_shared_ddp_dir(cfg: Config) -> bool:
    return int(os.environ.get("WORLD_SIZE", "1")) > 1 or cfg.runtime.ddp


def _ddp_run_dir(cfg: Config, prefix: str) -> Path:
    run_id = os.environ.get("VFIPIPELINE_RUN_ID") or os.environ.get("TORCHELASTIC_RUN_ID") or os.environ.get("MASTER_PORT") or "ddp"
    if run_id == "none":
        run_id = os.environ.get("MASTER_PORT", "ddp")
    return Path(cfg.logging.run_root) / _safe_name(f"{prefix}ddp_{run_id}_{cfg.logging.run_name}")


def _single_process_run_dir(cfg: Config, prefix: str) -> Path:
    return Path(cfg.logging.run_root) / _safe_name(f"{prefix}{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{cfg.logging.run_name}")


def _safe_name(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"-", "_", "."} else "_" for ch in value)


def _first_available(path: Path) -> Path:
    if not path.exists():
        return path
    for index in range(1, 1000):
        candidate = path.with_name(f"{path.name}_{index:03d}")
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"could not find an available run directory name for {path}")


def _create_first_available(path: Path) -> Path:
    candidates = [path] + [path.with_name(f"{path.name}_{index:03d}") for index in range(1, 1000)]
    for candidate in candidates:
        try:
            candidate.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            continue
        return candidate
    raise RuntimeError(f"could not create an available run directory for {path}")
