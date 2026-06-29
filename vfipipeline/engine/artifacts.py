from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch

from vfipipeline.config.schema import Config, SourceConfig
from vfipipeline.data.manifest import summarize_source_manifest

STEP_SEMANTICS = {
    "dataloader_step": "one DataLoader batch per rank; trainer.max_steps and periodic train/val/test/checkpoint/log intervals use this unit",
    "optimizer_step": "one optimizer update after gradient accumulation; optimizer_global_batch includes gradient_accumulation_steps",
    "global_step": "backward-compatible alias for dataloader_step",
}


def write_startup_artifacts(run_dir: Path, cfg: Config, mode: str, config_path: str, overrides: list[str]) -> None:
    artifacts = run_dir / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    _write_json(
        artifacts / "run_info.json",
        {
            "mode": mode,
            "config_path": config_path,
            "overrides": overrides,
            "created_at_unix": time.time(),
            "cwd": str(Path.cwd()),
            "python": sys.version,
            "platform": platform.platform(),
            "torch": {
                "version": torch.__version__,
                "cuda_available": torch.cuda.is_available(),
                "cuda_version": torch.version.cuda,
            },
            "runtime": cfg.runtime.__dict__,
            "worker_settings": _worker_settings(cfg),
            "step_semantics": _step_semantics(),
        },
    )
    _write_json(artifacts / "dependencies.json", _dependency_versions())
    git_info = _git_info()
    _write_json(artifacts / "git.json", {key: value for key, value in git_info.items() if key != "diff"})
    (artifacts / "git_diff.patch").write_text(str(git_info.get("diff", "")), encoding="utf-8")
    _write_json(artifacts / "manifest_summary.json", _manifest_summaries(cfg))


def write_run_summary(run_dir: Path, payload: dict[str, Any]) -> None:
    artifacts = run_dir / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    payload = dict(payload)
    payload.setdefault("step_semantics", _step_semantics())
    _write_json(artifacts / "run_summary.json", payload)


def _worker_settings(cfg: Config) -> dict[str, Any]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    dataloader_global_batch = cfg.data.train_loader.batch_size_per_device * world_size
    optimizer_global_batch = dataloader_global_batch * cfg.trainer.gradient_accumulation_steps
    return {
        "world_size": world_size,
        "train_loader": cfg.data.train_loader.__dict__,
        "val_loader": cfg.data.val_loader.__dict__,
        "gradient_accumulation_steps": cfg.trainer.gradient_accumulation_steps,
        "per_device_batch": cfg.data.train_loader.batch_size_per_device,
        "dataloader_global_batch": dataloader_global_batch,
        "optimizer_global_batch": optimizer_global_batch,
        "derived_global_batch": optimizer_global_batch,
        "source_weight_semantics": "target sampling shares",
        "train_sampling_replacement": cfg.data.sample_with_replacement,
    }


def _step_semantics() -> dict[str, str]:
    return dict(STEP_SEMANTICS)


def _dependency_versions() -> dict[str, str]:
    versions = {}
    for dist in importlib.metadata.distributions():
        name = dist.metadata.get("Name")
        if name:
            versions[name] = dist.version
    return dict(sorted(versions.items(), key=lambda item: item[0].lower()))


def _manifest_summaries(cfg: Config) -> dict[str, Any]:
    return {
        "train": _summarize_sources(cfg.data.train_sources),
        "val": _summarize_sources(cfg.data.val_sources),
        "test": _summarize_sources(cfg.data.test_sources),
    }


def _summarize_sources(sources: list[SourceConfig]) -> list[dict[str, Any]]:
    summaries = []
    for source in sources:
        try:
            summary = summarize_source_manifest(source)
        except Exception as exc:
            summary = {
                "configured_source": source.name,
                "manifest": source.manifest,
                "error": str(exc),
            }
        summaries.append(summary)
    return summaries


def _git_info() -> dict[str, Any]:
    return {
        "commit": _run_git(["rev-parse", "HEAD"]),
        "branch": _run_git(["branch", "--show-current"]),
        "status_short": _run_git(["status", "--short"]),
        "diff_stat": _run_git(["diff", "--stat"]),
        "diff": _run_git(["diff", "--"]),
    }


def _run_git(args: list[str]) -> str:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=Path.cwd(),
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            check=False,
            timeout=10,
        )
    except Exception as exc:
        return f"<git unavailable: {exc}>"
    if result.returncode != 0:
        return (result.stderr or "").strip()
    return (result.stdout or "").strip()


def _write_json(path: Path, payload: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)
