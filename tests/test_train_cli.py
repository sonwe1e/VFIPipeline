from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

from PIL import Image
import pytest
import torch
import yaml

from vfipipeline.config import load_config
from vfipipeline.config.schema import SourceConfig
from vfipipeline.data.manifest import build_manifest


def _write_frame(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (12, 12), color=color).save(path)


def test_train_cli_smoke_writes_expected_run_artifacts(tmp_path):
    cfg = load_config("configs/smoke.yaml")
    cfg.logging.run_root = str(tmp_path / "train_runs")
    cfg.logging.run_name = "cli_smoke"
    cfg.trainer.max_steps = 1
    cfg.trainer.log_interval = 1000
    cfg.trainer.val_interval = 1000
    cfg.trainer.checkpoint_interval = 1000
    cfg.trainer.test_interval = 0
    cfg.trainer.test_at_end = False
    cfg.logging.visual_interval = 1000
    config_path = tmp_path / "cli_smoke.yaml"
    config_path.write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False), encoding="utf-8")

    result = subprocess.run(
        [sys.executable, "-m", "vfipipeline.train", "--config", str(config_path)],
        cwd=Path(__file__).resolve().parents[1],
        text=True,
        capture_output=True,
        timeout=60,
    )

    assert result.returncode == 0, result.stderr
    run_dirs = list((tmp_path / "train_runs").glob("*_cli_smoke"))
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]
    assert (run_dir / "resolved_config.yaml").exists()
    assert (run_dir / "metrics.jsonl").exists()
    assert (run_dir / "checkpoints" / "final.ckpt").exists()
    assert (run_dir / "checkpoints" / "last.ckpt").exists()
    run_info = json.loads((run_dir / "artifacts" / "run_info.json").read_text(encoding="utf-8"))
    assert run_info["mode"] == "train"
    assert run_info["config_path"] == str(config_path)
    run_summary = json.loads((run_dir / "artifacts" / "run_summary.json").read_text(encoding="utf-8"))
    assert run_summary["dataloader_step"] == 1
    assert run_summary["optimizer_step"] == 1


def test_train_cli_rejects_bad_override_without_traceback_or_artifacts(tmp_path):
    cfg = load_config("configs/smoke.yaml")
    cfg.logging.run_root = str(tmp_path / "train_runs")
    config_path = tmp_path / "bad_override.yaml"
    config_path.write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False), encoding="utf-8")

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "vfipipeline.train",
            "--config",
            str(config_path),
            "trainer.max_steps.foo=1",
        ],
        cwd=Path(__file__).resolve().parents[1],
        text=True,
        capture_output=True,
        timeout=60,
    )

    assert result.returncode != 0
    assert "Override 'trainer.max_steps.foo=1' cannot assign into scalar at trainer.max_steps" in result.stderr
    assert "Traceback" not in result.stderr
    assert not list((tmp_path / "train_runs").glob("*"))


@pytest.mark.parametrize(
    ("field", "context"),
    [
        ("train_sources", "data.train_sources"),
        ("val_sources", "data.val_sources"),
        ("test_sources", "data.test_sources"),
    ],
)
def test_train_cli_rejects_missing_source_manifest_before_artifacts(tmp_path, field, context):
    cfg = load_config("configs/smoke.yaml")
    cfg.logging.run_root = str(tmp_path / "train_runs")
    setattr(cfg.data, field, [SourceConfig(name="missing", manifest=str(tmp_path / f"{field}.json"), weight=1.0)])
    config_path = tmp_path / f"{field}.yaml"
    config_path.write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False), encoding="utf-8")

    result = subprocess.run(
        [sys.executable, "-m", "vfipipeline.train", "--config", str(config_path)],
        cwd=Path(__file__).resolve().parents[1],
        text=True,
        capture_output=True,
        timeout=60,
    )

    assert result.returncode != 0
    assert f"{context} source 'missing' manifest does not exist" in result.stderr
    assert not list((tmp_path / "train_runs").glob("*"))


def test_train_cli_rejects_unloadable_source_manifest_before_artifacts(tmp_path):
    manifest = tmp_path / "bad_manifest.json"
    manifest.write_text("{not json", encoding="utf-8")
    cfg = load_config("configs/smoke.yaml")
    cfg.logging.run_root = str(tmp_path / "train_runs")
    cfg.data.train_sources = [SourceConfig(name="bad", manifest=str(manifest), weight=1.0)]
    config_path = tmp_path / "bad_manifest.yaml"
    config_path.write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False), encoding="utf-8")

    result = subprocess.run(
        [sys.executable, "-m", "vfipipeline.train", "--config", str(config_path)],
        cwd=Path(__file__).resolve().parents[1],
        text=True,
        capture_output=True,
        timeout=60,
    )

    assert result.returncode != 0
    assert "data.train_sources source 'bad' manifest cannot be loaded" in result.stderr
    assert not list((tmp_path / "train_runs").glob("*"))


def test_train_cli_rejects_source_name_mismatch_before_artifacts(tmp_path):
    scene = tmp_path / "data" / "GameTrain" / "scene1"
    for frame in range(3):
        _write_frame(scene / f"clip_{frame:05d}.png", (frame, 2, 3))
    manifest = tmp_path / "train.json"
    build_manifest([{"name": "actual", "glob": str(scene)}], manifest)

    cfg = load_config("configs/smoke.yaml")
    cfg.logging.run_root = str(tmp_path / "train_runs")
    cfg.data.train_sources = [SourceConfig(name="configured", manifest=str(manifest), weight=1.0)]
    config_path = tmp_path / "source_mismatch.yaml"
    config_path.write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False), encoding="utf-8")

    result = subprocess.run(
        [sys.executable, "-m", "vfipipeline.train", "--config", str(config_path)],
        cwd=Path(__file__).resolve().parents[1],
        text=True,
        capture_output=True,
        timeout=60,
    )

    assert result.returncode != 0
    assert "data.train_sources source 'configured' has no clips in manifest" in result.stderr
    assert "available manifest sources: ['actual']" in result.stderr
    assert not list((tmp_path / "train_runs").glob("*"))


def test_train_cli_rejects_split_overlap_before_artifacts(tmp_path):
    scene = tmp_path / "data" / "GameA" / "scene1"
    for frame in range(4):
        _write_frame(scene / f"clip_{frame:05d}.png", (frame, 2, 3))
    train_manifest = tmp_path / "train.json"
    val_manifest = tmp_path / "val.json"
    build_manifest([{"name": "train", "glob": str(scene)}], train_manifest)
    build_manifest([{"name": "val", "glob": str(scene)}], val_manifest)

    cfg = load_config("configs/smoke.yaml")
    cfg.logging.run_root = str(tmp_path / "train_runs")
    cfg.data.train_sources = [SourceConfig(name="train", manifest=str(train_manifest), weight=1.0)]
    cfg.data.val_sources = [SourceConfig(name="val", manifest=str(val_manifest), weight=1.0)]
    cfg.data.split_overlap_policy = "error"
    config_path = tmp_path / "split_overlap.yaml"
    config_path.write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False), encoding="utf-8")

    result = subprocess.run(
        [sys.executable, "-m", "vfipipeline.train", "--config", str(config_path)],
        cwd=Path(__file__).resolve().parents[1],
        text=True,
        capture_output=True,
        timeout=60,
    )

    assert result.returncode != 0
    assert "manifest split overlap detected" in result.stderr
    assert "train/val share" in result.stderr
    assert not list((tmp_path / "train_runs").glob("*"))


def test_train_cli_rejects_missing_resume_checkpoint_before_artifacts(tmp_path):
    cfg = load_config("configs/smoke.yaml")
    cfg.logging.run_root = str(tmp_path / "train_runs")
    cfg.trainer.resume = str(tmp_path / "missing.ckpt")
    config_path = tmp_path / "resume_missing.yaml"
    config_path.write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False), encoding="utf-8")

    result = subprocess.run(
        [sys.executable, "-m", "vfipipeline.train", "--config", str(config_path)],
        cwd=Path(__file__).resolve().parents[1],
        text=True,
        capture_output=True,
        timeout=60,
    )

    assert result.returncode != 0
    assert "trainer.resume checkpoint does not exist" in result.stderr
    assert not list((tmp_path / "train_runs").glob("*"))


def test_train_cli_rejects_unloadable_resume_checkpoint_before_artifacts(tmp_path):
    checkpoint = tmp_path / "bad.ckpt"
    checkpoint.write_bytes(b"not a real checkpoint")
    cfg = load_config("configs/smoke.yaml")
    cfg.logging.run_root = str(tmp_path / "train_runs")
    cfg.trainer.resume = str(checkpoint)
    config_path = tmp_path / "resume_bad.yaml"
    config_path.write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False), encoding="utf-8")

    result = subprocess.run(
        [sys.executable, "-m", "vfipipeline.train", "--config", str(config_path)],
        cwd=Path(__file__).resolve().parents[1],
        text=True,
        capture_output=True,
        timeout=60,
    )

    assert result.returncode != 0
    assert "trainer.resume checkpoint cannot be loaded" in result.stderr
    assert not list((tmp_path / "train_runs").glob("*"))


def test_train_cli_rejects_resume_config_diff_before_artifacts(tmp_path):
    checkpoint = tmp_path / "config_diff.ckpt"
    saved_cfg = load_config("configs/smoke.yaml").to_dict()
    saved_cfg["optimizer"]["lr"] = 0.12345
    torch.save({"model": {}, "state": {"config": saved_cfg}}, checkpoint)

    cfg = load_config("configs/smoke.yaml")
    cfg.logging.run_root = str(tmp_path / "train_runs")
    cfg.trainer.resume = str(checkpoint)
    config_path = tmp_path / "resume_config_diff.yaml"
    config_path.write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False), encoding="utf-8")

    result = subprocess.run(
        [sys.executable, "-m", "vfipipeline.train", "--config", str(config_path)],
        cwd=Path(__file__).resolve().parents[1],
        text=True,
        capture_output=True,
        timeout=60,
    )

    assert result.returncode != 0
    assert "trainer.resume checkpoint config differs from current config" in result.stderr
    assert "optimizer.lr" in result.stderr
    assert not list((tmp_path / "train_runs").glob("*"))
