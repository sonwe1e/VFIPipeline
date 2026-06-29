from pathlib import Path
import json
import subprocess
import sys

from PIL import Image
import pytest
import torch
import yaml

from vfipipeline.config import load_config
from vfipipeline.config.schema import SourceConfig
from vfipipeline.data.manifest import build_manifest
from vfipipeline.engine.trainer import Trainer


def _write_frame(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (12, 12), color=color).save(path)


def test_periodic_test_eval_writes_metrics(tmp_path):
    train_scene = tmp_path / "data" / "GameTrain" / "scene1"
    test_scene = tmp_path / "data" / "GameTest" / "scene1"
    for frame in range(4):
        _write_frame(train_scene / f"clip_{frame:05d}.png", (frame, 2, 3))
        _write_frame(test_scene / f"clip_{frame:05d}.png", (4, frame, 6))

    train_manifest = tmp_path / "train.json"
    test_manifest = tmp_path / "test.json"
    build_manifest([{"name": "train", "glob": str(train_scene)}], train_manifest)
    build_manifest([{"name": "test", "glob": str(test_scene)}], test_manifest)

    cfg = load_config("configs/smoke.yaml")
    cfg.data.train_sources = [SourceConfig(name="train", manifest=str(train_manifest), weight=1.0)]
    cfg.data.test_sources = [SourceConfig(name="test", manifest=str(test_manifest), weight=1.0)]
    cfg.data.samples_per_epoch = 4
    cfg.data.augmentation.enabled = False
    cfg.data.val_augmentation.enabled = False
    cfg.data.train_loader.batch_size_per_device = 1
    cfg.data.val_loader.batch_size_per_device = 1
    cfg.trainer.max_steps = 2
    cfg.trainer.test_interval = 1
    cfg.trainer.test_at_end = False
    cfg.trainer.val_interval = 100
    cfg.trainer.checkpoint_interval = 100
    cfg.logging.visual_interval = 100

    trainer = Trainer(cfg, tmp_path / "run")
    try:
        trainer.fit()
    finally:
        trainer.close()

    metrics = (tmp_path / "run" / "metrics.jsonl").read_text(encoding="utf-8")
    assert "test/psnr_frame" in metrics
    assert "test/psnr_video" in metrics
    assert "test/ssim_frame" in metrics
    assert (tmp_path / "run" / "metrics.csv").exists()
    assert (tmp_path / "run" / "artifacts" / "metrics_curves_latest.png").exists()
    assert list((tmp_path / "run").glob("test_worst_videos_by_metric_step_*.json"))


def test_val_checkpoint_uses_configured_monitor_metric(tmp_path):
    train_scene = tmp_path / "data" / "GameTrain" / "scene1"
    val_scene = tmp_path / "data" / "GameVal" / "scene1"
    for frame in range(4):
        _write_frame(train_scene / f"clip_{frame:05d}.png", (frame, 2, 3))
        _write_frame(val_scene / f"clip_{frame:05d}.png", (4, frame, 6))

    train_manifest = tmp_path / "train.json"
    val_manifest = tmp_path / "val.json"
    build_manifest([{"name": "train", "glob": str(train_scene)}], train_manifest)
    build_manifest([{"name": "val", "glob": str(val_scene)}], val_manifest)

    cfg = load_config("configs/smoke.yaml")
    cfg.data.train_sources = [SourceConfig(name="train", manifest=str(train_manifest), weight=1.0)]
    cfg.data.val_sources = [SourceConfig(name="val", manifest=str(val_manifest), weight=1.0)]
    cfg.data.samples_per_epoch = 2
    cfg.data.augmentation.enabled = False
    cfg.data.val_augmentation.enabled = False
    cfg.data.train_loader.batch_size_per_device = 1
    cfg.data.val_loader.batch_size_per_device = 1
    cfg.trainer.max_steps = 1
    cfg.trainer.val_interval = 1
    cfg.trainer.test_interval = 0
    cfg.trainer.test_at_end = False
    cfg.trainer.checkpoint_interval = 100
    cfg.logging.visual_interval = 100
    cfg.checkpoint.monitor = "val/charbonnier_frame"
    cfg.checkpoint.mode = "min"

    trainer = Trainer(cfg, tmp_path / "monitor_run")
    try:
        trainer.fit()
    finally:
        trainer.close()

    metric_record = None
    for line in (tmp_path / "monitor_run" / "metrics.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if "val/charbonnier_frame" in record:
            metric_record = record
            break
    assert metric_record is not None

    metadata = json.loads((tmp_path / "monitor_run" / "checkpoints" / "checkpoint_meta.json").read_text(encoding="utf-8"))
    assert metadata["best_value"] == pytest.approx(metric_record["val/charbonnier_frame"])
    assert metadata["best_checkpoint"] == "step_00000001.ckpt"
    assert (tmp_path / "monitor_run" / "checkpoints" / "best.ckpt").exists()


def test_curve_interval_writes_latest_curve(tmp_path):
    cfg = load_config("configs/smoke.yaml")
    cfg.trainer.max_steps = 3
    cfg.trainer.val_interval = 100
    cfg.trainer.test_interval = 0
    cfg.trainer.test_at_end = False
    cfg.trainer.checkpoint_interval = 100
    cfg.logging.visual_interval = 100
    cfg.logging.curve_interval = 1

    trainer = Trainer(cfg, tmp_path / "curve_interval")
    try:
        trainer.fit()
    finally:
        trainer.close()

    assert (tmp_path / "curve_interval" / "artifacts" / "metrics_curves_latest.png").exists()


def test_evaluate_cli_writes_test_summary(tmp_path):
    train_scene = tmp_path / "data" / "GameTrain" / "scene1"
    test_scene = tmp_path / "data" / "GameTest" / "scene1"
    for frame in range(4):
        _write_frame(train_scene / f"clip_{frame:05d}.png", (frame, 2, 3))
        _write_frame(test_scene / f"clip_{frame:05d}.png", (4, frame, 6))

    train_manifest = tmp_path / "train.json"
    test_manifest = tmp_path / "test.json"
    build_manifest([{"name": "train", "glob": str(train_scene)}], train_manifest)
    build_manifest([{"name": "test", "glob": str(test_scene)}], test_manifest)

    cfg = load_config("configs/smoke.yaml")
    cfg.data.train_sources = [SourceConfig(name="train", manifest=str(train_manifest), weight=1.0)]
    cfg.data.test_sources = [SourceConfig(name="test", manifest=str(test_manifest), weight=1.0)]
    cfg.data.samples_per_epoch = 4
    cfg.data.augmentation.enabled = False
    cfg.data.val_augmentation.enabled = False
    cfg.data.train_loader.batch_size_per_device = 1
    cfg.data.val_loader.batch_size_per_device = 1
    cfg.trainer.max_steps = 1
    cfg.trainer.test_interval = 0
    cfg.trainer.test_at_end = False
    cfg.trainer.val_interval = 100
    cfg.trainer.checkpoint_interval = 100
    cfg.logging.visual_interval = 100
    cfg.logging.run_root = str(tmp_path / "eval_runs")

    trainer = Trainer(cfg, tmp_path / "train_run")
    try:
        trainer.fit()
    finally:
        trainer.close()

    config_path = tmp_path / "eval_config.yaml"
    config_path.write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False), encoding="utf-8")
    checkpoint = tmp_path / "train_run" / "checkpoints" / "final.ckpt"
    result = subprocess.run(
        [sys.executable, "-m", "vfipipeline.evaluate", "--config", str(config_path), "--checkpoint", str(checkpoint), "--split", "test"],
        cwd=Path(__file__).resolve().parents[1],
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr

    summaries = list((tmp_path / "eval_runs").glob("*_eval_test/test_summary.json"))
    assert len(summaries) == 1
    summary = json.loads(summaries[0].read_text(encoding="utf-8"))
    assert "psnr_frame" in summary
    assert summary["record_count"] == 2
    assert summary["video_count"] == 1
    assert summary["game_count"] == 1
    metrics = summaries[0].with_name("metrics.jsonl").read_text(encoding="utf-8")
    assert "test/psnr_frame" in metrics
    assert list(summaries[0].parent.glob("test_worst_videos_step_*.json"))
    assert list(summaries[0].parent.glob("test_worst_videos_by_metric_step_*.json"))


def test_evaluate_cli_rejects_missing_split_sources_before_artifacts(tmp_path):
    cfg = load_config("configs/smoke.yaml")
    cfg.logging.run_root = str(tmp_path / "eval_runs")
    cfg.data.test_sources = []
    config_path = tmp_path / "eval_config.yaml"
    config_path.write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False), encoding="utf-8")

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "vfipipeline.evaluate",
            "--config",
            str(config_path),
            "--checkpoint",
            str(tmp_path / "missing.ckpt"),
            "--split",
            "test",
        ],
        cwd=Path(__file__).resolve().parents[1],
        text=True,
        capture_output=True,
        timeout=60,
    )

    assert result.returncode != 0
    assert "data.test_sources is empty" in result.stderr
    assert not list((tmp_path / "eval_runs").glob("*_eval_test"))


def test_evaluate_cli_rejects_missing_checkpoint_before_artifacts(tmp_path):
    test_scene = tmp_path / "data" / "GameTest" / "scene1"
    for frame in range(3):
        _write_frame(test_scene / f"clip_{frame:05d}.png", (4, frame, 6))
    test_manifest = tmp_path / "test.json"
    build_manifest([{"name": "test", "glob": str(test_scene)}], test_manifest)

    cfg = load_config("configs/smoke.yaml")
    cfg.data.test_sources = [SourceConfig(name="test", manifest=str(test_manifest), weight=1.0)]
    cfg.logging.run_root = str(tmp_path / "eval_runs")
    config_path = tmp_path / "eval_config.yaml"
    config_path.write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False), encoding="utf-8")

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "vfipipeline.evaluate",
            "--config",
            str(config_path),
            "--checkpoint",
            str(tmp_path / "missing.ckpt"),
            "--split",
            "test",
        ],
        cwd=Path(__file__).resolve().parents[1],
        text=True,
        capture_output=True,
        timeout=60,
    )

    assert result.returncode != 0
    assert "checkpoint does not exist" in result.stderr
    assert not list((tmp_path / "eval_runs").glob("*_eval_test"))


def test_evaluate_cli_rejects_unloadable_checkpoint_before_artifacts(tmp_path):
    test_scene = tmp_path / "data" / "GameTest" / "scene1"
    for frame in range(3):
        _write_frame(test_scene / f"clip_{frame:05d}.png", (4, frame, 6))
    test_manifest = tmp_path / "test.json"
    build_manifest([{"name": "test", "glob": str(test_scene)}], test_manifest)

    cfg = load_config("configs/smoke.yaml")
    cfg.data.test_sources = [SourceConfig(name="test", manifest=str(test_manifest), weight=1.0)]
    cfg.logging.run_root = str(tmp_path / "eval_runs")
    config_path = tmp_path / "eval_config.yaml"
    config_path.write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False), encoding="utf-8")
    checkpoint = tmp_path / "bad.ckpt"
    checkpoint.write_bytes(b"not a real checkpoint")

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "vfipipeline.evaluate",
            "--config",
            str(config_path),
            "--checkpoint",
            str(checkpoint),
            "--split",
            "test",
        ],
        cwd=Path(__file__).resolve().parents[1],
        text=True,
        capture_output=True,
        timeout=60,
    )

    assert result.returncode != 0
    assert "checkpoint cannot be loaded" in result.stderr
    assert not list((tmp_path / "eval_runs").glob("*_eval_test"))


def test_evaluate_cli_rejects_missing_manifest_before_artifacts(tmp_path):
    cfg = load_config("configs/smoke.yaml")
    cfg.data.test_sources = [SourceConfig(name="test", manifest=str(tmp_path / "missing_manifest.json"), weight=1.0)]
    cfg.logging.run_root = str(tmp_path / "eval_runs")
    config_path = tmp_path / "eval_config.yaml"
    config_path.write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False), encoding="utf-8")
    checkpoint = tmp_path / "exists.ckpt"
    checkpoint.write_bytes(b"not a real checkpoint")

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "vfipipeline.evaluate",
            "--config",
            str(config_path),
            "--checkpoint",
            str(checkpoint),
            "--split",
            "test",
        ],
        cwd=Path(__file__).resolve().parents[1],
        text=True,
        capture_output=True,
        timeout=60,
    )

    assert result.returncode != 0
    assert "manifest does not exist" in result.stderr
    assert not list((tmp_path / "eval_runs").glob("*_eval_test"))


def test_evaluate_cli_rejects_unloadable_manifest_before_artifacts(tmp_path):
    manifest = tmp_path / "bad_manifest.json"
    manifest.write_text("{not json", encoding="utf-8")
    cfg = load_config("configs/smoke.yaml")
    cfg.data.test_sources = [SourceConfig(name="bad", manifest=str(manifest), weight=1.0)]
    cfg.logging.run_root = str(tmp_path / "eval_runs")
    config_path = tmp_path / "eval_config.yaml"
    config_path.write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False), encoding="utf-8")
    checkpoint = tmp_path / "exists.ckpt"
    checkpoint.write_bytes(b"not a real checkpoint")

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "vfipipeline.evaluate",
            "--config",
            str(config_path),
            "--checkpoint",
            str(checkpoint),
            "--split",
            "test",
        ],
        cwd=Path(__file__).resolve().parents[1],
        text=True,
        capture_output=True,
        timeout=60,
    )

    assert result.returncode != 0
    assert "data.test_sources source 'bad' manifest cannot be loaded" in result.stderr
    assert not list((tmp_path / "eval_runs").glob("*_eval_test"))


def test_evaluate_cli_rejects_source_name_mismatch_before_artifacts(tmp_path):
    test_scene = tmp_path / "data" / "GameTest" / "scene1"
    for frame in range(3):
        _write_frame(test_scene / f"clip_{frame:05d}.png", (4, frame, 6))
    manifest = tmp_path / "test.json"
    build_manifest([{"name": "actual", "glob": str(test_scene)}], manifest)

    cfg = load_config("configs/smoke.yaml")
    cfg.data.test_sources = [SourceConfig(name="configured", manifest=str(manifest), weight=1.0)]
    cfg.logging.run_root = str(tmp_path / "eval_runs")
    config_path = tmp_path / "eval_config.yaml"
    config_path.write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False), encoding="utf-8")
    checkpoint = tmp_path / "exists.ckpt"
    checkpoint.write_bytes(b"not a real checkpoint")

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "vfipipeline.evaluate",
            "--config",
            str(config_path),
            "--checkpoint",
            str(checkpoint),
            "--split",
            "test",
        ],
        cwd=Path(__file__).resolve().parents[1],
        text=True,
        capture_output=True,
        timeout=60,
    )

    assert result.returncode != 0
    assert "data.test_sources source 'configured' has no clips in manifest" in result.stderr
    assert "available manifest sources: ['actual']" in result.stderr
    assert not list((tmp_path / "eval_runs").glob("*_eval_test"))


def test_evaluate_cli_rejects_split_overlap_before_artifacts(tmp_path):
    scene = tmp_path / "data" / "GameShared" / "scene1"
    for frame in range(3):
        _write_frame(scene / f"clip_{frame:05d}.png", (frame, 2, 3))
    train_manifest = tmp_path / "train.json"
    test_manifest = tmp_path / "test.json"
    build_manifest([{"name": "train", "glob": str(scene)}], train_manifest)
    build_manifest([{"name": "test", "glob": str(scene)}], test_manifest)

    checkpoint = tmp_path / "loadable.ckpt"
    torch.save({"model": {}}, checkpoint)
    cfg = load_config("configs/smoke.yaml")
    cfg.data.train_sources = [SourceConfig(name="train", manifest=str(train_manifest), weight=1.0)]
    cfg.data.test_sources = [SourceConfig(name="test", manifest=str(test_manifest), weight=1.0)]
    cfg.data.split_overlap_policy = "error"
    cfg.logging.run_root = str(tmp_path / "eval_runs")
    config_path = tmp_path / "eval_overlap.yaml"
    config_path.write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False), encoding="utf-8")

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "vfipipeline.evaluate",
            "--config",
            str(config_path),
            "--checkpoint",
            str(checkpoint),
            "--split",
            "test",
        ],
        cwd=Path(__file__).resolve().parents[1],
        text=True,
        capture_output=True,
        timeout=60,
    )

    assert result.returncode != 0
    assert "manifest split overlap detected" in result.stderr
    assert "train/test share" in result.stderr
    assert not list((tmp_path / "eval_runs").glob("*_eval_test"))


def test_fixed_eval_sample_visualization_writes_raw_outputs(tmp_path):
    cfg = load_config("configs/smoke.yaml")
    cfg.trainer.max_steps = 0
    cfg.logging.fixed_val_sample_ids = ["synthetic-000000"]
    trainer = Trainer(cfg, tmp_path / "fixed_visual")
    try:
        loader, _ = trainer._build_loader(train=False)
        trainer.evaluate("val", loader)
    finally:
        trainer.close()

    raw_root = tmp_path / "fixed_visual" / "visuals" / "raw"
    assert list(raw_root.glob("val_sample_synthetic-000000_step_00000000/pred.png"))
    assert list(raw_root.glob("val_sample_synthetic-000000_step_00000000/flowt_0.png"))


def test_train_metrics_report_placeholder_load_errors(tmp_path):
    scene = tmp_path / "data" / "GameTrain" / "scene1"
    for frame in range(3):
        _write_frame(scene / f"clip_{frame:05d}.png", (frame, 2, 3))
    manifest = tmp_path / "train.json"
    build_manifest([{"name": "train", "glob": str(scene)}], manifest)
    (scene / "clip_00001.png").unlink()

    cfg = load_config("configs/smoke.yaml")
    cfg.data.train_sources = [SourceConfig(name="train", manifest=str(manifest), weight=1.0)]
    cfg.data.sample_error_policy = "placeholder"
    cfg.data.samples_per_epoch = 1
    cfg.data.augmentation.enabled = False
    cfg.data.train_loader.batch_size_per_device = 1
    cfg.trainer.max_steps = 1
    cfg.trainer.val_interval = 100
    cfg.trainer.test_interval = 0
    cfg.trainer.test_at_end = False
    cfg.trainer.checkpoint_interval = 100
    cfg.logging.visual_interval = 100

    trainer = Trainer(cfg, tmp_path / "placeholder_train")
    try:
        trainer.fit()
    finally:
        trainer.close()

    metrics = (tmp_path / "placeholder_train" / "metrics.jsonl").read_text(encoding="utf-8")
    assert '"train/load_error_samples": 1.0' in metrics
    assert '"train/load_error_frames": 1.0' in metrics


def test_train_placeholder_load_error_threshold_aborts(tmp_path):
    scene = tmp_path / "data" / "GameTrain" / "scene1"
    for frame in range(3):
        _write_frame(scene / f"clip_{frame:05d}.png", (frame, 2, 3))
    manifest = tmp_path / "train.json"
    build_manifest([{"name": "train", "glob": str(scene)}], manifest)
    (scene / "clip_00001.png").unlink()

    cfg = load_config("configs/smoke.yaml")
    cfg.data.train_sources = [SourceConfig(name="train", manifest=str(manifest), weight=1.0)]
    cfg.data.sample_error_policy = "placeholder"
    cfg.data.max_train_load_error_sample_ratio = 0.0
    cfg.data.samples_per_epoch = 1
    cfg.data.augmentation.enabled = False
    cfg.data.train_loader.batch_size_per_device = 1
    cfg.trainer.max_steps = 1
    cfg.trainer.val_interval = 100
    cfg.trainer.test_interval = 0
    cfg.trainer.test_at_end = False
    cfg.trainer.checkpoint_interval = 100
    cfg.logging.visual_interval = 100

    trainer = Trainer(cfg, tmp_path / "placeholder_train_abort")
    try:
        with pytest.raises(RuntimeError, match="train load-error sample ratio exceeded"):
            trainer.fit()
    finally:
        trainer.close()


def test_eval_summary_reports_placeholder_load_errors(tmp_path):
    scene = tmp_path / "data" / "GameTest" / "scene1"
    for frame in range(3):
        _write_frame(scene / f"clip_{frame:05d}.png", (4, frame, 6))
    manifest = tmp_path / "test.json"
    build_manifest([{"name": "test", "glob": str(scene)}], manifest)
    (scene / "clip_00001.png").unlink()

    cfg = load_config("configs/smoke.yaml")
    cfg.data.test_sources = [SourceConfig(name="test", manifest=str(manifest), weight=1.0)]
    cfg.data.sample_error_policy = "placeholder"
    cfg.data.val_augmentation.enabled = False
    cfg.data.val_loader.batch_size_per_device = 1
    cfg.logging.visual_interval = 100

    trainer = Trainer(cfg, tmp_path / "placeholder_eval")
    try:
        loader, _ = trainer._build_loader(train=False, split="test")
        summary = trainer.evaluate("test", loader)
    finally:
        trainer.close()

    assert summary["load_error_sample_frame"] == 1.0
    assert summary["load_error_frames_frame"] == 1.0
    metrics = (tmp_path / "placeholder_eval" / "metrics.jsonl").read_text(encoding="utf-8")
    assert "test/load_error_sample_frame" in metrics


def test_eval_placeholder_load_error_threshold_aborts(tmp_path):
    scene = tmp_path / "data" / "GameTest" / "scene1"
    for frame in range(3):
        _write_frame(scene / f"clip_{frame:05d}.png", (4, frame, 6))
    manifest = tmp_path / "test.json"
    build_manifest([{"name": "test", "glob": str(scene)}], manifest)
    (scene / "clip_00001.png").unlink()

    cfg = load_config("configs/smoke.yaml")
    cfg.data.test_sources = [SourceConfig(name="test", manifest=str(manifest), weight=1.0)]
    cfg.data.sample_error_policy = "placeholder"
    cfg.data.max_eval_load_error_sample_ratio = 0.0
    cfg.data.val_augmentation.enabled = False
    cfg.data.val_loader.batch_size_per_device = 1
    cfg.logging.visual_interval = 100

    trainer = Trainer(cfg, tmp_path / "placeholder_eval_abort")
    try:
        loader, _ = trainer._build_loader(train=False, split="test")
        with pytest.raises(RuntimeError, match="test load-error sample ratio exceeded"):
            trainer.evaluate("test", loader)
    finally:
        trainer.close()
