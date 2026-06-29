from __future__ import annotations

import json
import os
import socket
from pathlib import Path

import pytest
import torch
from PIL import Image

from vfipipeline.config import load_config
from vfipipeline.config.schema import SourceConfig
from vfipipeline.data.manifest import build_manifest
from vfipipeline.engine.trainer import Trainer
from vfipipeline.losses import LossResult


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _write_frame(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (12, 12), color=color).save(path)


def _build_three_clip_manifest(tmp_path: Path, source: str, game: str) -> Path:
    scene = tmp_path / "data" / game / "scene1"
    for video in range(3):
        for frame in range(3):
            _write_frame(scene / f"video{video}_{frame:05d}.png", (video * 20, frame * 20, 7))
    manifest = tmp_path / f"{source}.json"
    built = build_manifest([{"name": source, "glob": str(scene)}], manifest)
    assert len(built.clips) == 3
    return manifest


class RankDependentFiniteLoss(torch.nn.Module):
    def __init__(self, rank: int) -> None:
        super().__init__()
        self.rank = rank

    def forward(self, root: dict, step: int, force_active: bool = False) -> LossResult:
        del step, force_active
        pred = root["outputs"]["scale1"]["imgt_pred"]
        value = float("nan") if self.rank == 1 else 1.0
        total = pred.sum() * 0.0 + value
        return LossResult(total=total, values={"rank_dependent": value}, anchors=pred.sum() * 0.0)


def _ddp_worker(rank: int, world_size: int, port: int, run_dir: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    cfg = load_config("configs/smoke.yaml")
    cfg.runtime.device = "cpu"
    cfg.runtime.ddp = True
    cfg.runtime.find_unused_parameters = True
    cfg.trainer.max_steps = 2
    cfg.trainer.val_interval = 100
    cfg.trainer.test_interval = 0
    cfg.trainer.checkpoint_interval = 100
    cfg.trainer.freeze_strategy = "auto"
    cfg.trainer.freeze_schedules = [{"patterns": ["flow.*"], "freeze_until_step": 2}]
    cfg.logging.visual_interval = 100
    cfg.logging.async_visual_queue = 1
    cfg.data.samples_per_epoch = 4
    cfg.data.train_loader.batch_size_per_device = 1
    cfg.data.train_loader.num_workers = 0
    cfg.data.val_loader.num_workers = 0

    trainer = Trainer(cfg, Path(run_dir))
    try:
        trainer.fit()
    finally:
        trainer.close()


def _ddp_fixed_visual_worker(rank: int, world_size: int, port: int, run_dir: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    cfg = load_config("configs/smoke.yaml")
    cfg.runtime.device = "cpu"
    cfg.runtime.ddp = True
    cfg.runtime.find_unused_parameters = True
    cfg.data.val_loader.batch_size_per_device = 1
    cfg.data.val_loader.num_workers = 0
    cfg.logging.fixed_val_sample_ids = ["synthetic-000001"]
    cfg.logging.async_visual_queue = 4

    trainer = Trainer(cfg, Path(run_dir))
    try:
        loader, _ = trainer._build_loader(train=False)
        trainer.evaluate("val", loader)
    finally:
        trainer.close()


def _ddp_load_error_threshold_worker(rank: int, world_size: int, port: int, run_dir: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    cfg = load_config("configs/smoke.yaml")
    cfg.runtime.device = "cpu"
    cfg.runtime.ddp = True
    cfg.runtime.find_unused_parameters = True
    cfg.data.max_train_load_error_sample_ratio = 0.25
    cfg.logging.async_visual_queue = 1
    trainer = Trainer(cfg, Path(run_dir))
    try:
        local_stats = {"load_error_samples": float(rank), "load_error_frames": float(rank)}
        fake_batch = {"meta": {"sample_id": [f"rank{rank}"]}}
        global_stats, total = trainer._global_train_load_error_stats(local_stats, fake_batch)
        message = ""
        try:
            trainer._check_train_load_error_ratio(global_stats, total)
        except RuntimeError as exc:
            message = str(exc)
        payload = {
            "rank": rank,
            "total": total,
            "load_error_samples": global_stats["load_error_samples"],
            "load_error_frames": global_stats["load_error_frames"],
            "message": message,
        }
        (Path(run_dir) / f"rank{rank}_load_error_threshold.json").write_text(json.dumps(payload), encoding="utf-8")
    finally:
        trainer.close()


def _ddp_eval_worker(rank: int, world_size: int, port: int, run_dir: str, val_manifest: str, test_manifest: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    cfg = load_config("configs/smoke.yaml")
    cfg.runtime.device = "cpu"
    cfg.runtime.ddp = True
    cfg.runtime.find_unused_parameters = True
    cfg.data.val_sources = [SourceConfig(name="val", manifest=val_manifest, weight=1.0)]
    cfg.data.test_sources = [SourceConfig(name="test", manifest=test_manifest, weight=1.0)]
    cfg.data.samples_per_epoch = 2
    cfg.data.train_loader.batch_size_per_device = 1
    cfg.data.train_loader.num_workers = 0
    cfg.data.val_loader.batch_size_per_device = 1
    cfg.data.val_loader.num_workers = 0
    cfg.data.val_augmentation.enabled = False
    cfg.trainer.max_steps = 1
    cfg.trainer.val_interval = 1
    cfg.trainer.test_interval = 1
    cfg.trainer.test_at_end = False
    cfg.trainer.checkpoint_interval = 100
    cfg.logging.visual_interval = 100
    cfg.logging.async_visual_queue = 1

    trainer = Trainer(cfg, Path(run_dir))
    try:
        trainer.fit()
    finally:
        trainer.close()


def _ddp_non_finite_skip_worker(rank: int, world_size: int, port: int, run_dir: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    cfg = load_config("configs/smoke.yaml")
    cfg.runtime.device = "cpu"
    cfg.runtime.ddp = True
    cfg.runtime.find_unused_parameters = True
    cfg.trainer.max_steps = 1
    cfg.trainer.skip_non_finite = True
    cfg.data.samples_per_epoch = 2
    cfg.data.train_loader.batch_size_per_device = 1
    cfg.data.train_loader.num_workers = 0
    cfg.logging.async_visual_queue = 1
    trainer = Trainer(cfg, Path(run_dir))
    try:
        trainer.loss_computer = RankDependentFiniteLoss(rank)
        loader, _ = trainer._build_loader(train=True)
        trainer._train_batch(next(iter(loader)))
        payload = {
            "rank": rank,
            "dataloader_step": trainer.dataloader_step,
            "optimizer_step": trainer.optimizer_step,
        }
        (Path(run_dir) / f"rank{rank}_non_finite_skip.json").write_text(json.dumps(payload), encoding="utf-8")
    finally:
        trainer.close()


@pytest.mark.skipif(not torch.distributed.is_available(), reason="torch.distributed is unavailable")
def test_cpu_ddp_smoke_train_two_processes(tmp_path):
    run_dir = tmp_path / "ddp_run"
    torch.multiprocessing.spawn(_ddp_worker, args=(2, _free_port(), str(run_dir)), nprocs=2, join=True)

    assert (run_dir / "rank0.log").exists()
    assert (run_dir / "rank1.log").exists()
    assert (run_dir / "checkpoints" / "final.ckpt").exists()
    assert (run_dir / "metrics.jsonl").exists()
    assert (run_dir / "metrics.csv").exists()
    summary = json.loads((run_dir / "artifacts" / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["world_size"] == 2
    assert summary["dataloader_step"] == 2


@pytest.mark.skipif(not torch.distributed.is_available(), reason="torch.distributed is unavailable")
def test_cpu_ddp_fixed_eval_visualization_gathers_non_rank0_sample(tmp_path):
    run_dir = tmp_path / "ddp_visual"
    torch.multiprocessing.spawn(_ddp_fixed_visual_worker, args=(2, _free_port(), str(run_dir)), nprocs=2, join=True)

    raw_root = run_dir / "visuals" / "raw"
    assert list(raw_root.glob("val_sample_synthetic-000001_step_00000000/pred.png"))
    assert list(raw_root.glob("val_sample_synthetic-000001_step_00000000/flowt_0.png"))


@pytest.mark.skipif(not torch.distributed.is_available(), reason="torch.distributed is unavailable")
def test_cpu_ddp_train_load_error_threshold_uses_global_counts(tmp_path):
    run_dir = tmp_path / "ddp_load_errors"
    torch.multiprocessing.spawn(_ddp_load_error_threshold_worker, args=(2, _free_port(), str(run_dir)), nprocs=2, join=True)

    records = [
        json.loads((run_dir / f"rank{rank}_load_error_threshold.json").read_text(encoding="utf-8"))
        for rank in range(2)
    ]
    assert {record["total"] for record in records} == {2}
    assert {record["load_error_samples"] for record in records} == {1.0}
    assert {record["load_error_frames"] for record in records} == {1.0}
    assert all("train load-error sample ratio exceeded" in record["message"] for record in records)


@pytest.mark.skipif(not torch.distributed.is_available(), reason="torch.distributed is unavailable")
def test_cpu_ddp_val_and_test_aggregate_uneven_eval_ranks(tmp_path):
    run_dir = tmp_path / "ddp_eval"
    val_manifest = _build_three_clip_manifest(tmp_path, "val", "GameVal")
    test_manifest = _build_three_clip_manifest(tmp_path, "test", "GameTest")

    torch.multiprocessing.spawn(
        _ddp_eval_worker,
        args=(2, _free_port(), str(run_dir), str(val_manifest), str(test_manifest)),
        nprocs=2,
        join=True,
    )

    metrics = (run_dir / "metrics.jsonl").read_text(encoding="utf-8")
    assert "val/psnr_frame" in metrics
    assert "test/psnr_frame" in metrics
    val_worst = json.loads((run_dir / "val_worst_videos_by_metric_step_00000001.json").read_text(encoding="utf-8"))
    test_worst = json.loads((run_dir / "test_worst_videos_by_metric_step_00000001.json").read_text(encoding="utf-8"))
    assert len(val_worst["psnr"]) == 3
    assert len(test_worst["psnr"]) == 3


@pytest.mark.skipif(not torch.distributed.is_available(), reason="torch.distributed is unavailable")
def test_cpu_ddp_non_finite_skip_is_all_rank_consistent(tmp_path):
    run_dir = tmp_path / "ddp_non_finite"
    torch.multiprocessing.spawn(_ddp_non_finite_skip_worker, args=(2, _free_port(), str(run_dir)), nprocs=2, join=True)

    records = [
        json.loads((run_dir / f"rank{rank}_non_finite_skip.json").read_text(encoding="utf-8"))
        for rank in range(2)
    ]
    assert {record["dataloader_step"] for record in records} == {1}
    assert {record["optimizer_step"] for record in records} == {0}
    metrics_text = (run_dir / "metrics.jsonl").read_text(encoding="utf-8")
    csv_text = (run_dir / "metrics.csv").read_text(encoding="utf-8")
    assert '"train/non_finite_skip": 1.0' in metrics_text
    assert "train/non_finite_skip" in csv_text
