import pytest
from datetime import datetime as real_datetime

from vfipipeline.config import load_config
import vfipipeline.engine.run_dir as run_dir_module
from vfipipeline.engine.run_dir import create_run_dir, resolve_run_dir
from vfipipeline.engine.trainer import Trainer


def test_resolve_run_dir_uses_shared_ddp_env(monkeypatch, tmp_path):
    cfg = load_config("configs/smoke.yaml")
    cfg.logging.run_root = str(tmp_path)
    cfg.logging.run_name = "smoke"
    cfg.runtime.ddp = True
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("MASTER_PORT", "29577")

    first = resolve_run_dir(cfg)
    monkeypatch.setenv("RANK", "1")
    second = resolve_run_dir(cfg)

    assert first == second
    assert first.name == "ddp_29577_smoke"


def test_resolve_run_dir_avoids_single_process_name_collision(monkeypatch, tmp_path):
    class FixedDatetime:
        @staticmethod
        def now():
            return real_datetime(2026, 6, 25, 1, 2, 3, 456789)

    for name in ("WORLD_SIZE", "MASTER_PORT", "VFIPIPELINE_RUN_DIR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(run_dir_module, "datetime", FixedDatetime)

    cfg = load_config("configs/smoke.yaml")
    cfg.logging.run_root = str(tmp_path)
    cfg.logging.run_name = "smoke"
    first = resolve_run_dir(cfg)
    assert first.name == "20260625_010203_456789_smoke"
    first.mkdir(parents=True)

    second = resolve_run_dir(cfg)
    assert second.name == "20260625_010203_456789_smoke_001"


def test_create_run_dir_atomically_avoids_single_process_collision(monkeypatch, tmp_path):
    class FixedDatetime:
        @staticmethod
        def now():
            return real_datetime(2026, 6, 25, 1, 2, 3, 456789)

    for name in ("WORLD_SIZE", "MASTER_PORT", "VFIPIPELINE_RUN_DIR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(run_dir_module, "datetime", FixedDatetime)

    cfg = load_config("configs/smoke.yaml")
    cfg.logging.run_root = str(tmp_path)
    cfg.logging.run_name = "smoke"
    first = create_run_dir(cfg)
    second = create_run_dir(cfg)

    assert first.name == "20260625_010203_456789_smoke"
    assert second.name == "20260625_010203_456789_smoke_001"
    assert first.exists()
    assert second.exists()


def test_create_run_dir_keeps_shared_ddp_directory(monkeypatch, tmp_path):
    cfg = load_config("configs/smoke.yaml")
    cfg.logging.run_root = str(tmp_path)
    cfg.logging.run_name = "smoke"
    cfg.runtime.ddp = True
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("MASTER_PORT", "29577")

    first = create_run_dir(cfg)
    monkeypatch.setenv("RANK", "1")
    second = create_run_dir(cfg)

    assert first == second
    assert first.name == "ddp_29577_smoke"
    assert first.exists()


def test_resolve_run_dir_honors_explicit_override(monkeypatch, tmp_path):
    cfg = load_config("configs/smoke.yaml")
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("VFIPIPELINE_RUN_DIR", str(tmp_path / "explicit"))
    assert resolve_run_dir(cfg) == tmp_path / "explicit"


def test_create_run_dir_honors_explicit_override(monkeypatch, tmp_path):
    cfg = load_config("configs/smoke.yaml")
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("VFIPIPELINE_RUN_DIR", str(tmp_path / "explicit"))
    path = create_run_dir(cfg)
    assert path == tmp_path / "explicit"
    assert path.exists()


def test_trainer_close_is_idempotent(tmp_path):
    cfg = load_config("configs/smoke.yaml")
    cfg.trainer.max_steps = 0
    trainer = Trainer(cfg, tmp_path / "run")
    trainer.close()
    trainer.close()


def test_trainer_rejects_ddp_without_launch_env(monkeypatch, tmp_path):
    for name in ("MASTER_ADDR", "MASTER_PORT", "RANK", "WORLD_SIZE", "LOCAL_RANK"):
        monkeypatch.delenv(name, raising=False)
    cfg = load_config("configs/smoke.yaml")
    cfg.runtime.device = "cpu"
    cfg.runtime.ddp = True

    with pytest.raises(ValueError, match="distributed training requires environment variables"):
        Trainer(cfg, tmp_path / "missing_env")
