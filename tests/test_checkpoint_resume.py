from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import torch

from vfipipeline.config import load_config
from vfipipeline.engine.checkpoint import CheckpointManager, diff_configs
from vfipipeline.engine.entry_validation import validate_checkpoint_file
from vfipipeline.engine.trainer import Trainer


def _make_cfg(max_steps: int):
    cfg = load_config("configs/smoke.yaml")
    cfg.runtime.seed = 123
    cfg.data.samples_per_epoch = 64
    cfg.data.train_loader.batch_size_per_device = 1
    cfg.data.augmentation.enabled = False
    cfg.trainer.max_steps = max_steps
    cfg.trainer.log_interval = 1000
    cfg.trainer.val_interval = 1000
    cfg.trainer.checkpoint_interval = 1000
    cfg.logging.visual_interval = 1000
    cfg.logging.async_visual_queue = 1
    return cfg


def _run(cfg, run_dir: Path) -> dict[str, torch.Tensor]:
    trainer = Trainer(cfg, run_dir)
    try:
        trainer.fit()
    finally:
        trainer.close()
    payload = torch.load(run_dir / "checkpoints" / "final.ckpt", map_location="cpu", weights_only=False)
    return payload["model"]


def test_full_resume_matches_uninterrupted_training(tmp_path):
    continuous = _run(_make_cfg(6), tmp_path / "continuous")

    interrupted_cfg = _make_cfg(3)
    _run(interrupted_cfg, tmp_path / "interrupted")

    resumed_cfg = _make_cfg(6)
    resumed_cfg.trainer.resume = str(tmp_path / "interrupted" / "checkpoints" / "final.ckpt")
    resumed = _run(resumed_cfg, tmp_path / "resumed")

    assert continuous.keys() == resumed.keys()
    for key in continuous:
        assert torch.allclose(continuous[key], resumed[key], atol=0, rtol=0), key


def test_resume_config_diff_ignores_control_fields_only():
    saved = _make_cfg(3).to_dict()
    current = copy.deepcopy(saved)
    current["trainer"]["resume"] = "some.ckpt"
    current["trainer"]["max_steps"] = 6
    assert diff_configs(saved, current) == []

    current["optimizer"]["lr"] = 1e-3
    diffs = diff_configs(saved, current)
    assert any("optimizer.lr" in item for item in diffs)


def test_checkpoint_metadata_resume_restores_best_and_retention(tmp_path):
    run_dir = tmp_path / "run"
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    manager = CheckpointManager(run_dir, keep_last=2, monitor="val/psnr_frame", mode="max")

    manager.save("step_00000001.ckpt", model, optimizer, None, None, None, {"global_step": 1}, metric=1.0)
    manager.save("step_00000002.ckpt", model, optimizer, None, None, None, {"global_step": 2}, metric=0.5)
    manager.save("step_00000003.ckpt", model, optimizer, None, None, None, {"global_step": 3}, metric=2.0)

    assert not (run_dir / "checkpoints" / "step_00000001.ckpt").exists()
    assert (run_dir / "checkpoints" / "step_00000002.ckpt").exists()
    assert (run_dir / "checkpoints" / "step_00000003.ckpt").exists()
    meta_path = run_dir / "checkpoints" / "checkpoint_meta.json"
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    assert metadata["best_value"] == 2.0
    assert metadata["best_checkpoint"] == "step_00000003.ckpt"
    assert metadata["history"] == ["step_00000002.ckpt", "step_00000003.ckpt"]
    assert not list((run_dir / "checkpoints").glob("*.tmp"))

    restored_model = torch.nn.Linear(2, 1)
    restored_optimizer = torch.optim.AdamW(restored_model.parameters(), lr=1e-3)
    restored = CheckpointManager(run_dir, keep_last=2, monitor="val/psnr_frame", mode="max")
    state = restored.load(run_dir / "checkpoints" / "last.ckpt", restored_model, restored_optimizer)
    assert state["global_step"] == 3
    assert restored.best_value == 2.0
    assert restored.best_checkpoint == "step_00000003.ckpt"
    assert [path.name for path in restored.history] == ["step_00000002.ckpt", "step_00000003.ckpt"]

    restored.save("step_00000004.ckpt", restored_model, restored_optimizer, None, None, None, {"global_step": 4}, metric=1.5)
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    assert metadata["best_value"] == 2.0
    assert metadata["best_checkpoint"] == "step_00000003.ckpt"
    assert metadata["history"] == ["step_00000003.ckpt", "step_00000004.ckpt"]
    assert not (run_dir / "checkpoints" / "step_00000002.ckpt").exists()
    assert (run_dir / "checkpoints" / "best.ckpt").exists()


def test_checkpoint_weights_only_loads_model_without_training_state(tmp_path):
    run_dir = tmp_path / "weights_only_manager"
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss = model(torch.ones(1, 2)).sum()
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    manager = CheckpointManager(run_dir, keep_last=2, monitor="val/psnr_frame", mode="max")
    manager.save("step_00000001.ckpt", model, optimizer, None, None, None, {"global_step": 7}, metric=1.0)

    restored_model = torch.nn.Linear(2, 1)
    restored_optimizer = torch.optim.AdamW(restored_model.parameters(), lr=1e-3)
    restored = CheckpointManager(run_dir, keep_last=2, monitor="val/psnr_frame", mode="max")
    state = restored.load(
        run_dir / "checkpoints" / "last.ckpt",
        restored_model,
        restored_optimizer,
        weights_only=True,
    )

    assert state == {}
    assert restored.best_value is None
    assert restored.best_checkpoint is None
    assert restored.history == []
    assert restored_optimizer.state_dict()["state"] == {}
    for expected, actual in zip(model.parameters(), restored_model.parameters()):
        assert torch.allclose(expected, actual, atol=0, rtol=0)


def test_checkpoint_preflight_uses_meta_device_load(tmp_path, monkeypatch):
    checkpoint = tmp_path / "checkpoint.ckpt"
    checkpoint.write_bytes(b"placeholder")
    calls = {}

    def fake_load(path, map_location=None, weights_only=None):
        calls["path"] = path
        calls["map_location"] = map_location
        calls["weights_only"] = weights_only
        return {"model": {"weight": torch.empty(1, device="meta")}}

    monkeypatch.setattr(torch, "load", fake_load)

    validate_checkpoint_file(checkpoint, check_loadable=True)

    assert calls["path"] == checkpoint
    assert calls["map_location"] == "meta"
    assert calls["weights_only"] is False


def test_atomic_checkpoint_save_cleans_tmp_on_failure(tmp_path, monkeypatch):
    path = tmp_path / "failed.ckpt"
    tmp = path.with_suffix(path.suffix + ".tmp")

    def fail_save(payload, target):
        del payload
        Path(target).write_bytes(b"partial checkpoint")
        raise RuntimeError("simulated save failure")

    monkeypatch.setattr(torch, "save", fail_save)

    with pytest.raises(RuntimeError, match="simulated save failure"):
        CheckpointManager._atomic_save({"model": {}}, path)

    assert not path.exists()
    assert not tmp.exists()


def test_resume_restores_dataloader_and_optimizer_step_counters(tmp_path):
    interrupted_cfg = _make_cfg(4)
    interrupted_cfg.trainer.gradient_accumulation_steps = 2
    _run(interrupted_cfg, tmp_path / "interrupted_steps")

    resumed_cfg = _make_cfg(6)
    resumed_cfg.trainer.gradient_accumulation_steps = 2
    resumed_cfg.trainer.resume = str(tmp_path / "interrupted_steps" / "checkpoints" / "final.ckpt")
    _run(resumed_cfg, tmp_path / "resumed_steps")

    payload = torch.load(tmp_path / "resumed_steps" / "checkpoints" / "final.ckpt", map_location="cpu", weights_only=False)
    state = payload["state"]
    assert state["global_step"] == 6
    assert state["dataloader_step"] == 6
    assert state["optimizer_step"] == 3


def test_trainer_weights_only_resume_starts_fresh_counters(tmp_path):
    source_cfg = _make_cfg(4)
    _run(source_cfg, tmp_path / "weights_source")

    resumed_cfg = _make_cfg(2)
    resumed_cfg.trainer.resume = str(tmp_path / "weights_source" / "checkpoints" / "final.ckpt")
    resumed_cfg.trainer.weights_only = True
    _run(resumed_cfg, tmp_path / "weights_only_fresh")

    payload = torch.load(tmp_path / "weights_only_fresh" / "checkpoints" / "final.ckpt", map_location="cpu", weights_only=False)
    state = payload["state"]
    assert state["global_step"] == 2
    assert state["dataloader_step"] == 2
    assert state["optimizer_step"] == 2
    assert state["epoch"] == 0


def test_restore_rng_state_warns_when_numpy_state_is_invalid(tmp_path):
    pytest.importorskip("numpy")
    cfg = _make_cfg(0)
    trainer = Trainer(cfg, tmp_path / "rng_warning")
    try:
        trainer._restore_rng_state({"numpy": ("invalid",)})
    finally:
        trainer.close()

    log_text = (tmp_path / "rng_warning" / "rank0.log").read_text(encoding="utf-8")
    assert "numpy RNG state could not be restored; exact resume is not guaranteed" in log_text


def test_final_partial_gradient_accumulation_is_stepped(tmp_path):
    cfg = _make_cfg(3)
    cfg.trainer.gradient_accumulation_steps = 2
    _run(cfg, tmp_path / "partial_accum")

    payload = torch.load(tmp_path / "partial_accum" / "checkpoints" / "final.ckpt", map_location="cpu", weights_only=False)
    state = payload["state"]
    assert state["dataloader_step"] == 3
    assert state["optimizer_step"] == 2
