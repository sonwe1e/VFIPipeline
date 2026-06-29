import signal

import torch

from vfipipeline.config import load_config
from vfipipeline.engine.trainer import Trainer
from vfipipeline.train import save_emergency_checkpoint


def test_emergency_checkpoint_is_written_and_close_is_idempotent(tmp_path):
    cfg = load_config("configs/smoke.yaml")
    cfg.trainer.max_steps = 0
    trainer = Trainer(cfg, tmp_path / "run")
    try:
        save_emergency_checkpoint(trainer, signal.SIGTERM)
    finally:
        trainer.close()
        trainer.close()

    checkpoint = tmp_path / "run" / "checkpoints" / "emergency.ckpt"
    assert checkpoint.exists()
    assert (tmp_path / "run" / "checkpoints" / "last.ckpt").exists()
    assert (tmp_path / "run" / "checkpoints" / "checkpoint_meta.json").exists()
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert payload["state"]["dataloader_step"] == 0
    assert payload["checkpoint_metadata"]["last_checkpoint"] == "emergency.ckpt"
