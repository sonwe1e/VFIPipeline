import torch

from vfipipeline.config import load_config
from vfipipeline.engine.ema import ModelEma
from vfipipeline.engine.trainer import Trainer
from vfipipeline.models.dummy import DummyVFIModel


def _clone_state(model):
    return {key: value.detach().clone() for key, value in model.state_dict().items()}


def test_model_ema_apply_to_restores_model_weights():
    model = DummyVFIModel(hidden=4)
    ema = ModelEma(model, decay=0.5)
    original = _clone_state(model)
    with torch.no_grad():
        for value in ema.module.state_dict().values():
            if value.dtype.is_floating_point:
                value.add_(1.0)
    ema_state = _clone_state(ema.module)

    with ema.apply_to(model):
        for key, value in model.state_dict().items():
            assert torch.equal(value, ema_state[key]), key

    for key, value in model.state_dict().items():
        assert torch.equal(value, original[key]), key


def test_trainer_evaluate_can_use_ema_weights_and_restore_model(tmp_path):
    cfg = load_config("configs/smoke.yaml")
    cfg.trainer.ema["enabled"] = True
    cfg.trainer.ema["use_for_eval"] = False
    cfg.logging.visual_interval = 1000
    trainer = Trainer(cfg, tmp_path / "ema_eval")
    try:
        loader, _ = trainer._build_loader(train=False)
        original = _clone_state(trainer.model)
        model_summary = trainer.evaluate("val", loader)

        assert trainer.ema is not None
        with torch.no_grad():
            for param in trainer.ema.module.parameters():
                param.zero_()
            trainer.ema.module.net[2].bias.fill_(10.0)

        cfg.trainer.ema["use_for_eval"] = True
        ema_summary = trainer.evaluate("val", loader)

        assert ema_summary["psnr_frame"] != model_summary["psnr_frame"]
        for key, value in trainer.model.state_dict().items():
            assert torch.equal(value, original[key]), key
    finally:
        trainer.close()
