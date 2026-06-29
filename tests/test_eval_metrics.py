import torch
from torch.utils.data import DataLoader

from vfipipeline.config import load_config
from vfipipeline.config.load import validate_config
from vfipipeline.config.schema import EvalMetricConfig
from vfipipeline.data.dataset import SyntheticVfiDataset, collate_batch
from vfipipeline.engine.eval_metrics import EvalMetricComputer
from vfipipeline.engine.trainer import Trainer


def _perceptual_metric_config(name: str = "convnext_perceptual") -> EvalMetricConfig:
    return EvalMetricConfig(
        name=name,
        type="perceptual",
        pred="outputs.scale1.imgt_pred",
        target="batch.targets.middle",
        args={
            "backend": "torchvision",
            "model_name": "convnext_tiny",
            "pretrained": False,
            "out_indices": [0],
            "feature_weights": [1.0],
            "max_side": 16,
        },
    )


def test_perceptual_eval_metric_returns_per_sample_values():
    pred = torch.rand(2, 3, 24, 24)
    target = torch.rand_like(pred)
    root = {"outputs": {"scale1": {"imgt_pred": pred}}, "batch": {"targets": {"middle": target}}}
    metrics = EvalMetricComputer([_perceptual_metric_config()])

    values = metrics(root)
    report = metrics.check(root, batch_size=2)

    assert values["convnext_perceptual"].shape == (2,)
    assert torch.isfinite(values["convnext_perceptual"]).all()
    assert report["convnext_perceptual"]["pred"]["shape"] == [2, 3, 24, 24]


def test_trainer_eval_writes_configured_perceptual_metric(tmp_path):
    cfg = load_config("configs/smoke.yaml")
    cfg.eval_metrics = [_perceptual_metric_config()]
    cfg.trainer.max_steps = 0
    trainer = Trainer(cfg, tmp_path / "run")
    dataset = SyntheticVfiDataset(length=1, augmentation=cfg.data.val_augmentation)
    loader = DataLoader(dataset, batch_size=1, collate_fn=collate_batch)
    try:
        summary = trainer.evaluate("val", loader)
    finally:
        trainer.close()

    assert "convnext_perceptual_frame" in summary
    assert "convnext_perceptual_video" in summary
    assert "convnext_perceptual_game_macro" in summary
    assert "convnext_perceptual" in summary["worst_videos_by_metric"]
    metrics_text = (tmp_path / "run" / "metrics.jsonl").read_text(encoding="utf-8")
    assert "val/convnext_perceptual_frame" in metrics_text


def test_config_rejects_eval_metric_name_conflict_and_pretrained():
    cfg = load_config("configs/smoke.yaml")
    cfg.eval_metrics = [_perceptual_metric_config(name="psnr")]
    try:
        validate_config(cfg)
    except ValueError as exc:
        assert "conflicts" in str(exc)
    else:
        raise AssertionError("expected conflict validation failure")

    cfg.eval_metrics = [_perceptual_metric_config()]
    cfg.eval_metrics[0].args["pretrained"] = True
    try:
        validate_config(cfg)
    except ValueError as exc:
        assert "pretrained=True" in str(exc)
    else:
        raise AssertionError("expected pretrained validation failure")
