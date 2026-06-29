import pytest
import torch

from vfipipeline.config import load_config
from vfipipeline.config.schema import OptimizerConfig, SchedulerConfig
from vfipipeline.engine.freeze import FreezeScheduler
from vfipipeline.engine.optim import build_optimizer, build_scheduler
from vfipipeline.engine.trainer import Trainer
from vfipipeline.models.dummy import DummyVFIModel


def test_optimizer_param_groups_match_named_parameters():
    model = DummyVFIModel(hidden=4)
    cfg = OptimizerConfig(
        type="adamw",
        lr=1e-4,
        weight_decay=0.1,
        param_groups=[
            {
                "name": "flow",
                "patterns": ["flow.*"],
                "lr": 1e-3,
                "weight_decay": 0.0,
            }
        ],
    )
    optimizer = build_optimizer(model, cfg)
    groups = {group["name"]: group for group in optimizer.param_groups}
    assert set(groups) == {"default", "flow"}
    assert groups["default"]["lr"] == 1e-4
    assert groups["default"]["weight_decay"] == 0.1
    assert groups["flow"]["lr"] == 1e-3
    assert groups["flow"]["weight_decay"] == 0.0

    flow_param_ids = {id(param) for param in model.flow.parameters()}
    grouped_param_ids = {id(param) for param in groups["flow"]["params"]}
    assert grouped_param_ids == flow_param_ids


def test_optimizer_param_groups_reject_duplicate_matches():
    model = DummyVFIModel(hidden=4)
    cfg = OptimizerConfig(
        type="adamw",
        lr=1e-4,
        weight_decay=0.0,
        param_groups=[
            {"name": "flow", "patterns": ["flow.*"]},
            {"name": "weights", "patterns": ["*.weight"]},
        ],
    )
    with pytest.raises(ValueError, match="matched both"):
        build_optimizer(model, cfg)


def test_warmup_scheduler_sets_lr_before_first_optimizer_step():
    model = DummyVFIModel(hidden=4)
    optimizer = build_optimizer(model, OptimizerConfig(type="sgd", lr=0.3, weight_decay=0.0))
    scheduler = build_scheduler(optimizer, SchedulerConfig(type="none", warmup_steps=3))

    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.1)
    scheduler.step()
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.2)
    scheduler.step()
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.3)
    scheduler.step()
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.3)


def test_freeze_scheduler_restores_requires_grad_after_until_step():
    model = DummyVFIModel(hidden=4)
    scheduler = FreezeScheduler(model, [{"patterns": ["flow.*"], "freeze_until_step": 2}])

    scheduler.apply(0)
    assert all(not param.requires_grad for param in model.flow.parameters())
    assert all(param.requires_grad for param in model.net.parameters())

    scheduler.apply(1)
    assert all(not param.requires_grad for param in model.flow.parameters())

    scheduler.apply(2)
    assert all(param.requires_grad for param in model.flow.parameters())
    assert all(param.requires_grad for param in model.net.parameters())


def test_grad_mask_freeze_strategy_clears_frozen_grads_without_requires_grad_switch():
    model = DummyVFIModel(hidden=4)
    scheduler = FreezeScheduler(model, [{"patterns": ["flow.*"], "freeze_until_step": 2}], strategy="grad_mask")
    scheduler.apply(0)
    assert all(param.requires_grad for param in model.flow.parameters())
    assert all(param.requires_grad for param in model.net.parameters())

    for param in model.parameters():
        param.grad = param.detach().new_ones(param.shape)
    scheduler.clear_frozen_grads(0)

    assert all(param.grad is None for param in model.flow.parameters())
    assert all(param.grad is not None for param in model.net.parameters())


def test_grad_mask_freeze_strategy_prevents_optimizer_update():
    model = DummyVFIModel(hidden=4)
    scheduler = FreezeScheduler(model, [{"patterns": ["flow.*"], "freeze_until_step": 2}], strategy="grad_mask")
    optimizer = build_optimizer(model, OptimizerConfig(type="adamw", lr=1e-3, weight_decay=0.1))
    before_flow = {name: param.detach().clone() for name, param in model.named_parameters() if name.startswith("flow.")}
    before_net = {name: param.detach().clone() for name, param in model.named_parameters() if name.startswith("net.")}

    for param in model.parameters():
        param.grad = param.detach().new_ones(param.shape)
    scheduler.clear_frozen_grads(0)
    optimizer.step()

    for name, param in model.named_parameters():
        if name.startswith("flow."):
            assert param.detach().equal(before_flow[name])
        if name.startswith("net."):
            assert not param.detach().equal(before_net[name])


def _one_step_cfg():
    cfg = load_config("configs/smoke.yaml")
    cfg.trainer.max_steps = 1
    cfg.trainer.log_interval = 100
    cfg.trainer.val_interval = 100
    cfg.trainer.test_interval = 0
    cfg.trainer.test_at_end = False
    cfg.trainer.checkpoint_interval = 100
    cfg.logging.visual_interval = 100
    cfg.logging.async_visual_queue = 1
    cfg.data.train_loader.num_workers = 0
    cfg.data.val_loader.num_workers = 0
    return cfg


def test_trainer_uses_value_gradient_clip(monkeypatch, tmp_path):
    cfg = _one_step_cfg()
    cfg.trainer.gradient_clip = {"type": "value", "value": 0.01}
    calls: list[float] = []

    def fake_clip(parameters, clip_value):
        list(parameters)
        calls.append(float(clip_value))

    monkeypatch.setattr(torch.nn.utils, "clip_grad_value_", fake_clip)
    trainer = Trainer(cfg, tmp_path / "value_clip")
    try:
        trainer.fit()
    finally:
        trainer.close()

    assert calls == [0.01]


def test_trainer_detect_anomaly_wraps_training(monkeypatch, tmp_path):
    cfg = _one_step_cfg()
    cfg.trainer.detect_anomaly = True
    calls = {"enter": 0, "exit": 0, "kwargs": None}

    class FakeAnomalyContext:
        def __enter__(self):
            calls["enter"] += 1

        def __exit__(self, exc_type, exc, tb):
            calls["exit"] += 1
            return False

    def fake_detect_anomaly(**kwargs):
        calls["kwargs"] = kwargs
        return FakeAnomalyContext()

    monkeypatch.setattr(torch.autograd, "detect_anomaly", fake_detect_anomaly)
    trainer = Trainer(cfg, tmp_path / "detect_anomaly")
    try:
        trainer.fit()
    finally:
        trainer.close()

    assert calls["kwargs"] == {"check_nan": True}
    assert calls["enter"] == 1
    assert calls["exit"] == 1
