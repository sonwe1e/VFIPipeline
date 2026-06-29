import torch
import pytest

from vfipipeline.config import load_config
from vfipipeline.config.load import validate_config
from vfipipeline.config.schema import EvalMetricConfig, LossConfig, SourceConfig
from vfipipeline.data.dataset import SyntheticVfiDataset, collate_batch
from vfipipeline.engine.eval_metrics import EvalMetricComputer
from vfipipeline.engine.preflight import run_preflight
from vfipipeline.engine import preflight as preflight_mod
from vfipipeline.losses import LossComputer
from vfipipeline.models import build_model, build_output_adapter
from vfipipeline.utils.logging import setup_logging


class BadFlowChannelModel(torch.nn.Module):
    def forward(self, img0, img1):
        del img1
        batch, _, height, width = img0.shape
        return {
            "scale1": {
                "imgt_pred": img0,
                "flowt_0": torch.zeros(batch, 3, height, width, device=img0.device, dtype=img0.dtype),
            }
        }


class BadScaleImageModel(torch.nn.Module):
    def forward(self, img0, img1):
        return {"scale2": {"imgt_pred": (img0 + img1) * 0.5}}


class BlendSmoothnessModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(1))

    def forward(self, img0, img1):
        del img1
        blend = torch.sigmoid(img0[:, :1] + self.bias)
        return {"scale1": {"blend": blend}}


class BatchForwardModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(1))

    def forward(self, batch):
        frames = batch["frames"]
        pred = ((frames[0] + frames[2]) * 0.5 + self.bias).clamp(0, 1)
        flow = torch.zeros(pred.shape[0], 2, pred.shape[-2], pred.shape[-1], device=pred.device, dtype=pred.dtype)
        return {"scale1": {"imgt_pred": pred, "flowt_0": flow}}


class SelectorKwargForwardModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(1))

    def forward(self, first, *, last):
        pred = ((first + last) * 0.5 + self.bias).clamp(0, 1)
        flow = torch.zeros(pred.shape[0], 2, pred.shape[-2], pred.shape[-1], device=pred.device, dtype=pred.dtype)
        return {"scale1": {"imgt_pred": pred, "flowt_0": flow}}


def _synthetic_batch():
    return collate_batch([SyntheticVfiDataset(length=2)[0], SyntheticVfiDataset(length=2)[1]])


def test_smoke_config_preflight(tmp_path):
    cfg = load_config("configs/smoke.yaml")
    model = build_model(cfg.model)
    adapter = build_output_adapter(cfg.model.output_adapter)
    losses = LossComputer(cfg.losses)
    batch = _synthetic_batch()
    logger = setup_logging(tmp_path, rank=0)
    report = run_preflight(cfg, model, adapter, losses, batch, torch.device("cpu"), logger)
    assert "outputs.scale1.imgt_pred" in report["outputs"]
    assert "losses.recon.pred" in report["selector_checks"]


def test_cli_overrides_support_scalars_dicts_and_list_indices():
    cfg = load_config(
        "configs/smoke.yaml",
        [
            "trainer.max_steps=4",
            "model.args.hidden=12",
            "losses.0.weight=0.25",
            "losses.1.interval=4",
            "logging.fixed_val_sample_ids=[synthetic-000000]",
        ],
    )

    assert cfg.trainer.max_steps == 4
    assert cfg.model.args["hidden"] == 12
    assert cfg.losses[0].weight == 0.25
    assert cfg.losses[1].interval == 4
    assert cfg.logging.fixed_val_sample_ids == ["synthetic-000000"]


def test_cli_overrides_reject_invalid_paths_cleanly():
    for override in [
        "trainer.max_steps.foo=1",
        "losses.weight=1",
        "losses.99.weight=1",
        "trainer..max_steps=1",
        " trainer.max_steps=1",
        "trainer.max_steps",
    ]:
        with pytest.raises(ValueError):
            load_config("configs/smoke.yaml", [override])


def test_preflight_checks_eval_metric_selectors(tmp_path):
    cfg = load_config("configs/smoke.yaml")
    cfg.eval_metrics = [
        EvalMetricConfig(
            name="bad_eval_metric",
            type="perceptual",
            pred="outputs.scale9.imgt_pred",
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
    ]
    model = build_model(cfg.model)
    adapter = build_output_adapter(cfg.model.output_adapter)
    losses = LossComputer(cfg.losses)
    eval_metrics = EvalMetricComputer(cfg.eval_metrics)
    batch = _synthetic_batch()
    logger = setup_logging(tmp_path, rank=0)
    with pytest.raises(KeyError, match="scale9"):
        run_preflight(cfg, model, adapter, losses, batch, torch.device("cpu"), logger, eval_metric_computer=eval_metrics)


def test_preflight_rejects_flow_output_with_wrong_channels(tmp_path):
    cfg = load_config("configs/smoke.yaml")
    cfg.losses = [
        LossConfig(
            name="flow_smooth",
            type="smoothness",
            pred="outputs.scale1.flowt_0",
        )
    ]
    adapter = build_output_adapter(cfg.model.output_adapter)
    losses = LossComputer(cfg.losses)
    logger = setup_logging(tmp_path, rank=0)
    with pytest.raises(ValueError, match="flow tensor must have 2 channels"):
        run_preflight(cfg, BadFlowChannelModel(), adapter, losses, _synthetic_batch(), torch.device("cpu"), logger)


def test_preflight_rejects_semantic_scale_mismatch(tmp_path):
    cfg = load_config("configs/smoke.yaml")
    cfg.losses = [
        LossConfig(
            name="scale2_recon",
            type="charbonnier",
            pred="outputs.scale2.imgt_pred",
            target="batch.targets.middle",
        )
    ]
    adapter = build_output_adapter(cfg.model.output_adapter)
    losses = LossComputer(cfg.losses)
    logger = setup_logging(tmp_path, rank=0)
    with pytest.raises(ValueError, match="semantic scale2"):
        run_preflight(cfg, BadScaleImageModel(), adapter, losses, _synthetic_batch(), torch.device("cpu"), logger)


def test_preflight_rejects_typed_mask_channel_mismatch(tmp_path):
    cfg = load_config("configs/smoke.yaml")
    cfg.losses[0].mask = "batch.masks.text_mask"
    model = build_model(cfg.model)
    adapter = build_output_adapter(cfg.model.output_adapter)
    losses = LossComputer(cfg.losses)
    batch = _synthetic_batch()
    batch["masks"]["text_mask"] = torch.ones(2, 2, 32, 32)
    logger = setup_logging(tmp_path, rank=0)
    with pytest.raises(ValueError, match="mask tensor must have 1 channel"):
        run_preflight(cfg, model, adapter, losses, batch, torch.device("cpu"), logger)


def test_preflight_allows_generic_one_channel_smoothness_branch(tmp_path):
    cfg = load_config("configs/smoke.yaml")
    cfg.losses = [
        LossConfig(
            name="blend_smooth",
            type="smoothness",
            pred="outputs.scale1.blend",
        )
    ]
    adapter = build_output_adapter(cfg.model.output_adapter)
    losses = LossComputer(cfg.losses)
    logger = setup_logging(tmp_path, rank=0)
    report = run_preflight(cfg, BlendSmoothnessModel(), adapter, losses, _synthetic_batch(), torch.device("cpu"), logger)
    assert report["selector_checks"]["losses.blend_smooth.pred"]["kind"] == "tensor"


def test_preflight_supports_batch_forward_mode(tmp_path):
    cfg = load_config("configs/smoke.yaml")
    cfg.model.forward_mode = "batch"
    adapter = build_output_adapter(cfg.model.output_adapter)
    losses = LossComputer(cfg.losses)
    logger = setup_logging(tmp_path, rank=0)

    report = run_preflight(cfg, BatchForwardModel(), adapter, losses, _synthetic_batch(), torch.device("cpu"), logger)

    assert "outputs.scale1.imgt_pred" in report["outputs"]


def test_preflight_supports_selector_kwargs_forward_mode(tmp_path):
    cfg = load_config("configs/smoke.yaml")
    cfg.model.forward_inputs = ["batch.inputs.img0"]
    cfg.model.forward_kwargs = {"last": "batch.inputs.img1"}
    adapter = build_output_adapter(cfg.model.output_adapter)
    losses = LossComputer(cfg.losses)
    logger = setup_logging(tmp_path, rank=0)

    report = run_preflight(cfg, SelectorKwargForwardModel(), adapter, losses, _synthetic_batch(), torch.device("cpu"), logger)

    assert "losses.recon.pred" in report["selector_checks"]


def test_collate_preserves_stacked_frames_for_batch_models():
    batch = _synthetic_batch()
    assert len(batch["frames"]) == 3
    assert batch["frames"][0].shape == batch["inputs"]["img0"].shape
    assert torch.equal(batch["frames"][1], batch["targets"]["middle"])


def test_config_rejects_deprecated_overlay_mask_selector():
    cfg = load_config("configs/smoke.yaml")
    cfg.losses.append(
        LossConfig(
            name="bad_mask",
            type="charbonnier",
            pred="outputs.scale1.imgt_pred",
            target="batch.targets.middle",
            mask="batch.masks.overlay_mask",
        )
    )
    with pytest.raises(ValueError, match="overlay_mask"):
        validate_config(cfg)


def test_config_rejects_unknown_mask_selector():
    cfg = load_config("configs/smoke.yaml")
    cfg.losses.append(
        LossConfig(
            name="unknown_mask",
            type="charbonnier",
            pred="outputs.scale1.imgt_pred",
            target="batch.targets.middle",
            mask="batch.masks.unregistered",
        )
    )
    with pytest.raises(ValueError, match="unknown mask"):
        validate_config(cfg)


def test_config_rejects_invalid_selector_syntax():
    cfg = load_config("configs/smoke.yaml")
    cfg.losses[0].pred = "outputs..scale1.imgt_pred"
    with pytest.raises(ValueError, match="empty token"):
        validate_config(cfg)

    cfg = load_config("configs/smoke.yaml")
    cfg.losses[0].target = "batch.frames.0"
    with pytest.raises(ValueError, match="numeric token"):
        validate_config(cfg)

    cfg = load_config("configs/smoke.yaml")
    cfg.losses[0].pred = "model.scale1.imgt_pred"
    with pytest.raises(ValueError, match="must start"):
        validate_config(cfg)

    cfg = load_config("configs/smoke.yaml")
    cfg.model.forward_inputs = ["outputs.scale1.imgt_pred"]
    with pytest.raises(ValueError, match="model.forward_inputs"):
        validate_config(cfg)

    cfg = load_config("configs/smoke.yaml")
    cfg.eval_metrics = [
        EvalMetricConfig(
            name="bad_selector",
            type="perceptual",
            pred=" outputs.scale1.imgt_pred",
            target="batch.targets.middle",
        )
    ]
    with pytest.raises(ValueError, match="whitespace"):
        validate_config(cfg)


def test_config_rejects_invalid_loss_names():
    cfg = load_config("configs/smoke.yaml")
    cfg.losses[1].name = cfg.losses[0].name
    with pytest.raises(ValueError, match="duplicate loss name"):
        validate_config(cfg)

    cfg = load_config("configs/smoke.yaml")
    cfg.losses[0].name = ""
    with pytest.raises(ValueError, match="loss name"):
        validate_config(cfg)

    cfg = load_config("configs/smoke.yaml")
    cfg.losses[0].name = "group/recon"
    with pytest.raises(ValueError, match="must not contain"):
        validate_config(cfg)

    cfg = load_config("configs/smoke.yaml")
    cfg.losses[0].name = "total"
    with pytest.raises(ValueError, match="reserved"):
        validate_config(cfg)


def test_config_rejects_unknown_loss_type():
    cfg = load_config("configs/smoke.yaml")
    cfg.losses[0].type = "charbonier"
    with pytest.raises(ValueError, match="unknown loss type"):
        validate_config(cfg)


def test_config_rejects_supervised_loss_without_target():
    cfg = load_config("configs/smoke.yaml")
    cfg.losses[0].target = None
    with pytest.raises(ValueError, match="requires target selector"):
        validate_config(cfg)


def test_config_rejects_ignored_smoothness_options():
    cfg = load_config("configs/smoke.yaml")
    cfg.losses[1].target = "batch.targets.middle"
    with pytest.raises(ValueError, match="does not use target"):
        validate_config(cfg)

    cfg = load_config("configs/smoke.yaml")
    cfg.losses[1].mask = "batch.masks.text_mask"
    with pytest.raises(ValueError, match="does not use mask"):
        validate_config(cfg)

    cfg = load_config("configs/smoke.yaml")
    cfg.losses[1].ohem = {"ratio": 0.5}
    with pytest.raises(ValueError, match="does not use ohem"):
        validate_config(cfg)


def test_config_allows_semantic_multi_frame_selector_tokens():
    cfg = load_config("configs/smoke.yaml")
    cfg.losses[0].target = "batch.targets.frames.f1"
    validate_config(cfg)


def test_config_rejects_invalid_overlay_ranges():
    cfg = load_config("configs/smoke.yaml")
    cfg.data.augmentation.overlay = {"enabled": True, "alpha_range": [0.9, 1.2]}
    with pytest.raises(ValueError, match="alpha_range"):
        validate_config(cfg)

    invalid_cases = [
        ({"enabled": True, "text": "yes"}, "overlay.text"),
        ({"enabled": True, "sprite": "no"}, "overlay.sprite"),
        ({"enabled": True, "words": "BOSS"}, "overlay.words"),
        ({"enabled": True, "words": [""]}, "overlay.words"),
        ({"enabled": True, "sprite_dirs": "assets/sprites"}, "overlay.sprite_dirs"),
        ({"enabled": True, "font_paths": [""]}, "overlay.font_paths"),
        ({"enabled": True, "text_file": ""}, "overlay.text_file"),
        ({"enabled": True, "text_color": [255, 255]}, "overlay.text_color"),
        ({"enabled": True, "sprite_color": [255, -1, 0]}, "overlay.sprite_color"),
        ({"enabled": True, "font_size": 0}, "overlay.font_size"),
        ({"enabled": True, "sprite_size": True}, "overlay.sprite_size"),
        ({"enabled": True, "motion_radius": -1}, "overlay.motion_radius"),
        ({"enabled": True, "region_weight": -0.1}, "overlay.region_weight"),
        ({"enabled": True, "alpha": 1.5}, "overlay.alpha"),
        ({"enabled": True, "scale": 0.0}, "overlay.scale"),
    ]
    for overlay, pattern in invalid_cases:
        cfg = load_config("configs/smoke.yaml")
        cfg.data.augmentation.overlay = overlay
        with pytest.raises(ValueError, match=pattern):
            validate_config(cfg)


def test_config_rejects_invalid_sample_error_policy():
    cfg = load_config("configs/smoke.yaml")
    cfg.data.sample_error_policy = "skip"
    with pytest.raises(ValueError, match="sample_error_policy"):
        validate_config(cfg)


def test_config_rejects_invalid_load_error_thresholds():
    cfg = load_config("configs/smoke.yaml")
    cfg.data.max_train_load_error_sample_ratio = -0.1
    with pytest.raises(ValueError, match="max_train_load_error_sample_ratio"):
        validate_config(cfg)

    cfg = load_config("configs/smoke.yaml")
    cfg.data.max_eval_load_error_sample_ratio = 1.1
    with pytest.raises(ValueError, match="max_eval_load_error_sample_ratio"):
        validate_config(cfg)


def test_config_rejects_invalid_runtime_settings():
    cfg = load_config("configs/smoke.yaml")
    cfg.runtime.device = "tpu"
    with pytest.raises(ValueError, match="runtime.device"):
        validate_config(cfg)

    cfg = load_config("configs/smoke.yaml")
    cfg.runtime.amp_dtype = "fp8"
    with pytest.raises(ValueError, match="runtime.amp_dtype"):
        validate_config(cfg)


def test_config_rejects_invalid_source_weights_and_names():
    cfg = load_config("configs/smoke.yaml")
    cfg.data.train_sources = [
        SourceConfig(name="easy", manifest="easy.json", weight=-0.1),
        SourceConfig(name="hard", manifest="hard.json", weight=1.1),
    ]
    with pytest.raises(ValueError, match="non-negative"):
        validate_config(cfg)

    cfg.data.train_sources = [
        SourceConfig(name="easy", manifest="easy.json", weight=0.0),
        SourceConfig(name="hard", manifest="hard.json", weight=0.0),
    ]
    with pytest.raises(ValueError, match="positive"):
        validate_config(cfg)

    cfg.data.train_sources = [
        SourceConfig(name="dup", manifest="a.json", weight=1.0),
        SourceConfig(name="dup", manifest="b.json", weight=1.0),
    ]
    with pytest.raises(ValueError, match="duplicate source name"):
        validate_config(cfg)

    cfg.data.train_sources = [SourceConfig(name="", manifest="a.json", weight=1.0)]
    with pytest.raises(ValueError, match="name"):
        validate_config(cfg)

    cfg.data.train_sources = [SourceConfig(name="bad", manifest="", weight=1.0)]
    with pytest.raises(ValueError, match="manifest"):
        validate_config(cfg)

    cfg.data.train_sources = [SourceConfig(name="bad", manifest="bad.json", weight=float("nan"))]
    with pytest.raises(ValueError, match="finite"):
        validate_config(cfg)


def test_config_rejects_invalid_eval_source_weight():
    cfg = load_config("configs/smoke.yaml")
    cfg.data.val_sources = [SourceConfig(name="val", manifest="val.json", weight=-1.0)]
    with pytest.raises(ValueError, match="non-negative"):
        validate_config(cfg)


def test_config_rejects_invalid_ohem_config():
    cfg = load_config("configs/smoke.yaml")
    cfg.losses[0].ohem = {"ratio": 0.0}
    with pytest.raises(ValueError, match="ratio"):
        validate_config(cfg)

    cfg.losses[0].ohem = {"ratio": 0.5, "scope": "foreground"}
    with pytest.raises(ValueError, match="scope"):
        validate_config(cfg)


def test_config_rejects_invalid_perceptual_weight_match_ratio():
    cfg = load_config("configs/smoke.yaml")
    cfg.losses.append(
        LossConfig(
            name="perc",
            type="perceptual",
            pred="outputs.scale1.imgt_pred",
            target="batch.targets.middle",
            args={"min_weight_match_ratio": 1.1},
        )
    )
    with pytest.raises(ValueError, match="min_weight_match_ratio"):
        validate_config(cfg)

    cfg = load_config("configs/smoke.yaml")
    cfg.eval_metrics = [
        EvalMetricConfig(
            name="perc_eval",
            type="perceptual",
            args={"min_weight_match_ratio": -0.1},
        )
    ]
    with pytest.raises(ValueError, match="min_weight_match_ratio"):
        validate_config(cfg)


def test_config_rejects_invalid_perceptual_args_before_loss_construction():
    invalid_loss_args = [
        ({"backend": "torchvison"}, "backend"),
        ({"model_name": ""}, "model_name"),
        ({"pretrained": "false"}, "pretrained"),
        ({"weight_path": ""}, "weight_path"),
        ({"out_indices": []}, "out_indices"),
        ({"out_indices": [0, 0]}, "duplicate"),
        ({"out_indices": [-1]}, "out_indices"),
        ({"out_indices": [True]}, "out_indices"),
        ({"out_indices": [0, 1], "feature_weights": [1.0]}, "feature_weights"),
        ({"feature_weights": [1.0, -0.5, 1.0]}, "feature_weights"),
        ({"feature_weights": [1.0, True, 1.0]}, "feature_weights"),
        ({"max_side": 0}, "max_side"),
        ({"max_side": "224"}, "max_side"),
        ({"min_weight_match_ratio": True}, "min_weight_match_ratio"),
    ]
    for args, pattern in invalid_loss_args:
        cfg = load_config("configs/smoke.yaml")
        cfg.losses.append(
            LossConfig(
                name="perc",
                type="perceptual",
                pred="outputs.scale1.imgt_pred",
                target="batch.targets.middle",
                args=args,
            )
        )
        with pytest.raises(ValueError, match=pattern):
            validate_config(cfg)

    cfg = load_config("configs/smoke.yaml")
    cfg.eval_metrics = [
        EvalMetricConfig(
            name="perc_eval",
            type="perceptual",
            args={"max_side": 0},
        )
    ]
    with pytest.raises(ValueError, match="max_side"):
        validate_config(cfg)


def test_config_rejects_convnext_perceptual_alias_pretrained():
    cfg = load_config("configs/smoke.yaml")
    cfg.losses.append(
        LossConfig(
            name="perc_alias",
            type="convnext_perceptual",
            pred="outputs.scale1.imgt_pred",
            target="batch.targets.middle",
            args={"pretrained": True},
        )
    )
    with pytest.raises(ValueError, match="pretrained"):
        validate_config(cfg)


def test_config_rejects_invalid_flow_epe_target():
    cfg = load_config("configs/smoke.yaml")
    cfg.losses.append(
        LossConfig(
            name="bad_flow",
            type="flow_epe",
            pred="outputs.scale1.flowt_0",
            target="batch.targets.middle",
        )
    )
    with pytest.raises(ValueError, match="flow_gt"):
        validate_config(cfg)


def test_config_rejects_random_eval_augmentation():
    cfg = load_config("configs/smoke.yaml")
    cfg.data.val_augmentation.enabled = True
    cfg.data.val_augmentation.crop_mode = "center"
    cfg.data.val_augmentation.horizontal_flip_prob = 0.5
    with pytest.raises(ValueError, match="horizontal flip"):
        validate_config(cfg)


def test_config_rejects_eval_overlay_and_focus_crop():
    cfg = load_config("configs/smoke.yaml")
    cfg.data.val_augmentation.enabled = True
    cfg.data.val_augmentation.crop_mode = "center"
    cfg.data.val_augmentation.horizontal_flip_prob = 0.0
    cfg.data.val_augmentation.temporal_reverse_prob = 0.0
    cfg.data.val_augmentation.color_mode = "none"
    cfg.data.val_augmentation.overlay = {"enabled": True}
    with pytest.raises(ValueError, match="random overlay"):
        validate_config(cfg)

    cfg.data.val_augmentation.overlay = {}
    cfg.data.val_augmentation.focus_crop = {"enabled": True}
    with pytest.raises(ValueError, match="focus crop"):
        validate_config(cfg)


def test_config_rejects_eval_affine_augmentation():
    cfg = load_config("configs/smoke.yaml")
    cfg.data.val_augmentation.enabled = True
    cfg.data.val_augmentation.crop_mode = "center"
    cfg.data.val_augmentation.horizontal_flip_prob = 0.0
    cfg.data.val_augmentation.temporal_reverse_prob = 0.0
    cfg.data.val_augmentation.color_mode = "none"
    cfg.data.val_augmentation.affine = {"enabled": True, "probability": 1.0, "degrees": [-5, 5]}
    with pytest.raises(ValueError, match="random affine"):
        validate_config(cfg)


def test_config_rejects_invalid_optimizer_param_group_patterns():
    cfg = load_config("configs/smoke.yaml")
    cfg.optimizer.param_groups = [{"name": "bad", "patterns": []}]
    with pytest.raises(ValueError, match="patterns"):
        validate_config(cfg)


def test_config_rejects_requires_grad_freeze_strategy_with_ddp():
    cfg = load_config("configs/smoke.yaml")
    cfg.runtime.ddp = True
    cfg.trainer.freeze_strategy = "requires_grad"
    cfg.trainer.freeze_schedules = [{"patterns": ["flow.*"], "freeze_until_step": 10}]
    with pytest.raises(ValueError, match="freeze_strategy"):
        validate_config(cfg)


def test_config_allows_auto_freeze_strategy_with_ddp():
    cfg = load_config("configs/smoke.yaml")
    cfg.runtime.ddp = True
    cfg.trainer.freeze_strategy = "auto"
    cfg.trainer.freeze_schedules = [{"patterns": ["flow.*"], "freeze_until_step": 10}]
    validate_config(cfg)


def test_config_rejects_unknown_freeze_strategy():
    cfg = load_config("configs/smoke.yaml")
    cfg.trainer.freeze_strategy = "sometimes"
    with pytest.raises(ValueError, match="freeze_strategy"):
        validate_config(cfg)


def test_config_rejects_invalid_model_forward_config():
    cfg = load_config("configs/smoke.yaml")
    cfg.model.forward_mode = "sometimes"
    with pytest.raises(ValueError, match="forward_mode"):
        validate_config(cfg)

    cfg = load_config("configs/smoke.yaml")
    cfg.model.forward_inputs = []
    cfg.model.forward_kwargs = {}
    with pytest.raises(ValueError, match="forward_inputs"):
        validate_config(cfg)

    cfg = load_config("configs/smoke.yaml")
    cfg.model.forward_kwargs = {"not-valid": "batch.inputs.img1"}
    with pytest.raises(ValueError, match="forward_kwargs"):
        validate_config(cfg)


def test_config_rejects_ema_eval_when_ema_disabled():
    cfg = load_config("configs/smoke.yaml")
    cfg.trainer.ema["enabled"] = False
    cfg.trainer.ema["use_for_eval"] = True
    with pytest.raises(ValueError, match="use_for_eval"):
        validate_config(cfg)


def test_config_rejects_invalid_flow_visual_range():
    cfg = load_config("configs/smoke.yaml")
    cfg.logging.flow_visual_max_magnitude = 0.0
    with pytest.raises(ValueError, match="flow_visual_max_magnitude"):
        validate_config(cfg)


def test_config_rejects_invalid_curve_interval():
    cfg = load_config("configs/smoke.yaml")
    cfg.logging.curve_interval = -1
    with pytest.raises(ValueError, match="curve_interval"):
        validate_config(cfg)


def test_config_validates_fixed_eval_sample_ids():
    cfg = load_config("configs/smoke.yaml")
    cfg.logging.fixed_val_sample_ids = ["synthetic-000000", "synthetic-000001"]
    validate_config(cfg)

    cfg = load_config("configs/smoke.yaml")
    cfg.logging.fixed_val_sample_ids = ["synthetic-000000", "synthetic-000000"]
    with pytest.raises(ValueError, match="duplicate sample id"):
        validate_config(cfg)

    cfg = load_config("configs/smoke.yaml")
    cfg.logging.fixed_val_sample_ids = [""]
    with pytest.raises(ValueError, match="non-empty string"):
        validate_config(cfg)

    cfg = load_config("configs/smoke.yaml")
    cfg.logging.fixed_val_sample_ids = [" synthetic-000000"]
    with pytest.raises(ValueError, match="whitespace"):
        validate_config(cfg)

    cfg = load_config("configs/smoke.yaml")
    cfg.logging.fixed_val_sample_ids = [123]
    with pytest.raises(ValueError, match="non-empty string"):
        validate_config(cfg)


def test_config_rejects_invalid_trainer_intervals():
    invalid_cases = [
        ("max_steps", 0, "max_steps"),
        ("log_interval", 0, "log_interval"),
        ("val_interval", 0, "val_interval"),
        ("checkpoint_interval", 0, "checkpoint_interval"),
    ]
    for field, value, pattern in invalid_cases:
        cfg = load_config("configs/smoke.yaml")
        setattr(cfg.trainer, field, value)
        with pytest.raises(ValueError, match=pattern):
            validate_config(cfg)


def test_config_rejects_invalid_gradient_clip_settings():
    cfg = load_config("configs/smoke.yaml")
    cfg.trainer.gradient_clip = {"type": "median", "value": 1.0}
    with pytest.raises(ValueError, match="gradient_clip.type"):
        validate_config(cfg)

    cfg = load_config("configs/smoke.yaml")
    cfg.trainer.gradient_clip = {"type": "norm"}
    with pytest.raises(ValueError, match="gradient_clip.value"):
        validate_config(cfg)

    cfg = load_config("configs/smoke.yaml")
    cfg.trainer.gradient_clip = {"type": "value", "value": -0.1}
    with pytest.raises(ValueError, match="gradient_clip.value"):
        validate_config(cfg)

    cfg = load_config("configs/smoke.yaml")
    cfg.trainer.gradient_clip = {"type": "none"}
    validate_config(cfg)


def test_config_rejects_accumulation_intervals_that_hit_partial_batches():
    cfg = load_config("configs/smoke.yaml")
    cfg.trainer.gradient_accumulation_steps = 2
    cfg.trainer.val_interval = 3
    with pytest.raises(ValueError, match="val_interval"):
        validate_config(cfg)

    cfg = load_config("configs/smoke.yaml")
    cfg.trainer.gradient_accumulation_steps = 2
    cfg.trainer.checkpoint_interval = 3
    with pytest.raises(ValueError, match="checkpoint_interval"):
        validate_config(cfg)

    cfg = load_config("configs/smoke.yaml")
    cfg.trainer.gradient_accumulation_steps = 2
    cfg.trainer.test_interval = 3
    with pytest.raises(ValueError, match="test_interval"):
        validate_config(cfg)


def test_config_rejects_invalid_loader_settings():
    cfg = load_config("configs/smoke.yaml")
    cfg.data.train_loader.num_workers = -1
    with pytest.raises(ValueError, match="num_workers"):
        validate_config(cfg)

    cfg = load_config("configs/smoke.yaml")
    cfg.data.val_loader.batch_size_per_device = 0
    with pytest.raises(ValueError, match="batch_size_per_device"):
        validate_config(cfg)

    cfg = load_config("configs/smoke.yaml")
    cfg.data.train_loader.prefetch_factor = 0
    with pytest.raises(ValueError, match="prefetch_factor"):
        validate_config(cfg)

    cfg = load_config("configs/smoke.yaml")
    cfg.data.train_loader.num_workers = 0
    cfg.data.train_loader.persistent_workers = True
    with pytest.raises(ValueError, match="persistent_workers"):
        validate_config(cfg)


def test_config_rejects_unsupported_without_replacement_training_sampling():
    cfg = load_config("configs/smoke.yaml")
    cfg.data.sample_with_replacement = False
    with pytest.raises(ValueError, match="sample_with_replacement"):
        validate_config(cfg)


def test_config_rejects_non_boolean_runtime_trainer_loader_flags():
    invalid_cases = [
        ("runtime.ddp", "false", "runtime.ddp"),
        ("runtime.find_unused_parameters", "true", "runtime.find_unused_parameters"),
        ("runtime.static_graph", "false", "runtime.static_graph"),
        ("trainer.detect_anomaly", "false", "trainer.detect_anomaly"),
        ("trainer.skip_non_finite", "true", "trainer.skip_non_finite"),
        ("trainer.test_at_end", "true", "trainer.test_at_end"),
        ("trainer.weights_only", "false", "trainer.weights_only"),
        ("data.sample_with_replacement", "true", "data.sample_with_replacement"),
        ("data.train_loader.pin_memory", "yes", "data.train_loader.pin_memory"),
        ("data.train_loader.persistent_workers", "no", "data.train_loader.persistent_workers"),
    ]
    for path, value, pattern in invalid_cases:
        cfg = load_config("configs/smoke.yaml")
        parent = cfg
        tokens = path.split(".")
        for token in tokens[:-1]:
            parent = getattr(parent, token)
        setattr(parent, tokens[-1], value)
        with pytest.raises(ValueError, match=pattern):
            validate_config(cfg)


def test_config_rejects_invalid_augmentation_modes_and_ranges():
    invalid_cases = [
        ("crop_mode", "top_left", "crop_mode"),
        ("color_mode", "flash", "color_mode"),
        ("horizontal_flip_prob", 1.1, "horizontal_flip_prob"),
        ("temporal_reverse_prob", -0.1, "temporal_reverse_prob"),
        ("horizontal_flip_prob", True, "horizontal_flip_prob"),
        ("color_jitter_strength", -0.1, "color_jitter_strength"),
        ("color_jitter_strength", True, "color_jitter_strength"),
    ]
    for field, value, pattern in invalid_cases:
        cfg = load_config("configs/smoke.yaml")
        setattr(cfg.data.augmentation, field, value)
        with pytest.raises(ValueError, match=pattern):
            validate_config(cfg)


def test_config_rejects_invalid_resize_and_crop_sizes():
    invalid_cases = [
        ("resize", [32], "resize"),
        ("resize", [0, 32], "resize"),
        ("resize", [True, 32], "resize"),
        ("crop_size", [24], "crop_size"),
        ("crop_size", [-1, 24], "crop_size"),
        ("crop_size", ["24", 24], "crop_size"),
    ]
    for field, value, pattern in invalid_cases:
        cfg = load_config("configs/smoke.yaml")
        setattr(cfg.data.augmentation, field, value)
        with pytest.raises(ValueError, match=pattern):
            validate_config(cfg)

    cfg = load_config("configs/smoke.yaml")
    cfg.data.augmentation.resize = [32, 32]
    cfg.data.augmentation.crop_size = [40, 24]
    with pytest.raises(ValueError, match="crop_size"):
        validate_config(cfg)

    cfg = load_config("configs/smoke.yaml")
    cfg.data.val_augmentation.resize = [32, 32]
    cfg.data.val_augmentation.crop_size = [24, 40]
    with pytest.raises(ValueError, match="val_augmentation.crop_size"):
        validate_config(cfg)


def test_config_rejects_non_boolean_dict_enabled_flags_and_focus_ranges():
    invalid_cases = [
        ("data.augmentation.affine", {"enabled": "false"}, "affine.enabled"),
        ("data.augmentation.affine", {"enabled": True, "probability": True}, "affine.probability"),
        ("data.augmentation.affine", {"enabled": True, "probability": float("nan")}, "affine.probability"),
        ("data.augmentation.affine", {"enabled": True, "degrees": [0.0, float("inf")]}, "affine.degrees"),
        ("data.augmentation.affine", {"enabled": True, "scale": [1.0, 0.5]}, "affine.scale"),
        ("data.augmentation.affine", {"enabled": True, "scale": [0.0, 1.0]}, "affine.scale"),
        ("data.augmentation.affine", {"enabled": True, "translate": [-0.1, 0.1]}, "affine.translate"),
        ("data.augmentation.affine", {"enabled": True, "translate": [0.1, 1.1]}, "affine.translate"),
        ("data.augmentation.affine", {"enabled": True, "fill": [0.0, float("nan"), 0.0]}, "affine.fill"),
        ("data.augmentation.overlay", {"enabled": "true"}, "overlay.enabled"),
        ("data.augmentation.focus_crop", {"enabled": "true"}, "focus_crop.enabled"),
        ("data.augmentation.focus_crop", {"enabled": True, "margin_ratio": [0.4, 0.1]}, "margin_ratio"),
        ("trainer.ema", {"enabled": "true", "decay": 0.999}, "ema.enabled"),
        ("trainer.ema", {"enabled": True, "use_for_eval": "false", "decay": 0.999}, "ema.use_for_eval"),
    ]
    for path, value, pattern in invalid_cases:
        cfg = load_config("configs/smoke.yaml")
        parent = cfg
        tokens = path.split(".")
        for token in tokens[:-1]:
            parent = getattr(parent, token)
        setattr(parent, tokens[-1], value)
        with pytest.raises(ValueError, match=pattern):
            validate_config(cfg)


def test_config_rejects_invalid_logging_and_checkpoint_settings():
    cfg = load_config("configs/smoke.yaml")
    cfg.logging.visual_interval = 0
    with pytest.raises(ValueError, match="visual_interval"):
        validate_config(cfg)

    cfg = load_config("configs/smoke.yaml")
    cfg.logging.async_visual_queue = 0
    with pytest.raises(ValueError, match="async_visual_queue"):
        validate_config(cfg)

    cfg = load_config("configs/smoke.yaml")
    cfg.checkpoint.keep_last = -1
    with pytest.raises(ValueError, match="keep_last"):
        validate_config(cfg)

    cfg = load_config("configs/smoke.yaml")
    cfg.checkpoint.monitor = ""
    with pytest.raises(ValueError, match="monitor"):
        validate_config(cfg)


def test_config_rejects_unknown_optimizer_and_scheduler_settings():
    cfg = load_config("configs/smoke.yaml")
    cfg.optimizer.type = "rmsprop"
    with pytest.raises(ValueError, match="optimizer.type"):
        validate_config(cfg)

    cfg = load_config("configs/smoke.yaml")
    cfg.scheduler.type = "poly"
    with pytest.raises(ValueError, match="scheduler.type"):
        validate_config(cfg)

    cfg = load_config("configs/smoke.yaml")
    cfg.scheduler.warmup_steps = -1
    with pytest.raises(ValueError, match="warmup_steps"):
        validate_config(cfg)


def test_config_validates_scheduler_args():
    cfg = load_config("configs/smoke.yaml")
    cfg.scheduler.type = "none"
    cfg.scheduler.args = {"T_max": 10}
    with pytest.raises(ValueError, match="scheduler.args"):
        validate_config(cfg)

    cfg = load_config("configs/smoke.yaml")
    cfg.scheduler.type = "cosine"
    cfg.scheduler.args = {}
    with pytest.raises(ValueError, match="T_max"):
        validate_config(cfg)

    cfg = load_config("configs/smoke.yaml")
    cfg.scheduler.type = "cosine"
    cfg.scheduler.args = {"T_max": 10, "eta_min": 0.0}
    validate_config(cfg)

    cfg = load_config("configs/smoke.yaml")
    cfg.scheduler.type = "cosine"
    cfg.scheduler.args = {"T_max": 10, "last_epoch": 0}
    with pytest.raises(ValueError, match="last_epoch"):
        validate_config(cfg)

    cfg = load_config("configs/smoke.yaml")
    cfg.scheduler.type = "step"
    cfg.scheduler.args = {"step_size": 0}
    with pytest.raises(ValueError, match="step_size"):
        validate_config(cfg)

    cfg = load_config("configs/smoke.yaml")
    cfg.scheduler.type = "step"
    cfg.scheduler.args = {"step_size": 5, "gamma": 0.5}
    validate_config(cfg)


def test_static_graph_check_steps_cover_interval_lcm():
    cfg = load_config("configs/smoke.yaml")
    cfg.losses[0].interval = 2
    cfg.losses[1].interval = 3
    assert list(preflight_mod._static_graph_check_steps(cfg)) == [0, 1, 2, 3, 4, 5]


def test_static_graph_preflight_rejects_large_interval_lcm(tmp_path):
    cfg = load_config("configs/smoke.yaml")
    cfg.runtime.static_graph = True
    cfg.losses[0].interval = 257
    model = build_model(cfg.model)
    adapter = build_output_adapter(cfg.model.output_adapter)
    losses = LossComputer(cfg.losses)
    batch = collate_batch([SyntheticVfiDataset(length=2)[0], SyntheticVfiDataset(length=2)[1]])
    logger = setup_logging(tmp_path, rank=0)
    with pytest.raises(ValueError, match="LCM"):
        run_preflight(cfg, model, adapter, losses, batch, torch.device("cpu"), logger)
