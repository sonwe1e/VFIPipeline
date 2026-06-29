import pytest
import torch

from vfipipeline.config.schema import LossConfig
from vfipipeline.losses import LossComputer
from vfipipeline.losses.basic import _TimmConvNeXtFeatures, _TorchvisionConvNeXtFeatures, _load_feature_weights
from vfipipeline.utils.selectors import SelectorError, resolve_selector


def test_selector_rejects_list_indexing():
    root = {"outputs": [{"imgt_pred": torch.zeros(1)}]}
    with pytest.raises(SelectorError):
        resolve_selector(root, "outputs.0.imgt_pred")


def test_interval_loss_uses_zero_anchor():
    pred = torch.ones(2, 3, 4, 4, requires_grad=True)
    target = torch.zeros_like(pred)
    root = {"outputs": {"scale1": {"imgt_pred": pred}}, "batch": {"targets": {"middle": target}}}
    losses = LossComputer(
        [
            LossConfig(
                name="recon",
                type="charbonnier",
                pred="outputs.scale1.imgt_pred",
                target="batch.targets.middle",
                interval=2,
            )
        ]
    )
    result = losses(root, step=1)
    result.total.backward()
    assert pred.grad is not None
    assert torch.all(pred.grad == 0)


def test_ohem_selects_high_error_pixels():
    pred = torch.tensor([[[[10.0, 0.0], [0.0, 0.0]]]])
    target = torch.zeros_like(pred)
    root = {"outputs": {"scale1": {"imgt_pred": pred}}, "batch": {"targets": {"middle": target}}}
    losses = LossComputer(
        [
            LossConfig(
                name="recon",
                type="l1",
                pred="outputs.scale1.imgt_pred",
                target="batch.targets.middle",
                ohem={"ratio": 0.25},
            )
        ]
    )
    result = losses(root, step=0)
    assert result.values["recon"] == pytest.approx(10.0)


def test_mask_scoped_ohem_uses_only_active_mask_pixels():
    pred = torch.tensor([[[[100.0, 0.0], [0.0, 1.0]]]])
    target = torch.zeros_like(pred)
    mask = torch.tensor([[[[0.0, 0.0], [0.0, 1.0]]]])
    root = {
        "outputs": {"scale1": {"imgt_pred": pred}},
        "batch": {"targets": {"middle": target}, "masks": {"text_mask": mask}},
    }
    default_losses = LossComputer(
        [
            LossConfig(
                name="default",
                type="l1",
                pred="outputs.scale1.imgt_pred",
                target="batch.targets.middle",
                mask="batch.masks.text_mask",
                ohem={"ratio": 0.5},
            )
        ]
    )
    masked_losses = LossComputer(
        [
            LossConfig(
                name="masked",
                type="l1",
                pred="outputs.scale1.imgt_pred",
                target="batch.targets.middle",
                mask="batch.masks.text_mask",
                ohem={"ratio": 0.5, "scope": "mask"},
            )
        ]
    )

    assert default_losses(root, step=0).values["default"] == pytest.approx(0.5)
    assert masked_losses(root, step=0).values["masked"] == pytest.approx(1.0)


def test_mask_scoped_ohem_empty_mask_returns_zero_with_grad():
    pred = torch.ones(1, 1, 2, 2, requires_grad=True)
    target = torch.zeros_like(pred)
    mask = torch.zeros_like(pred)
    root = {
        "outputs": {"scale1": {"imgt_pred": pred}},
        "batch": {"targets": {"middle": target}, "masks": {"text_mask": mask}},
    }
    losses = LossComputer(
        [
            LossConfig(
                name="masked",
                type="l1",
                pred="outputs.scale1.imgt_pred",
                target="batch.targets.middle",
                mask="batch.masks.text_mask",
                ohem={"ratio": 0.5, "scope": "mask"},
            )
        ]
    )

    result = losses(root, step=0)
    result.total.backward()

    assert result.values["masked"] == pytest.approx(0.0)
    assert pred.grad is not None
    assert torch.all(pred.grad == 0)


def test_timm_convnextv2_perceptual_downsamples_and_backprops():
    pred = torch.rand(1, 3, 40, 32, requires_grad=True)
    target = torch.rand_like(pred)
    root = {"outputs": {"scale1": {"imgt_pred": pred}}, "batch": {"targets": {"middle": target}}}
    losses = LossComputer(
        [
            LossConfig(
                name="perc",
                type="perceptual",
                pred="outputs.scale1.imgt_pred",
                target="batch.targets.middle",
                args={
                    "backend": "timm",
                    "model_name": "convnextv2_tiny",
                    "pretrained": False,
                    "out_indices": [0],
                    "feature_weights": [1.0],
                    "max_side": 16,
                },
            )
        ]
    )
    result = losses(root, step=0)
    result.total.backward()
    assert torch.isfinite(result.total)
    assert pred.grad is not None
    assert pred.grad.abs().sum() > 0


def test_torchvision_convnext_perceptual_backprops():
    pred = torch.rand(1, 3, 32, 32, requires_grad=True)
    target = torch.rand_like(pred)
    root = {"outputs": {"scale1": {"imgt_pred": pred}}, "batch": {"targets": {"middle": target}}}
    losses = LossComputer(
        [
            LossConfig(
                name="perc",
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
        ]
    )
    result = losses(root, step=0)
    result.total.backward()
    assert torch.isfinite(result.total)
    assert pred.grad is not None


def test_convnext_perceptual_loss_alias_backprops():
    pred = torch.rand(1, 3, 24, 24, requires_grad=True)
    target = torch.rand_like(pred)
    root = {"outputs": {"scale1": {"imgt_pred": pred}}, "batch": {"targets": {"middle": target}}}
    losses = LossComputer(
        [
            LossConfig(
                name="perc_alias",
                type="convnext_perceptual",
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
        ]
    )
    result = losses(root, step=0)
    result.total.backward()
    assert torch.isfinite(result.total)
    assert pred.grad is not None


def test_perceptual_weight_loader_requires_minimum_match_ratio(tmp_path):
    module = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 1))
    target = {key: value.clone() for key, value in module.state_dict().items()}
    checkpoint = {
        "state_dict": {
            "module.0.weight": target["0.weight"] + 1.0,
            "module.0.bias": target["0.bias"] + 1.0,
            "module.1.weight": target["1.weight"] + 1.0,
        }
    }
    path = tmp_path / "partial.pth"
    torch.save(checkpoint, path)

    report = _load_feature_weights(module, str(path), min_match_ratio=0.75)

    assert report["candidate"] == "strip_module"
    assert report["matched_keys"] == 3
    assert torch.allclose(module.state_dict()["0.weight"], target["0.weight"] + 1.0)


def test_perceptual_weight_loader_reports_low_match_details(tmp_path):
    module = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 1))
    checkpoint = {
        "state_dict": {
            "0.weight": torch.zeros(3, 3),
            "unknown.weight": torch.ones(1),
        }
    }
    path = tmp_path / "bad.pth"
    torch.save(checkpoint, path)

    with pytest.raises(ValueError) as exc_info:
        _load_feature_weights(module, str(path), min_match_ratio=0.75)

    message = str(exc_info.value)
    assert "match ratio too low" in message
    assert "missing_examples" in message
    assert "unexpected_examples" in message
    assert "shape_mismatch_examples" in message


def _small_shifted_state(state: dict[str, torch.Tensor], strip_prefix: str, max_items: int = 6) -> dict[str, torch.Tensor]:
    selected: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        if not key.startswith(strip_prefix):
            continue
        if not torch.is_floating_point(value) or value.numel() > 8192:
            continue
        selected[key[len(strip_prefix) :]] = value.detach().clone() + 0.125
        if len(selected) >= max_items:
            break
    assert selected, f"expected small floating tensors with prefix {strip_prefix!r}"
    return selected


def test_torchvision_convnext_weight_loader_accepts_feature_checkpoint_format(tmp_path):
    module = _TorchvisionConvNeXtFeatures("convnext_tiny", pretrained=False, out_indices=(0,))
    target = {key: value.detach().clone() for key, value in module.state_dict().items()}
    checkpoint_state = _small_shifted_state(target, "features.")
    path = tmp_path / "torchvision_features.pth"
    torch.save({"state_dict": checkpoint_state}, path)

    min_ratio = len(checkpoint_state) / len(target) - 1e-12
    report = _load_feature_weights(module, str(path), min_match_ratio=min_ratio)

    loaded_key = f"features.{next(iter(checkpoint_state))}"
    assert report["candidate"] == "features_prefix"
    assert report["matched_keys"] == len(checkpoint_state)
    assert torch.allclose(module.state_dict()[loaded_key], target[loaded_key] + 0.125)


def test_timm_convnextv2_weight_loader_accepts_model_checkpoint_format(tmp_path):
    module = _TimmConvNeXtFeatures("convnextv2_tiny", pretrained=False, out_indices=(0,))
    target = {key: value.detach().clone() for key, value in module.state_dict().items()}
    checkpoint_state = _small_shifted_state(target, "model.")
    path = tmp_path / "timm_model.pth"
    torch.save({"model": checkpoint_state}, path)

    min_ratio = len(checkpoint_state) / len(target) - 1e-12
    report = _load_feature_weights(module, str(path), min_match_ratio=min_ratio)

    loaded_key = f"model.{next(iter(checkpoint_state))}"
    assert report["candidate"] == "model_prefix"
    assert report["matched_keys"] == len(checkpoint_state)
    assert torch.allclose(module.state_dict()[loaded_key], target[loaded_key] + 0.125)
