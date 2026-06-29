from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from .registry import LOSS_REGISTRY


def _match_target(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if pred.shape[-2:] != target.shape[-2:]:
        target = F.interpolate(target, size=pred.shape[-2:], mode="bilinear", align_corners=False)
    return target


def _match_mask(loss_map: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = _match_target(loss_map, mask.float())
    if mask.shape[1] == 1 and loss_map.shape[1] != 1:
        mask = mask.expand(-1, loss_map.shape[1], -1, -1)
    elif mask.shape[1] != loss_map.shape[1]:
        mask = mask[:, :1].expand(-1, loss_map.shape[1], -1, -1)
    return mask


def _mask_ohem_scope(cfg: dict | None) -> bool:
    if not cfg:
        return False
    scope = str(cfg.get("scope", cfg.get("mode", "all"))).lower()
    return scope in {"mask", "masked", "region", "region_only"}


def reduce_pixel_loss(loss_map: torch.Tensor, mask: torch.Tensor | None = None, ohem: dict | None = None) -> torch.Tensor:
    if mask is not None:
        mask = _match_mask(loss_map, mask)
        if _mask_ohem_scope(ohem):
            return apply_pixel_ohem(loss_map, ohem, mask=mask)
        loss_map = loss_map * mask
    return apply_pixel_ohem(loss_map, ohem)


def apply_pixel_ohem(loss_map: torch.Tensor, cfg: dict | None, mask: torch.Tensor | None = None) -> torch.Tensor:
    if not cfg:
        return loss_map.mean()
    ratio = float(cfg.get("ratio", 1.0))
    if _mask_ohem_scope(cfg) and mask is not None:
        return _masked_pixel_ohem(loss_map, mask, ratio=ratio, cfg=cfg)
    if ratio >= 1.0:
        return loss_map.mean()
    flat = loss_map.flatten(start_dim=1)
    k = max(1, int(flat.shape[1] * ratio))
    topk = torch.topk(flat, k=k, dim=1).values
    return topk.mean()


def _masked_pixel_ohem(loss_map: torch.Tensor, mask: torch.Tensor, ratio: float, cfg: dict) -> torch.Tensor:
    threshold = float(cfg.get("mask_threshold", 0.0))
    apply_mask_weight = bool(cfg.get("apply_mask_weight", True))
    flat_loss = loss_map.flatten(start_dim=1)
    flat_mask = mask.flatten(start_dim=1)
    values = []
    for loss_values, mask_values in zip(flat_loss, flat_mask):
        active = mask_values > threshold
        if not bool(active.any()):
            continue
        selected = loss_values[active]
        if apply_mask_weight:
            selected = selected * mask_values[active]
        if ratio < 1.0:
            k = max(1, int(selected.numel() * ratio))
            selected = torch.topk(selected, k=k, dim=0).values
        values.append(selected.mean())
    if not values:
        return loss_map.sum() * 0.0
    return torch.stack(values).mean()


@LOSS_REGISTRY.register("charbonnier")
class CharbonnierLoss(nn.Module):
    def __init__(self, eps: float = 1e-3) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None, ohem: dict | None = None) -> torch.Tensor:
        target = _match_target(pred, target)
        loss = torch.sqrt((pred - target) ** 2 + self.eps**2)
        return reduce_pixel_loss(loss, mask, ohem)


@LOSS_REGISTRY.register("l1")
class L1Loss(nn.Module):
    def forward(self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None, ohem: dict | None = None) -> torch.Tensor:
        target = _match_target(pred, target)
        loss = (pred - target).abs()
        return reduce_pixel_loss(loss, mask, ohem)


@LOSS_REGISTRY.register("mse")
class MseLoss(nn.Module):
    def forward(self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None, ohem: dict | None = None) -> torch.Tensor:
        target = _match_target(pred, target)
        loss = (pred - target) ** 2
        return reduce_pixel_loss(loss, mask, ohem)


@LOSS_REGISTRY.register("ssim")
class SsimLoss(nn.Module):
    def __init__(self, window: int = 7) -> None:
        super().__init__()
        self.window = window

    def forward(self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None, ohem: dict | None = None) -> torch.Tensor:
        target = _match_target(pred, target)
        pad = self.window // 2
        mu_x = F.avg_pool2d(pred, self.window, stride=1, padding=pad)
        mu_y = F.avg_pool2d(target, self.window, stride=1, padding=pad)
        sigma_x = F.avg_pool2d(pred * pred, self.window, stride=1, padding=pad) - mu_x**2
        sigma_y = F.avg_pool2d(target * target, self.window, stride=1, padding=pad) - mu_y**2
        sigma_xy = F.avg_pool2d(pred * target, self.window, stride=1, padding=pad) - mu_x * mu_y
        c1 = 0.01**2
        c2 = 0.03**2
        ssim = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / ((mu_x**2 + mu_y**2 + c1) * (sigma_x + sigma_y + c2))
        loss = (1 - ssim).clamp(0, 2) * 0.5
        return reduce_pixel_loss(loss, mask, ohem)


@LOSS_REGISTRY.register("edge")
class EdgeLoss(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
        ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32)
        self.register_buffer("kx", kx.view(1, 1, 3, 3))
        self.register_buffer("ky", ky.view(1, 1, 3, 3))

    def _grad(self, x: torch.Tensor) -> torch.Tensor:
        channels = x.shape[1]
        kx = self.kx.repeat(channels, 1, 1, 1)
        ky = self.ky.repeat(channels, 1, 1, 1)
        gx = F.conv2d(x, kx, padding=1, groups=channels)
        gy = F.conv2d(x, ky, padding=1, groups=channels)
        return torch.sqrt(gx * gx + gy * gy + 1e-6)

    def forward(self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None, ohem: dict | None = None) -> torch.Tensor:
        target = _match_target(pred, target)
        loss = (self._grad(pred) - self._grad(target)).abs()
        return reduce_pixel_loss(loss, mask, ohem)


@LOSS_REGISTRY.register("smoothness")
class SmoothnessLoss(nn.Module):
    def forward(self, pred: torch.Tensor, target: torch.Tensor | None = None, mask: torch.Tensor | None = None, ohem: dict | None = None) -> torch.Tensor:
        del target, mask, ohem
        dx = pred[..., :, 1:] - pred[..., :, :-1]
        dy = pred[..., 1:, :] - pred[..., :-1, :]
        return dx.abs().mean() + dy.abs().mean()


@LOSS_REGISTRY.register("flow_epe")
class FlowEpeLoss(nn.Module):
    def forward(self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None, ohem: dict | None = None) -> torch.Tensor:
        target = _match_target(pred, target)
        loss = torch.sqrt(((pred - target) ** 2).sum(dim=1, keepdim=True) + 1e-6)
        return reduce_pixel_loss(loss, mask, ohem)


@LOSS_REGISTRY.register("perceptual")
class ConvNeXtPerceptualLoss(nn.Module):
    def __init__(
        self,
        model_name: str = "convnextv2_tiny",
        backend: str = "auto",
        weight_path: str | None = None,
        pretrained: bool = False,
        out_indices: list[int] | tuple[int, ...] = (0, 1, 2),
        feature_weights: list[float] | tuple[float, ...] | None = None,
        max_side: int = 224,
        min_weight_match_ratio: float = 0.75,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.backend = _choose_convnext_backend(model_name, backend)
        self.weight_path = weight_path
        self.out_indices = tuple(int(i) for i in out_indices)
        self.feature_weights = tuple(float(w) for w in (feature_weights or [1.0] * len(self.out_indices)))
        if len(self.feature_weights) != len(self.out_indices):
            raise ValueError("feature_weights length must match out_indices length")
        self.max_side = int(max_side)
        if self.max_side <= 0:
            raise ValueError("max_side must be positive")
        self.min_weight_match_ratio = float(min_weight_match_ratio)
        if not 0.0 <= self.min_weight_match_ratio <= 1.0:
            raise ValueError("min_weight_match_ratio must be in [0, 1]")

        if self.backend == "timm":
            self.extractor = _TimmConvNeXtFeatures(model_name, pretrained=pretrained, out_indices=self.out_indices)
        elif self.backend == "torchvision":
            self.extractor = _TorchvisionConvNeXtFeatures(model_name, pretrained=pretrained, out_indices=self.out_indices)
        else:
            raise ValueError(f"unknown perceptual backend {self.backend!r}")

        if weight_path:
            _load_feature_weights(self.extractor, weight_path, min_match_ratio=self.min_weight_match_ratio)
        elif pretrained:
            raise ValueError("pretrained=True may trigger network access; use local weight_path instead")

        self.extractor.eval()
        for param in self.extractor.parameters():
            param.requires_grad_(False)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def train(self, mode: bool = True) -> "ConvNeXtPerceptualLoss":
        super().train(mode)
        self.extractor.eval()
        return self

    def forward(self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None, ohem: dict | None = None) -> torch.Tensor:
        del mask, ohem
        return self.distance(pred, target).mean()

    def distance(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        target = _match_target(pred, target)
        pred = self._prepare(pred)
        target = self._prepare(target)
        pred_features = self.extractor(pred)
        with torch.no_grad():
            target_features = self.extractor(target)
        total = pred_features[0].new_zeros(pred_features[0].shape[0])
        for weight, pred_feat, target_feat in zip(self.feature_weights, pred_features, target_features):
            total = total + weight * (pred_feat - target_feat).abs().flatten(start_dim=1).mean(dim=1)
        return total

    def _prepare(self, x: torch.Tensor) -> torch.Tensor:
        x = x.clamp(0, 1)
        h, w = x.shape[-2:]
        scale = min(1.0, self.max_side / max(h, w))
        if scale < 1.0:
            size = (max(1, round(h * scale)), max(1, round(w * scale)))
            x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
        return (x - self.mean.to(dtype=x.dtype, device=x.device)) / self.std.to(dtype=x.dtype, device=x.device)


LOSS_REGISTRY.register("convnext_perceptual")(ConvNeXtPerceptualLoss)
LOSS_REGISTRY.register("lpips_style")(ConvNeXtPerceptualLoss)


def _choose_convnext_backend(model_name: str, backend: str) -> str:
    if backend != "auto":
        return backend
    if "v2" in model_name.lower():
        return "timm"
    return "torchvision"


class _TimmConvNeXtFeatures(nn.Module):
    def __init__(self, model_name: str, pretrained: bool, out_indices: tuple[int, ...]) -> None:
        super().__init__()
        try:
            import timm
        except Exception as exc:
            raise RuntimeError("timm is required for timm ConvNeXt perceptual loss") from exc
        self.model = timm.create_model(model_name, pretrained=pretrained, features_only=True, out_indices=out_indices)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        return list(self.model(x))


class _TorchvisionConvNeXtFeatures(nn.Module):
    def __init__(self, model_name: str, pretrained: bool, out_indices: tuple[int, ...]) -> None:
        super().__init__()
        try:
            import torchvision.models as models
        except Exception as exc:
            raise RuntimeError("torchvision is required for torchvision ConvNeXt perceptual loss") from exc
        if not hasattr(models, model_name):
            raise ValueError(f"torchvision.models has no model {model_name!r}")
        if pretrained:
            raise ValueError("torchvision pretrained=True may download weights; use local weight_path instead")
        model = getattr(models, model_name)(weights=None)
        self.features = model.features
        self.out_indices = tuple(out_indices)
        self.out_index_set = set(out_indices)
        self.max_out_index = max(out_indices)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        outputs: list[torch.Tensor] = []
        for idx, layer in enumerate(self.features):
            x = layer(x)
            if idx in self.out_index_set:
                outputs.append(x)
            if idx >= self.max_out_index:
                break
        if len(outputs) != len(self.out_indices):
            raise RuntimeError(f"requested out_indices {list(self.out_indices)} but got {len(outputs)} outputs")
        return outputs


def _load_feature_weights(module: nn.Module, weight_path: str, min_match_ratio: float = 0.75) -> dict[str, Any]:
    path = Path(weight_path)
    if not path.exists():
        raise FileNotFoundError(f"perceptual weight_path does not exist: {weight_path}")
    if not 0.0 <= float(min_match_ratio) <= 1.0:
        raise ValueError("min_match_ratio must be in [0, 1]")
    state: Any = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(state, dict):
        for key in ("state_dict", "model", "module"):
            if key in state and isinstance(state[key], dict):
                state = state[key]
                break
    if not isinstance(state, dict):
        raise ValueError(f"unsupported perceptual checkpoint format: {weight_path}")
    candidates = [
        ("original", state),
        ("strip_module", _strip_prefixes(state, ("module.",))),
        ("strip_wrappers", _strip_prefixes(state, ("module.", "model.", "extractor."))),
        ("model_prefix", _add_prefix(_strip_prefixes(state, ("module.", "model.", "extractor.")), "model.")),
        ("features_prefix", _add_prefix(_strip_prefixes(state, ("module.", "model.", "extractor.", "features.")), "features.")),
    ]
    best: dict[str, Any] | None = None
    for name, candidate in candidates:
        compatible, report = _compatible_state_dict(module.state_dict(), candidate, candidate_name=name)
        if best is None or report["match_ratio"] > best["match_ratio"]:
            best = {**report, "compatible": compatible}
        if report["match_ratio"] >= float(min_match_ratio):
            module.load_state_dict(compatible, strict=False)
            return report
    assert best is not None
    raise ValueError(
        "perceptual checkpoint match ratio too low for "
        f"{weight_path}: best_candidate={best['candidate']} "
        f"match_ratio={best['match_ratio']:.3f} "
        f"matched={best['matched_keys']}/{best['target_keys']} "
        f"min_required={float(min_match_ratio):.3f}; "
        f"missing_examples={best['missing_examples']}; "
        f"unexpected_examples={best['unexpected_examples']}; "
        f"shape_mismatch_examples={best['shape_mismatch_examples']}"
    )


def _compatible_state_dict(
    target_state: dict[str, torch.Tensor],
    candidate: dict[str, Any],
    candidate_name: str,
    max_examples: int = 8,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    compatible: dict[str, torch.Tensor] = {}
    shape_mismatch = []
    unexpected = []
    for key, value in candidate.items():
        if key not in target_state:
            unexpected.append(key)
            continue
        if not isinstance(value, torch.Tensor):
            shape_mismatch.append({"key": key, "checkpoint": type(value).__name__, "target": list(target_state[key].shape)})
            continue
        if tuple(value.shape) != tuple(target_state[key].shape):
            shape_mismatch.append({"key": key, "checkpoint": list(value.shape), "target": list(target_state[key].shape)})
            continue
        compatible[key] = value
    missing = [key for key in target_state if key not in compatible]
    target_count = len(target_state)
    ratio = len(compatible) / target_count if target_count else 1.0
    report = {
        "candidate": candidate_name,
        "matched_keys": len(compatible),
        "target_keys": target_count,
        "match_ratio": ratio,
        "missing_keys": len(missing),
        "unexpected_keys": len(unexpected),
        "shape_mismatch_keys": len(shape_mismatch),
        "missing_examples": missing[:max_examples],
        "unexpected_examples": unexpected[:max_examples],
        "shape_mismatch_examples": shape_mismatch[:max_examples],
    }
    return compatible, report


def _strip_prefixes(state: dict[str, Any], prefixes: tuple[str, ...]) -> dict[str, Any]:
    cleaned = {}
    for key, value in state.items():
        new_key = key
        changed = True
        while changed:
            changed = False
            for prefix in prefixes:
                if new_key.startswith(prefix):
                    new_key = new_key[len(prefix) :]
                    changed = True
        cleaned[new_key] = value
    return cleaned


def _add_prefix(state: dict[str, Any], prefix: str) -> dict[str, Any]:
    return {key if key.startswith(prefix) else f"{prefix}{key}": value for key, value in state.items()}
