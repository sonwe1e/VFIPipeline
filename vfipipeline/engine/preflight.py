from __future__ import annotations

import logging
import math
import re
from typing import Any

import torch
from torch import nn

from vfipipeline.config.schema import Config
from vfipipeline.engine.device import move_to_device
from vfipipeline.losses import LossComputer
from vfipipeline.models import forward_model
from vfipipeline.utils.selectors import resolve_selector, tensor_summary


_SCALE_SELECTOR_RE = re.compile(r"^outputs\.scale(?P<scale>[1-9][0-9]*)\.")
_IMAGE_LOSS_TYPES = {"charbonnier", "l1", "mse", "ssim", "edge", "perceptual", "convnext_perceptual", "lpips_style"}
_FLOW_LOSS_TYPES = {"flow_epe"}


def _iter_output_tensors(outputs: dict[str, dict[str, Any]]):
    for scale, values in outputs.items():
        if not isinstance(values, dict):
            raise TypeError(f"outputs.{scale} must be a dict")
        for key, value in values.items():
            if isinstance(value, torch.Tensor):
                yield f"outputs.{scale}.{key}", value


def run_preflight(
    cfg: Config,
    model: nn.Module,
    output_adapter: Any,
    loss_computer: LossComputer,
    batch: dict[str, Any],
    device: torch.device,
    logger: logging.Logger,
    eval_metric_computer: Any | None = None,
) -> dict[str, Any]:
    model.train()
    batch = move_to_device(batch, device)
    with torch.enable_grad():
        raw_outputs = forward_model(model, batch, cfg.model)
        outputs = output_adapter(raw_outputs)
        root = {"batch": batch, "outputs": outputs}
        report = {
            "batch": {},
            "outputs": {},
            "selector_checks": {},
            "losses": {},
            "eval_metrics": {},
        }
        for key in ["img0", "img1"]:
            tensor = resolve_selector(root, f"batch.inputs.{key}")
            _check_image_tensor(f"batch.inputs.{key}", tensor)
            report["batch"][f"inputs.{key}"] = tensor_summary(tensor)
        target = resolve_selector(root, "batch.targets.middle")
        _check_image_tensor("batch.targets.middle", target)
        report["batch"]["targets.middle"] = tensor_summary(target)

        batch_size = target.shape[0]
        for selector, tensor in _iter_output_tensors(outputs):
            if tensor.shape[0] != batch_size:
                raise ValueError(f"{selector} batch dim {tensor.shape[0]} != target batch dim {batch_size}")
            if not tensor.dtype.is_floating_point:
                raise TypeError(f"{selector} dtype must be floating point, got {tensor.dtype}")
            if tensor.ndim != 4:
                raise ValueError(f"{selector} must be BCHW tensor, got shape {tuple(tensor.shape)}")
            _check_named_output_semantics(selector, tensor, batch_size, target)
            report["outputs"][selector] = tensor_summary(tensor)

        report["selector_checks"] = _check_configured_selector_semantics(cfg, root, batch_size, target)
        result = loss_computer(root, step=0, force_active=True)
        if eval_metric_computer is not None:
            report["eval_metrics"] = eval_metric_computer.check(root, batch_size)
        result.total.backward()
        model.zero_grad(set_to_none=True)
        report["losses"] = result.values

    if cfg.runtime.static_graph:
        usage_by_step = {}
        reference = None
        reference_step = 0
        for step in _static_graph_check_steps(cfg):
            usage = _parameter_usage(cfg, model, output_adapter, loss_computer, batch, step=step)
            usage_by_step[step] = usage
            if reference is None:
                reference = usage
                reference_step = step
            elif usage != reference:
                changed = [index for index, (left, right) in enumerate(zip(reference, usage)) if left != right]
                raise ValueError(
                    "runtime.static_graph=True is unsafe: parameter usage changed across interval combinations "
                    f"(step {reference_step} vs {step}, changed parameter indices {changed[:20]}). "
                    "Use zero-anchor-compatible losses with stable branches or set static_graph=False."
                )
        if reference is None:
            raise ValueError(
                "runtime.static_graph=True could not be validated because no interval check steps were produced."
            )

    logger.info("preflight passed: %s", report)
    return report


def _check_image_tensor(selector: str, tensor: torch.Tensor) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{selector} must resolve to a tensor")
    if tensor.ndim != 4:
        raise ValueError(f"{selector} must be BCHW, got shape {tuple(tensor.shape)}")
    if not tensor.dtype.is_floating_point:
        raise TypeError(f"{selector} dtype must be floating point")
    if tensor.shape[1] not in {1, 2, 3, 4}:
        raise ValueError(f"{selector} has unusual channel count {tensor.shape[1]}")


def _check_configured_selector_semantics(
    cfg: Config,
    root: dict[str, Any],
    batch_size: int,
    reference_image: torch.Tensor,
) -> dict[str, Any]:
    report: dict[str, Any] = {}
    for loss in cfg.losses:
        pred_kind = _infer_loss_selector_kind(loss.type, loss.pred, role="pred")
        pred = _resolve_tensor_selector(root, loss.pred, f"loss {loss.name} pred")
        _check_semantic_tensor(
            f"loss {loss.name} pred",
            loss.pred,
            pred,
            pred_kind,
            batch_size=batch_size,
            reference_image=reference_image,
        )
        report[f"losses.{loss.name}.pred"] = {"kind": pred_kind, **tensor_summary(pred)}

        target = None
        target_kind = None
        if loss.target:
            target_kind = _infer_loss_selector_kind(loss.type, loss.target, role="target")
            target = _resolve_tensor_selector(root, loss.target, f"loss {loss.name} target")
            _check_semantic_tensor(
                f"loss {loss.name} target",
                loss.target,
                target,
                target_kind,
                batch_size=batch_size,
                reference_image=reference_image,
            )
            _check_pair_compatibility(loss.name, loss.type, pred, target, pred_kind, target_kind)
            report[f"losses.{loss.name}.target"] = {"kind": target_kind, **tensor_summary(target)}

        if loss.mask:
            mask = _resolve_tensor_selector(root, loss.mask, f"loss {loss.name} mask")
            _check_semantic_tensor(
                f"loss {loss.name} mask",
                loss.mask,
                mask,
                "mask",
                batch_size=batch_size,
                reference_image=reference_image,
            )
            report[f"losses.{loss.name}.mask"] = {"kind": "mask", **tensor_summary(mask)}

    for metric in cfg.eval_metrics:
        pred = _resolve_tensor_selector(root, metric.pred, f"eval metric {metric.name} pred")
        target = _resolve_tensor_selector(root, metric.target, f"eval metric {metric.name} target")
        _check_semantic_tensor(
            f"eval metric {metric.name} pred",
            metric.pred,
            pred,
            "image",
            batch_size=batch_size,
            reference_image=reference_image,
        )
        _check_semantic_tensor(
            f"eval metric {metric.name} target",
            metric.target,
            target,
            "image",
            batch_size=batch_size,
            reference_image=reference_image,
        )
        _check_pair_compatibility(metric.name, metric.type, pred, target, "image", "image", context="eval metric")
        report[f"eval_metrics.{metric.name}.pred"] = {"kind": "image", **tensor_summary(pred)}
        report[f"eval_metrics.{metric.name}.target"] = {"kind": "image", **tensor_summary(target)}
    return report


def _resolve_tensor_selector(root: dict[str, Any], selector: str, context: str) -> torch.Tensor:
    value = resolve_selector(root, selector)
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{context} selector {selector!r} must resolve to a tensor, got {type(value).__name__}")
    return value


def _check_named_output_semantics(selector: str, tensor: torch.Tensor, batch_size: int, reference_image: torch.Tensor) -> None:
    kind = _infer_kind_from_selector(selector)
    if kind is None:
        return
    _check_semantic_tensor(
        "model output",
        selector,
        tensor,
        kind,
        batch_size=batch_size,
        reference_image=reference_image,
    )


def _check_semantic_tensor(
    context: str,
    selector: str,
    tensor: torch.Tensor,
    kind: str,
    *,
    batch_size: int,
    reference_image: torch.Tensor,
) -> None:
    if tensor.ndim != 4:
        raise ValueError(f"{context} selector {selector!r} must be BCHW, got shape {tuple(tensor.shape)}")
    if tensor.shape[0] != batch_size:
        raise ValueError(f"{context} selector {selector!r} batch dim {tensor.shape[0]} != expected {batch_size}")
    if kind in {"image", "flow", "tensor"} and not tensor.dtype.is_floating_point:
        raise TypeError(f"{context} selector {selector!r} dtype must be floating point, got {tensor.dtype}")
    if kind == "mask" and not (tensor.dtype.is_floating_point or tensor.dtype == torch.bool):
        raise TypeError(f"{context} selector {selector!r} mask dtype must be floating point or bool, got {tensor.dtype}")

    channels = tensor.shape[1]
    reference_channels = reference_image.shape[1]
    if kind == "image":
        if channels not in {1, 3, 4}:
            raise ValueError(f"{context} selector {selector!r} image tensor must have 1, 3, or 4 channels, got {channels}")
        if channels != reference_channels:
            raise ValueError(
                f"{context} selector {selector!r} image channels {channels} != target image channels {reference_channels}"
            )
    elif kind == "flow":
        if channels != 2:
            raise ValueError(f"{context} selector {selector!r} flow tensor must have 2 channels, got {channels}")
    elif kind == "mask":
        if channels != 1:
            raise ValueError(f"{context} selector {selector!r} mask tensor must have 1 channel, got {channels}")
    elif kind == "tensor":
        pass
    else:
        raise ValueError(f"unknown semantic tensor kind {kind!r}")

    _check_scale_semantics(context, selector, tensor, reference_image)
    if selector.startswith("batch.masks."):
        ref_hw = tuple(reference_image.shape[-2:])
        if tuple(tensor.shape[-2:]) != ref_hw:
            raise ValueError(
                f"{context} selector {selector!r} mask spatial shape {tuple(tensor.shape[-2:])} "
                f"must match target image spatial shape {ref_hw}"
            )


def _check_pair_compatibility(
    name: str,
    item_type: str,
    pred: torch.Tensor,
    target: torch.Tensor,
    pred_kind: str,
    target_kind: str,
    context: str = "loss",
) -> None:
    if item_type in _FLOW_LOSS_TYPES or pred_kind == "flow" or target_kind == "flow":
        if pred_kind != "flow" or target_kind != "flow":
            raise ValueError(f"{context} {name} flow supervision requires both pred and target selectors to be flow tensors")
        return
    if item_type in _IMAGE_LOSS_TYPES or pred_kind == "image" or target_kind == "image":
        if pred_kind != "image" or target_kind != "image":
            raise ValueError(f"{context} {name} image supervision requires both pred and target selectors to be image tensors")
        if pred.shape[1] != target.shape[1]:
            raise ValueError(f"{context} {name} pred channels {pred.shape[1]} != target channels {target.shape[1]}")


def _infer_loss_selector_kind(loss_type: str, selector: str, role: str) -> str:
    if role == "mask":
        return "mask"
    if loss_type in _FLOW_LOSS_TYPES:
        return "flow"
    if loss_type in _IMAGE_LOSS_TYPES:
        return "image"
    inferred = _infer_kind_from_selector(selector)
    if inferred is not None:
        return inferred
    return "tensor"


def _infer_kind_from_selector(selector: str) -> str | None:
    leaf = selector.rsplit(".", 1)[-1].lower()
    if selector.startswith("batch.masks.") or "mask" in leaf or leaf == "region_weight":
        return "mask"
    if selector in {"batch.flow_gt", "batch.flows.flow_gt"} or "flow" in leaf:
        return "flow"
    image_names = {"img0", "img1", "imgt_pred", "middle", "warped_img0", "warped_img1", "warped_img", "image"}
    if leaf in image_names or "img" in leaf:
        return "image"
    return None


def _check_scale_semantics(context: str, selector: str, tensor: torch.Tensor, reference_image: torch.Tensor) -> None:
    match = _SCALE_SELECTOR_RE.match(selector)
    if match is None:
        return
    scale = int(match.group("scale"))
    ref_h, ref_w = (int(v) for v in reference_image.shape[-2:])
    allowed_h = _scaled_size_candidates(ref_h, scale)
    allowed_w = _scaled_size_candidates(ref_w, scale)
    got_h, got_w = (int(v) for v in tensor.shape[-2:])
    if got_h not in allowed_h or got_w not in allowed_w:
        allowed = sorted((h, w) for h in allowed_h for w in allowed_w)
        raise ValueError(
            f"{context} selector {selector!r} spatial shape {(got_h, got_w)} does not match "
            f"semantic scale{scale} from target spatial {(ref_h, ref_w)}; allowed shapes are {allowed}"
        )


def _scaled_size_candidates(size: int, scale: int) -> set[int]:
    exact = size / scale
    return {max(1, int(math.floor(exact))), max(1, int(math.ceil(exact))), max(1, int(round(exact)))}


def _parameter_usage(cfg: Config, model: nn.Module, output_adapter: Any, loss_computer: LossComputer, batch: dict[str, Any], step: int) -> tuple[bool, ...]:
    model.zero_grad(set_to_none=True)
    raw = forward_model(model, batch, cfg.model)
    outputs = output_adapter(raw)
    result = loss_computer({"batch": batch, "outputs": outputs}, step=step, force_active=False)
    result.total.backward()
    usage = tuple(param.grad is not None for param in model.parameters() if param.requires_grad)
    model.zero_grad(set_to_none=True)
    return usage


def _static_graph_check_steps(cfg: Config, max_lcm: int = 256) -> range:
    intervals = [loss.interval for loss in cfg.losses if loss.interval > 0]
    if not intervals:
        return range(1)
    lcm = 1
    for interval in intervals:
        lcm = math.lcm(lcm, int(interval))
        if lcm > max_lcm:
            raise ValueError(
                "runtime.static_graph=True interval validation is too large: "
                f"LCM of configured loss intervals exceeds {max_lcm}. "
                "Use smaller intervals, split training into stable phases, or set static_graph=False."
            )
    return range(lcm)
