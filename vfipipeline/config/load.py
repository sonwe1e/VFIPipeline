from __future__ import annotations

import copy
import dataclasses
import math
from pathlib import Path
from typing import Any, Type, TypeVar, get_args, get_origin, get_type_hints

import yaml

from .schema import Config

T = TypeVar("T")
PERCEPTUAL_LOSS_TYPES = {"perceptual", "convnext_perceptual", "lpips_style"}
IMAGE_LOSS_TYPES = {"charbonnier", "l1", "mse", "ssim", "edge"} | PERCEPTUAL_LOSS_TYPES
FLOW_LOSS_TYPES = {"flow_epe"}
TARGETLESS_LOSS_TYPES = {"smoothness"}
BUILTIN_LOSS_TYPES = IMAGE_LOSS_TYPES | FLOW_LOSS_TYPES | TARGETLESS_LOSS_TYPES


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _parse_value(raw: str) -> Any:
    try:
        return yaml.safe_load(raw)
    except Exception:
        return raw


def apply_overrides(data: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    result = copy.deepcopy(data)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override {item!r} must be key=value")
        key, value = item.split("=", 1)
        tokens = _parse_override_key(key, item)
        _assign_override(result, tokens, _parse_value(value), item)
    return result


def _parse_override_key(key: str, raw_item: str) -> list[str]:
    if not key or key.strip() != key:
        raise ValueError(f"Override {raw_item!r} has invalid key whitespace")
    tokens = key.split(".")
    if any(not token for token in tokens):
        raise ValueError(f"Override {raw_item!r} contains an empty path token")
    return tokens


def _assign_override(root: dict[str, Any], tokens: list[str], value: Any, raw_item: str) -> None:
    current: Any = root
    traversed: list[str] = []
    for token in tokens[:-1]:
        if isinstance(current, list):
            index = _override_list_index(current, token, raw_item, traversed)
            current = current[index]
        elif isinstance(current, dict):
            if token not in current:
                current[token] = {}
            current = current[token]
        else:
            path = ".".join(traversed) if traversed else "<root>"
            raise ValueError(f"Override {raw_item!r} cannot descend into scalar at {path}")
        traversed.append(token)
    final = tokens[-1]
    if isinstance(current, list):
        index = _override_list_index(current, final, raw_item, traversed)
        current[index] = value
    elif isinstance(current, dict):
        current[final] = value
    else:
        path = ".".join(traversed) if traversed else "<root>"
        raise ValueError(f"Override {raw_item!r} cannot assign into scalar at {path}")


def _override_list_index(values: list[Any], token: str, raw_item: str, traversed: list[str]) -> int:
    path = ".".join(traversed) if traversed else "<root>"
    if not token.isdigit():
        raise ValueError(f"Override {raw_item!r} expected a non-negative list index at {path}, got {token!r}")
    index = int(token)
    if index >= len(values):
        raise ValueError(f"Override {raw_item!r} list index {index} out of range at {path} (length {len(values)})")
    return index


def _convert_dataclass(cls: Type[T], value: Any) -> T:
    if value is None:
        value = {}
    if not dataclasses.is_dataclass(cls):
        return value  # type: ignore[return-value]
    fields = {f.name: f for f in dataclasses.fields(cls)}
    hints = get_type_hints(cls)
    kwargs: dict[str, Any] = {}
    for name, field in fields.items():
        raw = value.get(name, dataclasses.MISSING) if isinstance(value, dict) else dataclasses.MISSING
        if raw is dataclasses.MISSING:
            if field.default is not dataclasses.MISSING:
                kwargs[name] = field.default
            elif field.default_factory is not dataclasses.MISSING:  # type: ignore[attr-defined]
                kwargs[name] = field.default_factory()  # type: ignore[misc]
            else:
                raise ValueError(f"Missing required config field {name}")
        else:
            kwargs[name] = _convert_value(hints.get(name, field.type), raw)
    if isinstance(value, dict):
        extra = sorted(set(value) - set(fields))
        if extra:
            raise ValueError(f"Unknown fields for {cls.__name__}: {extra}")
    return cls(**kwargs)


def _convert_value(annotation: Any, value: Any) -> Any:
    origin = get_origin(annotation)
    args = get_args(annotation)
    if dataclasses.is_dataclass(annotation):
        return _convert_dataclass(annotation, value)
    if origin is list and args:
        return [_convert_value(args[0], item) for item in (value or [])]
    if origin is dict:
        return dict(value or {})
    if origin is not None and type(None) in args:
        if value is None:
            return None
        non_none = [arg for arg in args if arg is not type(None)][0]
        return _convert_value(non_none, value)
    return value


def load_config(path: str | Path, overrides: list[str] | None = None) -> Config:
    raw = _load_yaml(Path(path))
    try:
        from omegaconf import OmegaConf

        schema = OmegaConf.structured(Config)
        try:
            merged = OmegaConf.merge(schema, raw)
            if overrides:
                for item in overrides:
                    if "=" not in item:
                        raise ValueError(f"Override {item!r} must be key=value")
                    key, _ = item.split("=", 1)
                    _parse_override_key(key, item)
                merged = OmegaConf.merge(merged, OmegaConf.from_dotlist(overrides))
        except Exception as exc:
            if isinstance(exc, ValueError):
                raise
            raise ValueError(f"config merge/override failed: {exc}") from exc
        data = OmegaConf.to_container(merged, resolve=True)
        cfg = _convert_dataclass(Config, data)
    except ImportError:
        data = apply_overrides(raw, overrides or [])
        cfg = _convert_dataclass(Config, data)
    validate_config(cfg)
    return cfg


def validate_config(cfg: Config) -> None:
    _validate_runtime_config(cfg.runtime)
    for field in ("detect_anomaly", "skip_non_finite", "test_at_end", "weights_only"):
        _validate_bool(getattr(cfg.trainer, field), f"trainer.{field}")
    if cfg.trainer.max_steps <= 0:
        raise ValueError("trainer.max_steps must be positive")
    if cfg.trainer.gradient_accumulation_steps <= 0:
        raise ValueError("trainer.gradient_accumulation_steps must be positive")
    if cfg.trainer.log_interval <= 0:
        raise ValueError("trainer.log_interval must be positive")
    if cfg.trainer.val_interval <= 0:
        raise ValueError("trainer.val_interval must be positive")
    if cfg.trainer.test_interval < 0:
        raise ValueError("trainer.test_interval must be non-negative")
    if cfg.trainer.checkpoint_interval <= 0:
        raise ValueError("trainer.checkpoint_interval must be positive")
    _validate_accumulation_interval_alignment(cfg.trainer)
    _validate_loader_config(cfg.data.train_loader, "data.train_loader")
    _validate_loader_config(cfg.data.val_loader, "data.val_loader")
    _validate_bool(cfg.data.sample_with_replacement, "data.sample_with_replacement")
    if not cfg.data.sample_with_replacement:
        raise ValueError("data.sample_with_replacement=false is not supported in v1; hierarchical training sampling is with replacement")
    if cfg.data.samples_per_epoch <= 0:
        raise ValueError("data.samples_per_epoch must be positive")
    if cfg.optimizer.type.lower() not in {"adamw", "adam", "sgd"}:
        raise ValueError("optimizer.type must be one of: adamw, adam, sgd")
    if cfg.optimizer.lr <= 0:
        raise ValueError("optimizer.lr must be positive")
    if cfg.optimizer.weight_decay < 0:
        raise ValueError("optimizer.weight_decay cannot be negative")
    if cfg.scheduler.type.lower() not in {"none", "cosine", "step"}:
        raise ValueError("scheduler.type must be one of: none, cosine, step")
    if cfg.scheduler.warmup_steps < 0:
        raise ValueError("scheduler.warmup_steps must be non-negative")
    _validate_scheduler_args(cfg.scheduler)
    _validate_model_forward_config(cfg.model)
    _validate_optimizer_param_groups(cfg.optimizer.param_groups)
    _validate_freeze_schedules(cfg.trainer.freeze_schedules)
    _validate_gradient_clip_config(cfg.trainer.gradient_clip)
    if cfg.trainer.freeze_strategy not in {"auto", "requires_grad", "grad_mask"}:
        raise ValueError("trainer.freeze_strategy must be one of: auto, requires_grad, grad_mask")
    if cfg.trainer.freeze_schedules and cfg.runtime.ddp and cfg.trainer.freeze_strategy == "requires_grad":
        raise ValueError("trainer.freeze_strategy=requires_grad is not DDP-safe; use auto or grad_mask")
    _validate_ema_config(cfg.trainer.ema)
    if cfg.logging.flow_visual_max_magnitude is not None and cfg.logging.flow_visual_max_magnitude <= 0:
        raise ValueError("logging.flow_visual_max_magnitude must be positive when set")
    if cfg.logging.async_visual_queue <= 0:
        raise ValueError("logging.async_visual_queue must be positive")
    if cfg.logging.visual_interval <= 0:
        raise ValueError("logging.visual_interval must be positive")
    if cfg.logging.curve_interval < 0:
        raise ValueError("logging.curve_interval must be non-negative")
    _validate_fixed_sample_ids(cfg.logging.fixed_val_sample_ids, "logging.fixed_val_sample_ids")
    if cfg.checkpoint.keep_last < 0:
        raise ValueError("checkpoint.keep_last must be non-negative")
    if not cfg.checkpoint.monitor:
        raise ValueError("checkpoint.monitor must be non-empty")
    if cfg.checkpoint.mode not in {"min", "max"}:
        raise ValueError("checkpoint.mode must be one of: min, max")
    _validate_augmentation_config(cfg.data.augmentation, "data.augmentation")
    _validate_augmentation_config(cfg.data.val_augmentation, "data.val_augmentation")
    _validate_affine_config(cfg.data.augmentation.affine, "data.augmentation.affine")
    _validate_affine_config(cfg.data.val_augmentation.affine, "data.val_augmentation.affine")
    _validate_overlay_config(cfg.data.augmentation.overlay, "data.augmentation.overlay")
    _validate_overlay_config(cfg.data.val_augmentation.overlay, "data.val_augmentation.overlay")
    _validate_loss_names(cfg.losses)
    for loss in cfg.losses:
        if loss.interval <= 0:
            raise ValueError(f"loss {loss.name} interval must be positive")
        if loss.weight < 0:
            raise ValueError(f"loss {loss.name} weight cannot be negative")
        _validate_loss_type_and_semantics(loss)
        _validate_ohem_config(loss.ohem, f"loss {loss.name} ohem")
        for selector_name, selector in (("pred", loss.pred), ("target", loss.target), ("mask", loss.mask)):
            if selector:
                _validate_selector_syntax(selector, f"loss {loss.name} {selector_name}", allowed_roots={"batch", "outputs"})
                _validate_mask_selector(selector, f"loss {loss.name} {selector_name}")
        if loss.type in PERCEPTUAL_LOSS_TYPES and loss.args.get("pretrained", False):
            raise ValueError(f"loss {loss.name} perceptual pretrained=True would require network/download behavior; use local weight_path")
        if loss.type in PERCEPTUAL_LOSS_TYPES:
            _validate_perceptual_args(loss.args, f"loss {loss.name}")
    _validate_eval_metrics(cfg.eval_metrics)
    _validate_sources(cfg.data.train_sources, "data.train_sources", require_positive_total=True)
    _validate_sources(cfg.data.val_sources, "data.val_sources", require_positive_total=False)
    _validate_sources(cfg.data.test_sources, "data.test_sources", require_positive_total=False)
    if cfg.data.split_overlap_policy not in {"error", "warn", "ignore"}:
        raise ValueError("data.split_overlap_policy must be one of: error, warn, ignore")
    if cfg.data.sample_error_policy not in {"error", "placeholder"}:
        raise ValueError("data.sample_error_policy must be one of: error, placeholder")
    _validate_optional_ratio(cfg.data.max_train_load_error_sample_ratio, "data.max_train_load_error_sample_ratio")
    _validate_optional_ratio(cfg.data.max_eval_load_error_sample_ratio, "data.max_eval_load_error_sample_ratio")
    if cfg.data.val_augmentation.enabled:
        _validate_eval_augmentation(cfg.data.val_augmentation)


def _validate_mask_selector(selector: str, context: str) -> None:
    prefix = "batch.masks."
    if not selector.startswith(prefix):
        return
    key = selector[len(prefix) :]
    known = {"text_mask", "sprite_mask", "motion_union_mask", "region_weight"}
    if not key:
        raise ValueError(f"{context} selector must name a concrete mask")
    if key == "overlay_mask":
        raise ValueError(f"{context} uses deprecated overlay_mask; use typed masks {sorted(known)}")
    if key not in known:
        raise ValueError(f"{context} references unknown mask {key!r}; known masks are {sorted(known)}")


def _validate_runtime_config(runtime: Any) -> None:
    if runtime.device not in {"auto", "cpu", "cuda", "npu", "ascend"}:
        raise ValueError("runtime.device must be one of: auto, cpu, cuda, npu, ascend")
    if runtime.amp_dtype not in {"fp32", "fp16", "bf16"}:
        raise ValueError("runtime.amp_dtype must be one of: fp32, fp16, bf16")
    for field in ("ddp", "find_unused_parameters", "static_graph"):
        _validate_bool(getattr(runtime, field), f"runtime.{field}")


def _validate_loader_config(loader: Any, context: str) -> None:
    _validate_bool(loader.persistent_workers, f"{context}.persistent_workers")
    _validate_bool(loader.pin_memory, f"{context}.pin_memory")
    if loader.batch_size_per_device <= 0:
        raise ValueError(f"{context}.batch_size_per_device must be positive")
    if loader.num_workers < 0:
        raise ValueError(f"{context}.num_workers must be non-negative")
    if loader.prefetch_factor <= 0:
        raise ValueError(f"{context}.prefetch_factor must be positive")
    if loader.persistent_workers and loader.num_workers <= 0:
        raise ValueError(f"{context}.persistent_workers requires num_workers > 0")


def _validate_optional_ratio(value: Any, context: str) -> None:
    if value is None:
        return
    if isinstance(value, bool):
        raise ValueError(f"{context} must be in [0, 1] when set")
    ratio = float(value)
    if not math.isfinite(ratio) or ratio < 0.0 or ratio > 1.0:
        raise ValueError(f"{context} must be in [0, 1] when set")


def _validate_fixed_sample_ids(values: Any, context: str) -> None:
    if not isinstance(values, list):
        raise ValueError(f"{context} must be a list of unique non-empty strings")
    seen: set[str] = set()
    for index, value in enumerate(values):
        item = f"{context}[{index}]"
        if not isinstance(value, str) or not value:
            raise ValueError(f"{item} must be a non-empty string")
        if value != value.strip():
            raise ValueError(f"{item} must not contain leading or trailing whitespace")
        if value in seen:
            raise ValueError(f"{context} contains duplicate sample id {value!r}")
        seen.add(value)


def _validate_bool(value: Any, context: str) -> None:
    if not isinstance(value, bool):
        raise ValueError(f"{context} must be boolean")


def _validate_probability(value: Any, context: str) -> None:
    if isinstance(value, bool):
        raise ValueError(f"{context} must be in [0, 1]")
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0.0 or parsed > 1.0:
        raise ValueError(f"{context} must be in [0, 1]")


def _validate_augmentation_config(aug: Any, context: str) -> None:
    _validate_bool(aug.enabled, f"{context}.enabled")
    _validate_optional_hw_size(aug.resize, f"{context}.resize")
    _validate_optional_hw_size(aug.crop_size, f"{context}.crop_size")
    if aug.resize and aug.crop_size:
        rh, rw = aug.resize
        ch, cw = aug.crop_size
        if ch > rh or cw > rw:
            raise ValueError(f"{context}.crop_size cannot exceed resize size")
    if aug.crop_mode not in {"random", "center"}:
        raise ValueError(f"{context}.crop_mode must be one of: random, center")
    if aug.color_mode not in {"consistent", "per_frame", "none"}:
        raise ValueError(f"{context}.color_mode must be one of: consistent, per_frame, none")
    _validate_probability(aug.horizontal_flip_prob, f"{context}.horizontal_flip_prob")
    _validate_probability(aug.temporal_reverse_prob, f"{context}.temporal_reverse_prob")
    if isinstance(aug.color_jitter_strength, bool):
        raise ValueError(f"{context}.color_jitter_strength must be non-negative")
    jitter = float(aug.color_jitter_strength)
    if not math.isfinite(jitter) or jitter < 0.0:
        raise ValueError(f"{context}.color_jitter_strength must be non-negative")
    _validate_focus_crop_config(aug.focus_crop, f"{context}.focus_crop")


def _validate_optional_hw_size(value: Any, context: str) -> None:
    if value is None:
        return
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{context} must be a two-item [height, width] list")
    _validate_strict_positive_int(value[0], f"{context}[0]")
    _validate_strict_positive_int(value[1], f"{context}[1]")


def _validate_accumulation_interval_alignment(trainer: Any) -> None:
    accum = int(trainer.gradient_accumulation_steps)
    if accum <= 1:
        return
    checks = [
        ("trainer.val_interval", int(trainer.val_interval)),
        ("trainer.checkpoint_interval", int(trainer.checkpoint_interval)),
    ]
    if int(trainer.test_interval) > 0:
        checks.append(("trainer.test_interval", int(trainer.test_interval)))
    for name, value in checks:
        if value % accum != 0:
            raise ValueError(f"{name} must be divisible by trainer.gradient_accumulation_steps to avoid checkpoint/eval during partial accumulation")


def _validate_sources(sources: list[Any], context: str, require_positive_total: bool) -> None:
    seen: set[str] = set()
    total = 0.0
    for index, source in enumerate(sources):
        item = f"{context}[{index}]"
        if not isinstance(source.name, str) or not source.name.strip():
            raise ValueError(f"{item}.name must be non-empty")
        if source.name in seen:
            raise ValueError(f"{context} contains duplicate source name {source.name!r}")
        seen.add(source.name)
        if not isinstance(source.manifest, str) or not source.manifest.strip():
            raise ValueError(f"{item}.manifest must be non-empty")
        weight = float(source.weight)
        if not math.isfinite(weight):
            raise ValueError(f"{item}.weight must be finite")
        if weight < 0:
            raise ValueError(f"{item}.weight must be non-negative")
        total += weight
    if sources and require_positive_total and total <= 0:
        raise ValueError(f"{context} weights must sum to a positive value")


def _validate_loss_names(losses: list[Any]) -> None:
    reserved = {"total"}
    seen: set[str] = set()
    for loss in losses:
        if not loss.name:
            raise ValueError("loss name must be non-empty")
        if "/" in loss.name:
            raise ValueError(f"loss name {loss.name!r} must not contain '/'")
        if loss.name in reserved:
            raise ValueError(f"loss name {loss.name!r} is reserved")
        if loss.name in seen:
            raise ValueError(f"duplicate loss name {loss.name!r}")
        seen.add(loss.name)


def _validate_loss_type_and_semantics(loss: Any) -> None:
    if loss.type not in BUILTIN_LOSS_TYPES:
        known = ", ".join(sorted(BUILTIN_LOSS_TYPES))
        raise ValueError(f"unknown loss type {loss.type!r}; known losses are: {known}")
    if loss.type in IMAGE_LOSS_TYPES and not loss.target:
        raise ValueError(f"loss {loss.name} type {loss.type} requires target selector")
    if loss.type in FLOW_LOSS_TYPES:
        if loss.target not in {"batch.flow_gt", "batch.flows.flow_gt"}:
            raise ValueError(f"loss {loss.name} requires flow_gt target selector")
    if loss.type in TARGETLESS_LOSS_TYPES:
        if loss.target:
            raise ValueError(f"loss {loss.name} type {loss.type} does not use target selector")
        if loss.mask:
            raise ValueError(f"loss {loss.name} type {loss.type} does not use mask selector")
        if loss.ohem:
            raise ValueError(f"loss {loss.name} type {loss.type} does not use ohem")


def _validate_model_forward_config(model: Any) -> None:
    if model.forward_mode not in {"selectors", "batch"}:
        raise ValueError("model.forward_mode must be one of: selectors, batch")
    if model.forward_mode == "selectors":
        if not model.forward_inputs and not model.forward_kwargs:
            raise ValueError("model.forward_inputs or model.forward_kwargs must be set when forward_mode=selectors")
        for index, selector in enumerate(model.forward_inputs):
            if not isinstance(selector, str) or not selector:
                raise ValueError(f"model.forward_inputs[{index}] must be a non-empty selector string")
            _validate_selector_syntax(selector, f"model.forward_inputs[{index}]", allowed_roots={"batch"})
        for name, selector in model.forward_kwargs.items():
            if not isinstance(name, str) or not name.isidentifier():
                raise ValueError(f"model.forward_kwargs key {name!r} must be a valid Python identifier")
            if not isinstance(selector, str) or not selector:
                raise ValueError(f"model.forward_kwargs[{name!r}] must be a non-empty selector string")
            _validate_selector_syntax(selector, f"model.forward_kwargs[{name!r}]", allowed_roots={"batch"})


def _validate_ohem_config(ohem: dict[str, Any] | None, context: str) -> None:
    if not ohem:
        return
    ratio = float(ohem.get("ratio", 1.0))
    if ratio <= 0:
        raise ValueError(f"{context}.ratio must be positive")
    scope = str(ohem.get("scope", ohem.get("mode", "all"))).lower()
    allowed_scopes = {"all", "mask", "masked", "region", "region_only"}
    if scope not in allowed_scopes:
        raise ValueError(f"{context}.scope must be one of {sorted(allowed_scopes)}")
    if "mask_threshold" in ohem and float(ohem["mask_threshold"]) < 0:
        raise ValueError(f"{context}.mask_threshold must be non-negative")
    if "apply_mask_weight" in ohem and not isinstance(ohem["apply_mask_weight"], bool):
        raise ValueError(f"{context}.apply_mask_weight must be boolean")


def _validate_eval_metrics(metrics: list[Any]) -> None:
    reserved = {"psnr", "charbonnier", "ssim", "region_psnr", "region_charbonnier"}
    seen: set[str] = set()
    allowed_types = {"perceptual", "convnext_perceptual", "lpips_style"}
    for metric in metrics:
        if not metric.name:
            raise ValueError("eval metric name must be non-empty")
        if "/" in metric.name:
            raise ValueError(f"eval metric {metric.name!r} must not contain '/'")
        if metric.name in reserved:
            raise ValueError(f"eval metric {metric.name!r} conflicts with a built-in metric")
        if metric.name in seen:
            raise ValueError(f"duplicate eval metric name {metric.name!r}")
        seen.add(metric.name)
        if metric.type not in allowed_types:
            raise ValueError(f"unknown eval metric type {metric.type!r}")
        if metric.args.get("pretrained", False):
            raise ValueError(f"eval metric {metric.name} pretrained=True would require network/download behavior; use local weight_path")
        _validate_perceptual_args(metric.args, f"eval metric {metric.name}")
        for selector_name, selector in (("pred", metric.pred), ("target", metric.target)):
            if selector:
                _validate_selector_syntax(selector, f"eval metric {metric.name} {selector_name}", allowed_roots={"batch", "outputs"})
                _validate_mask_selector(selector, f"eval metric {metric.name} {selector_name}")


def _validate_perceptual_args(args: dict[str, Any], context: str) -> None:
    if "backend" in args and args["backend"] not in {"auto", "timm", "torchvision"}:
        raise ValueError(f"{context}.args.backend must be one of: auto, timm, torchvision")
    if "model_name" in args and (not isinstance(args["model_name"], str) or not args["model_name"].strip()):
        raise ValueError(f"{context}.args.model_name must be a non-empty string")
    if "pretrained" in args:
        _validate_bool(args["pretrained"], f"{context}.args.pretrained")
    if "weight_path" in args and args["weight_path"] is not None and (not isinstance(args["weight_path"], str) or not args["weight_path"].strip()):
        raise ValueError(f"{context}.args.weight_path must be a non-empty string path")
    out_indices = args.get("out_indices", [0, 1, 2])
    _validate_perceptual_out_indices(out_indices, f"{context}.args.out_indices")
    if "feature_weights" in args and args["feature_weights"] is not None:
        _validate_perceptual_feature_weights(args["feature_weights"], len(out_indices), f"{context}.args.feature_weights")
    if "max_side" in args:
        _validate_strict_positive_int(args["max_side"], f"{context}.args.max_side")
    if "min_weight_match_ratio" in args:
        if isinstance(args["min_weight_match_ratio"], bool):
            raise ValueError(f"{context}.args.min_weight_match_ratio must be in [0, 1]")
        ratio = float(args["min_weight_match_ratio"])
        if not 0.0 <= ratio <= 1.0:
            raise ValueError(f"{context}.args.min_weight_match_ratio must be in [0, 1]")


def _validate_perceptual_out_indices(value: Any, context: str) -> None:
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(f"{context} must be a non-empty integer list")
    parsed = [_validate_strict_non_negative_int(item, f"{context}[{index}]") for index, item in enumerate(value)]
    if len(set(parsed)) != len(parsed):
        raise ValueError(f"{context} must not contain duplicate indices")


def _validate_perceptual_feature_weights(value: Any, expected: int, context: str) -> None:
    if not isinstance(value, (list, tuple)) or len(value) != expected:
        raise ValueError(f"{context} length must match out_indices length")
    for index, weight in enumerate(value):
        if isinstance(weight, bool):
            raise ValueError(f"{context}[{index}] must be finite and non-negative")
        parsed = float(weight)
        if not math.isfinite(parsed) or parsed < 0:
            raise ValueError(f"{context}[{index}] must be finite and non-negative")


def _validate_strict_positive_int(value: Any, context: str) -> int:
    parsed = _validate_strict_non_negative_int(value, context)
    if parsed <= 0:
        raise ValueError(f"{context} must be a positive integer")
    return parsed


def _validate_strict_non_negative_int(value: Any, context: str) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{context} must be an integer") from None
    if isinstance(value, bool) or parsed != value or parsed < 0:
        raise ValueError(f"{context} must be a non-negative integer")
    return parsed


def _validate_selector_syntax(selector: str, context: str, allowed_roots: set[str]) -> None:
    if not isinstance(selector, str) or not selector:
        raise ValueError(f"{context} selector must be a non-empty string")
    if selector != selector.strip():
        raise ValueError(f"{context} selector must not contain leading or trailing whitespace")
    tokens = selector.split(".")
    if any(token == "" for token in tokens):
        raise ValueError(f"{context} selector {selector!r} contains an empty token")
    root = tokens[0]
    if root not in allowed_roots:
        raise ValueError(f"{context} selector {selector!r} must start with one of {sorted(allowed_roots)}")
    numeric_tokens = [token for token in tokens[1:] if token.isdigit()]
    if numeric_tokens:
        raise ValueError(
            f"{context} selector {selector!r} uses numeric token {numeric_tokens[0]!r}; "
            "list/tuple indexing is disabled, use semantic dict keys"
        )


def _validate_overlay_config(overlay: dict[str, Any], context: str) -> None:
    if not overlay:
        return
    if "enabled" in overlay:
        _validate_bool(overlay["enabled"], f"{context}.enabled")
    for key in ("text", "sprite"):
        if key in overlay:
            _validate_bool(overlay[key], f"{context}.{key}")
    for key in ("alpha_range", "scale_range", "rotation_range"):
        if key not in overlay:
            continue
        value = overlay[key]
        if not isinstance(value, list) or len(value) != 2:
            raise ValueError(f"{context}.{key} must be a two-item list")
        low = _validate_finite_float(value[0], f"{context}.{key}[0]")
        high = _validate_finite_float(value[1], f"{context}.{key}[1]")
        if high < low:
            raise ValueError(f"{context}.{key} must be ordered [min, max]")
        if key == "alpha_range" and (low < 0 or high > 1):
            raise ValueError(f"{context}.alpha_range must stay within [0, 1]")
        if key == "scale_range" and low <= 0:
            raise ValueError(f"{context}.scale_range values must be positive")
    if "alpha" in overlay:
        alpha = _validate_finite_float(overlay["alpha"], f"{context}.alpha")
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"{context}.alpha must stay within [0, 1]")
    if "scale" in overlay:
        scale = _validate_finite_float(overlay["scale"], f"{context}.scale")
        if scale <= 0:
            raise ValueError(f"{context}.scale must be positive")
    if "rotation" in overlay:
        _validate_finite_float(overlay["rotation"], f"{context}.rotation")
    for key in ("sprite_dirs", "font_paths"):
        if key not in overlay:
            continue
        if not isinstance(overlay[key], list):
            raise ValueError(f"{context}.{key} must be a list")
        for index, value in enumerate(overlay[key]):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{context}.{key}[{index}] must be a non-empty string path")
    if "words" in overlay:
        if not isinstance(overlay["words"], list):
            raise ValueError(f"{context}.words must be a list of non-empty strings")
        for index, value in enumerate(overlay["words"]):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{context}.words[{index}] must be a non-empty string")
    if "text_file" in overlay and overlay["text_file"] is not None:
        if not isinstance(overlay["text_file"], str) or not overlay["text_file"].strip():
            raise ValueError(f"{context}.text_file must be a non-empty string path")
    for key in ("text_color", "sprite_color"):
        if key in overlay and overlay[key] is not None:
            _validate_color(overlay[key], f"{context}.{key}")
    for key in ("font_size", "sprite_size"):
        if key in overlay:
            _validate_strict_positive_int(overlay[key], f"{context}.{key}")
    if "motion_radius" in overlay:
        _validate_strict_non_negative_int(overlay["motion_radius"], f"{context}.motion_radius")
    if "region_weight" in overlay:
        weight = _validate_finite_float(overlay["region_weight"], f"{context}.region_weight")
        if weight < 0:
            raise ValueError(f"{context}.region_weight must be non-negative")


def _validate_finite_float(value: Any, context: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{context} must be finite")
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"{context} must be finite")
    return parsed


def _validate_color(value: Any, context: str) -> None:
    if not isinstance(value, (list, tuple)) or len(value) not in {3, 4}:
        raise ValueError(f"{context} must be an RGB or RGBA list")
    for index, channel in enumerate(value):
        if isinstance(channel, bool):
            raise ValueError(f"{context}[{index}] must be in [0, 255]")
        parsed = float(channel)
        if not math.isfinite(parsed) or parsed < 0 or parsed > 255:
            raise ValueError(f"{context}[{index}] must be in [0, 255]")


def _validate_affine_config(affine: dict[str, Any], context: str) -> None:
    if not affine:
        return
    if "enabled" in affine:
        _validate_bool(affine["enabled"], f"{context}.enabled")
    raw_probability = affine.get("probability", affine.get("prob", affine.get("p", 1.0)))
    probability = _validate_finite_float(raw_probability, f"{context}.probability")
    if not 0.0 <= probability <= 1.0:
        raise ValueError(f"{context}.probability must be in [0, 1]")
    for key in ("degrees", "scale", "translate"):
        if key not in affine:
            continue
        value = affine[key]
        if not isinstance(value, list) or len(value) != 2:
            raise ValueError(f"{context}.{key} must be a two-item list")
        low = _validate_finite_float(value[0], f"{context}.{key}[0]")
        high = _validate_finite_float(value[1], f"{context}.{key}[1]")
        if key in {"degrees", "scale"} and high < low:
            raise ValueError(f"{context}.{key} must be ordered [min, max]")
        if key == "scale" and low <= 0:
            raise ValueError(f"{context}.scale values must be positive")
        if key == "translate" and (low < 0 or high < 0 or low > 1 or high > 1):
            raise ValueError(f"{context}.translate values must be ratios in [0, 1]")
    if "fill" in affine:
        fill = affine["fill"]
        if isinstance(fill, list):
            if len(fill) not in {1, 3, 4}:
                raise ValueError(f"{context}.fill list must have length 1, 3, or 4")
            for index, value in enumerate(fill):
                _validate_finite_float(value, f"{context}.fill[{index}]")
        else:
            _validate_finite_float(fill, f"{context}.fill")


def _validate_focus_crop_config(focus_crop: dict[str, Any], context: str) -> None:
    if not focus_crop:
        return
    if "enabled" in focus_crop:
        _validate_bool(focus_crop["enabled"], f"{context}.enabled")
    if "margin_ratio" in focus_crop:
        value = focus_crop["margin_ratio"]
        if not isinstance(value, list) or len(value) != 2:
            raise ValueError(f"{context}.margin_ratio must be a two-item list")
        low, high = float(value[0]), float(value[1])
        if low < 0 or high < 0 or high < low:
            raise ValueError(f"{context}.margin_ratio must be ordered non-negative [min, max]")


def _validate_optimizer_param_groups(groups: list[dict[str, Any]]) -> None:
    for index, group in enumerate(groups):
        context = f"optimizer.param_groups[{index}]"
        _validate_pattern_list(group, context)
        if "lr" in group and float(group["lr"]) <= 0:
            raise ValueError(f"{context}.lr must be positive")
        if "weight_decay" in group and float(group["weight_decay"]) < 0:
            raise ValueError(f"{context}.weight_decay cannot be negative")


def _validate_freeze_schedules(schedules: list[dict[str, Any]]) -> None:
    for index, schedule in enumerate(schedules):
        context = f"trainer.freeze_schedules[{index}]"
        if "enabled" in schedule:
            _validate_bool(schedule["enabled"], f"{context}.enabled")
        if not schedule.get("enabled", True):
            continue
        _validate_pattern_list(schedule, context)
        if int(schedule.get("freeze_until_step", 0)) < 0:
            raise ValueError(f"{context}.freeze_until_step must be non-negative")


def _validate_gradient_clip_config(clip: dict[str, Any]) -> None:
    if not clip:
        return
    clip_type = str(clip.get("type", "norm")).lower()
    if clip_type not in {"norm", "value", "none"}:
        raise ValueError("trainer.gradient_clip.type must be one of: norm, value, none")
    if clip_type == "none":
        return
    if "value" not in clip:
        raise ValueError("trainer.gradient_clip.value must be set when clipping is enabled")
    if float(clip["value"]) < 0:
        raise ValueError("trainer.gradient_clip.value must be non-negative")


def _validate_scheduler_args(scheduler: Any) -> None:
    kind = str(scheduler.type).lower()
    args = scheduler.args or {}
    if "last_epoch" in args:
        raise ValueError("scheduler.args.last_epoch must not be set; resume restores scheduler state from checkpoint")
    if kind == "none":
        if args:
            raise ValueError("scheduler.args must be empty when scheduler.type=none")
        return
    if kind == "cosine":
        _require_positive_int(args, "T_max", "scheduler.args")
        if "eta_min" in args and float(args["eta_min"]) < 0:
            raise ValueError("scheduler.args.eta_min must be non-negative")
        allowed = {"T_max", "eta_min"}
    elif kind == "step":
        _require_positive_int(args, "step_size", "scheduler.args")
        if "gamma" in args and float(args["gamma"]) <= 0:
            raise ValueError("scheduler.args.gamma must be positive")
        allowed = {"step_size", "gamma"}
    else:
        return
    unknown = sorted(set(args) - allowed)
    if unknown:
        raise ValueError(f"scheduler.args has unsupported keys for scheduler.type={kind}: {unknown}")


def _require_positive_int(args: dict[str, Any], key: str, context: str) -> None:
    if key not in args:
        raise ValueError(f"{context}.{key} is required")
    value = args[key]
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{context}.{key} must be a positive integer") from None
    if isinstance(value, bool) or parsed != value or parsed <= 0:
        raise ValueError(f"{context}.{key} must be a positive integer")


def _validate_ema_config(ema: dict[str, Any]) -> None:
    if "enabled" in ema:
        _validate_bool(ema["enabled"], "trainer.ema.enabled")
    if "use_for_eval" in ema:
        _validate_bool(ema["use_for_eval"], "trainer.ema.use_for_eval")
    decay = float(ema.get("decay", 0.999))
    if not 0.0 <= decay < 1.0:
        raise ValueError("trainer.ema.decay must be in [0, 1)")
    if ema.get("use_for_eval", False) and not ema.get("enabled", True):
        raise ValueError("trainer.ema.use_for_eval requires trainer.ema.enabled=true")


def _validate_pattern_list(item: dict[str, Any], context: str) -> None:
    patterns = item.get("patterns")
    if isinstance(patterns, str):
        patterns = [patterns]
    if not isinstance(patterns, list) or not patterns or not all(isinstance(pattern, str) and pattern for pattern in patterns):
        raise ValueError(f"{context}.patterns must be a non-empty string list")


def _validate_eval_augmentation(aug: Any) -> None:
    if aug.crop_mode == "random":
        raise ValueError("validation/test augmentation must not use random crop")
    if aug.temporal_reverse_prob > 0:
        raise ValueError("validation/test augmentation must not use temporal reverse")
    if aug.horizontal_flip_prob > 0:
        raise ValueError("validation/test augmentation must not use random horizontal flip")
    if aug.color_mode != "none" or aug.color_jitter_strength > 0:
        raise ValueError("validation/test augmentation must not use color jitter")
    if aug.affine.get("enabled", False) and float(aug.affine.get("probability", aug.affine.get("prob", aug.affine.get("p", 1.0)))) > 0:
        raise ValueError("validation/test augmentation must not use random affine")
    if aug.overlay.get("enabled", False):
        raise ValueError("validation/test augmentation must not use random overlay")
    if aug.focus_crop.get("enabled", False):
        raise ValueError("validation/test augmentation must not use focus crop")
