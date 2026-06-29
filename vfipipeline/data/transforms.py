from __future__ import annotations

import random
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageDraw, ImageFont
from torch.nn import functional as F

from vfipipeline.config.schema import AugmentationConfig

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
LOGGER = logging.getLogger(__name__)
_WARNED_PATHS: set[str] = set()


@dataclass
class TransformState:
    temporal_reversed: bool = False
    temporal_flow_key_map: dict[str, str] | None = None
    affine: dict[str, float] | None = None
    crop_xyxy: tuple[int, int, int, int] | None = None
    horizontal_flipped: bool = False
    color_mode: str = "none"


@dataclass
class AffineParams:
    angle_degrees: float
    scale: float
    translate_x: float
    translate_y: float
    linear: torch.Tensor


def _resize_tensor(x: torch.Tensor, size_hw: list[int] | None, is_mask: bool = False) -> torch.Tensor:
    if not size_hw:
        return x
    mode = "nearest" if is_mask else "bilinear"
    kwargs = {} if is_mask else {"align_corners": False}
    return F.interpolate(x.unsqueeze(0), size=tuple(size_hw), mode=mode, **kwargs).squeeze(0)


def _resize_flow(flow: torch.Tensor, size_hw: list[int] | None) -> torch.Tensor:
    if not size_hw:
        return flow
    old_h, old_w = flow.shape[-2:]
    new_h, new_w = size_hw
    resized = F.interpolate(flow.unsqueeze(0), size=(new_h, new_w), mode="bilinear", align_corners=False).squeeze(0)
    resized = resized.clone()
    resized[0] *= new_w / old_w
    resized[1] *= new_h / old_h
    return resized


def _crop_tensor(x: torch.Tensor, xyxy: tuple[int, int, int, int]) -> torch.Tensor:
    x0, y0, x1, y1 = xyxy
    return x[:, y0:y1, x0:x1]


def _resize_all(frames: list[torch.Tensor], masks: dict[str, torch.Tensor], size_hw: list[int] | None) -> tuple[list[torch.Tensor], dict[str, torch.Tensor]]:
    return [_resize_tensor(f, size_hw) for f in frames], {k: _resize_tensor(v, size_hw, is_mask=True) for k, v in masks.items()}


def _resize_flows(flows: dict[str, torch.Tensor], size_hw: list[int] | None) -> dict[str, torch.Tensor]:
    return {k: _resize_flow(v, size_hw) for k, v in flows.items()}


def _choose_crop(h: int, w: int, crop_size: list[int] | None, mode: str) -> tuple[int, int, int, int] | None:
    if not crop_size:
        return None
    ch, cw = crop_size
    if ch > h or cw > w:
        raise ValueError(f"crop_size {(ch, cw)} exceeds tensor size {(h, w)}")
    if mode == "center":
        y0 = (h - ch) // 2
        x0 = (w - cw) // 2
    else:
        y0 = random.randint(0, h - ch)
        x0 = random.randint(0, w - cw)
    return x0, y0, x0 + cw, y0 + ch


def _apply_color(x: torch.Tensor, strength: float) -> torch.Tensor:
    if strength <= 0:
        return x
    brightness = 1.0 + random.uniform(-strength, strength)
    contrast = 1.0 + random.uniform(-strength, strength)
    return _apply_color_params(x, brightness, contrast)


def _apply_color_params(x: torch.Tensor, brightness: float, contrast: float) -> torch.Tensor:
    mean = x.mean(dim=(-2, -1), keepdim=True)
    return ((x - mean) * contrast + mean) * brightness


def _tensor_to_pil(x: torch.Tensor) -> Image.Image:
    array = (x.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype("uint8")
    return Image.fromarray(array)


def _pil_to_tensor(img: Image.Image) -> torch.Tensor:
    img = img.convert("RGB")
    width, height = img.size
    data = torch.frombuffer(bytearray(img.tobytes()), dtype=torch.uint8)
    return data.view(height, width, 3).permute(2, 0, 1).float() / 255.0


def _alpha_to_mask(alpha: Image.Image) -> torch.Tensor:
    width, height = alpha.size
    data = torch.frombuffer(bytearray(alpha.tobytes()), dtype=torch.uint8)
    return data.view(height, width).unsqueeze(0).float() / 255.0


def _warn_once(path: str, message: str) -> None:
    if path in _WARNED_PATHS:
        return
    _WARNED_PATHS.add(path)
    LOGGER.warning(message, path)


def _range_value(cfg: dict[str, Any], range_key: str, value_key: str, default: float) -> float:
    if range_key in cfg:
        low, high = cfg[range_key]
        return random.uniform(float(low), float(high))
    return float(cfg.get(value_key, default))


def _as_rgb(value: Any, default: tuple[int, int, int]) -> tuple[int, int, int]:
    if value is None:
        return default
    items = list(value)
    if len(items) < 3:
        return default
    return int(items[0]), int(items[1]), int(items[2])


def _load_font(font_paths: list[str], size: int) -> ImageFont.ImageFont:
    for raw in font_paths:
        path = Path(raw)
        if not path.exists():
            _warn_once(str(path), "overlay font path does not exist; using fallback when no valid font remains: %s")
            continue
        try:
            return ImageFont.truetype(str(path), size=size)
        except OSError:
            _warn_once(str(path), "overlay font path could not be loaded; using fallback when no valid font remains: %s")
    return ImageFont.load_default()


def _load_words(overlay_cfg: dict[str, Any]) -> list[str]:
    words = [str(item) for item in overlay_cfg.get("words", []) if str(item)]
    text_file = overlay_cfg.get("text_file")
    if text_file:
        path = Path(text_file)
        try:
            file_words = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
            words.extend(file_words)
        except OSError:
            _warn_once(str(path), "overlay text_file could not be read; using configured/default words: %s")
    return words or ["CRITICAL", "HP+1", "SCORE"]


def _iter_sprite_files(sprite_dirs: list[str]) -> list[Path]:
    files: list[Path] = []
    for raw in sprite_dirs:
        directory = Path(raw)
        if not directory.exists() or not directory.is_dir():
            _warn_once(str(directory), "overlay sprite directory does not exist; using fallback when no valid sprite remains: %s")
            continue
        files.extend(sorted(path for path in directory.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS))
    return files


def _load_sprite_from_dirs(sprite_dirs: list[str]) -> Image.Image | None:
    files = _iter_sprite_files(sprite_dirs)
    if not files:
        return None
    path = random.choice(files)
    try:
        with Image.open(path) as img:
            return img.convert("RGBA")
    except OSError:
        _warn_once(str(path), "overlay sprite file could not be loaded; using generated fallback: %s")
        return None


def _render_text_overlay(text: str, color: tuple[int, int, int, int], font_paths: list[str], font_size: int) -> Image.Image:
    font = _load_font(font_paths, font_size)
    bbox = font.getbbox(text)
    w = max(1, bbox[2] - bbox[0] + 6)
    h = max(1, bbox[3] - bbox[1] + 6)
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw.text((3, 3), text, fill=color, font=font)
    return overlay


def _render_sprite_overlay(size: int, color: tuple[int, int, int, int]) -> Image.Image:
    overlay = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw.rounded_rectangle((1, 1, size - 2, size - 2), radius=max(1, size // 6), fill=color)
    draw.line((size // 2, 2, size // 2, size - 3), fill=(255, 255, 255, color[3]), width=max(1, size // 8))
    return overlay


def _prepare_overlay_image(overlay: Image.Image, overlay_cfg: dict[str, Any]) -> Image.Image:
    scale = _range_value(overlay_cfg, "scale_range", "scale", 1.0)
    if scale > 0 and abs(scale - 1.0) > 1e-6:
        w, h = overlay.size
        overlay = overlay.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.BICUBIC)
    angle = _range_value(overlay_cfg, "rotation_range", "rotation", 0.0)
    if abs(angle) > 1e-6:
        overlay = overlay.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)
    return overlay


def _paste_overlay(base: torch.Tensor, overlay: Image.Image, xy: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
    img = _tensor_to_pil(base).convert("RGBA")
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    x, y = xy
    if x >= img.width or y >= img.height:
        return base, torch.zeros(1, img.height, img.width, dtype=base.dtype)
    overlay = overlay.crop((0, 0, max(0, min(overlay.width, img.width - x)), max(0, min(overlay.height, img.height - y))))
    if overlay.width <= 0 or overlay.height <= 0:
        return base, torch.zeros(1, img.height, img.width, dtype=base.dtype)
    layer.alpha_composite(overlay, (x, y))
    composed = Image.alpha_composite(img, layer)
    alpha = layer.getchannel("A")
    return _pil_to_tensor(composed), _alpha_to_mask(alpha)


def _apply_motion_overlay(frames: list[torch.Tensor], masks: dict[str, torch.Tensor], overlay_cfg: dict[str, Any]) -> tuple[list[torch.Tensor], dict[str, torch.Tensor]]:
    if not overlay_cfg.get("enabled", False):
        return frames, masks
    h, w = frames[0].shape[-2:]
    text_enabled = bool(overlay_cfg.get("text", False))
    sprite_enabled = bool(overlay_cfg.get("sprite", False))
    use_text = text_enabled and (not sprite_enabled or random.random() < 0.5)
    use_sprite = sprite_enabled and not use_text
    if not use_text and not use_sprite:
        return frames, masks
    if use_text:
        alpha = int(255 * max(0.0, min(1.0, _range_value(overlay_cfg, "alpha_range", "alpha", 0.9))))
        words = _load_words(overlay_cfg)
        color = _as_rgb(overlay_cfg.get("text_color"), (255, 255, 255))
        font_paths = [str(path) for path in overlay_cfg.get("font_paths", [])]
        overlay = _render_text_overlay(str(random.choice(words)), (*color, alpha), font_paths, int(overlay_cfg.get("font_size", 14)))
        mask_key = "text_mask"
    else:
        alpha = int(255 * max(0.0, min(1.0, _range_value(overlay_cfg, "alpha_range", "alpha", 0.85))))
        overlay = _load_sprite_from_dirs([str(path) for path in overlay_cfg.get("sprite_dirs", [])])
        if overlay is None:
            size = int(overlay_cfg.get("sprite_size", max(8, min(h, w) // 8)))
            color = _as_rgb(overlay_cfg.get("sprite_color"), (255, 40, 40))
            overlay = _render_sprite_overlay(size, (*color, alpha))
        else:
            alpha_layer = overlay.getchannel("A").point(lambda value: round(value * alpha / 255))
            overlay.putalpha(alpha_layer)
        mask_key = "sprite_mask"
    overlay = _prepare_overlay_image(overlay, overlay_cfg)
    ow, oh = overlay.size
    max_x = max(0, w - ow)
    max_y = max(0, h - oh)
    start = (random.randint(0, max_x), random.randint(0, max_y))
    radius = int(overlay_cfg.get("motion_radius", max(2, min(h, w) // 8)))
    end = (
        max(0, min(max_x, start[0] + random.randint(-radius, radius))),
        max(0, min(max_y, start[1] + random.randint(-radius, radius))),
    )
    union = torch.zeros_like(masks["motion_union_mask"])
    target_mask = torch.zeros_like(masks[mask_key])
    new_frames: list[torch.Tensor] = []
    denom = max(1, len(frames) - 1)
    for i, frame in enumerate(frames):
        t = i / denom
        xy = (round(start[0] * (1 - t) + end[0] * t), round(start[1] * (1 - t) + end[1] * t))
        composed, alpha = _paste_overlay(frame, overlay, xy)
        new_frames.append(composed)
        union = torch.maximum(union, alpha)
        if i == len(frames) // 2:
            target_mask = alpha
    masks[mask_key] = torch.maximum(masks[mask_key], target_mask)
    masks["motion_union_mask"] = torch.maximum(masks["motion_union_mask"], union)
    masks["region_weight"] = torch.maximum(masks["region_weight"], 1.0 + union * float(overlay_cfg.get("region_weight", 2.0)))
    return new_frames, masks


def _apply_affine(
    frames: list[torch.Tensor],
    masks: dict[str, torch.Tensor],
    flows: dict[str, torch.Tensor],
    affine_cfg: dict[str, Any],
) -> tuple[list[torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor], AffineParams | None]:
    if not affine_cfg.get("enabled", False):
        return frames, masks, flows, None
    probability = float(affine_cfg.get("probability", affine_cfg.get("prob", affine_cfg.get("p", 1.0))))
    if random.random() >= probability:
        return frames, masks, flows, None
    h, w = frames[0].shape[-2:]
    params = _sample_affine_params(affine_cfg, h=h, w=w, dtype=frames[0].dtype, device=frames[0].device)
    fill = affine_cfg.get("fill", 0.0)
    frames = [_apply_affine_tensor(frame, params, is_mask=False, fill=fill) for frame in frames]
    masks = {key: _apply_affine_tensor(mask, params, is_mask=True, fill=0.0) for key, mask in masks.items()}
    flows = {key: _apply_affine_flow(flow, params) for key, flow in flows.items()}
    return frames, masks, flows, params


def _sample_affine_params(affine_cfg: dict[str, Any], h: int, w: int, dtype: torch.dtype, device: torch.device) -> AffineParams:
    degrees = affine_cfg.get("degrees", affine_cfg.get("rotation_range", [0.0, 0.0]))
    angle = random.uniform(float(degrees[0]), float(degrees[1]))
    scale_range = affine_cfg.get("scale", affine_cfg.get("scale_range", [1.0, 1.0]))
    scale = random.uniform(float(scale_range[0]), float(scale_range[1]))
    translate = affine_cfg.get("translate", [0.0, 0.0])
    max_dx = float(translate[0]) * w
    max_dy = float(translate[1]) * h
    tx = random.uniform(-max_dx, max_dx)
    ty = random.uniform(-max_dy, max_dy)
    radians = torch.tensor(angle * torch.pi / 180.0, dtype=dtype, device=device)
    cos = torch.cos(radians) * scale
    sin = torch.sin(radians) * scale
    linear = torch.stack(
        [
            torch.stack([cos, -sin]),
            torch.stack([sin, cos]),
        ]
    )
    return AffineParams(angle_degrees=angle, scale=scale, translate_x=tx, translate_y=ty, linear=linear)


def _apply_affine_tensor(x: torch.Tensor, params: AffineParams, is_mask: bool, fill: Any = 0.0) -> torch.Tensor:
    original_dtype = x.dtype
    source = x.float() if not x.dtype.is_floating_point else x
    h, w = source.shape[-2:]
    grid, valid = _affine_sampling_grid(params, h=h, w=w, dtype=source.dtype, device=source.device)
    mode = "nearest" if is_mask else "bilinear"
    sampled = F.grid_sample(
        source.unsqueeze(0),
        grid,
        mode=mode,
        padding_mode="zeros",
        align_corners=True,
    ).squeeze(0)
    if not is_mask:
        fill_tensor = _fill_tensor(fill, source.shape[0], dtype=sampled.dtype, device=sampled.device)
        sampled = sampled * valid + fill_tensor * (1.0 - valid)
    if original_dtype == torch.bool:
        return sampled > 0.5
    return sampled.to(dtype=original_dtype)


def _apply_affine_flow(flow: torch.Tensor, params: AffineParams) -> torch.Tensor:
    sampled = _apply_affine_tensor(flow, params, is_mask=False, fill=0.0)
    if sampled.shape[0] != 2:
        return sampled
    flat = sampled.reshape(2, -1)
    linear = params.linear.to(dtype=sampled.dtype, device=sampled.device)
    return (linear @ flat).reshape_as(sampled)


def _affine_sampling_grid(
    params: AffineParams,
    h: int,
    w: int,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    ys, xs = torch.meshgrid(
        torch.arange(h, dtype=dtype, device=device),
        torch.arange(w, dtype=dtype, device=device),
        indexing="ij",
    )
    coords = torch.stack([xs, ys], dim=0).reshape(2, -1)
    center = torch.tensor([(w - 1) * 0.5, (h - 1) * 0.5], dtype=dtype, device=device).view(2, 1)
    translation = torch.tensor([params.translate_x, params.translate_y], dtype=dtype, device=device).view(2, 1)
    inverse = torch.linalg.inv(params.linear.to(dtype=dtype, device=device))
    source = inverse @ (coords - center - translation) + center
    sx = source[0].reshape(h, w)
    sy = source[1].reshape(h, w)
    valid = ((sx >= 0) & (sx <= max(0, w - 1)) & (sy >= 0) & (sy <= max(0, h - 1))).to(dtype).view(1, h, w)
    if w > 1:
        gx = sx * (2.0 / (w - 1)) - 1.0
    else:
        gx = torch.zeros_like(sx)
    if h > 1:
        gy = sy * (2.0 / (h - 1)) - 1.0
    else:
        gy = torch.zeros_like(sy)
    return torch.stack([gx, gy], dim=-1).unsqueeze(0), valid


def _fill_tensor(fill: Any, channels: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    if isinstance(fill, list):
        values = [float(item) for item in fill]
    else:
        values = [float(fill)]
    if len(values) == 1:
        values = values * channels
    if len(values) < channels:
        values = values + [values[-1]] * (channels - len(values))
    return torch.tensor(values[:channels], dtype=dtype, device=device).view(channels, 1, 1)


def _focus_crop(
    frames: list[torch.Tensor],
    masks: dict[str, torch.Tensor],
    flows: dict[str, torch.Tensor],
    cfg: AugmentationConfig,
) -> tuple[list[torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor], tuple[int, int, int, int] | None]:
    focus_cfg = cfg.focus_crop or {}
    if not focus_cfg.get("enabled", False):
        return frames, masks, flows, None
    union = masks.get("motion_union_mask")
    if union is None or union.max() <= 0:
        return frames, masks, flows, None
    ys, xs = torch.where(union[0] > 0)
    if xs.numel() == 0:
        return frames, masks, flows, None
    h, w = union.shape[-2:]
    margin_cfg = focus_cfg.get("margin_ratio", [0.1, 0.35])
    margin_ratio = random.uniform(float(margin_cfg[0]), float(margin_cfg[1]))
    x0 = int(xs.min())
    x1 = int(xs.max()) + 1
    y0 = int(ys.min())
    y1 = int(ys.max()) + 1
    margin = int(max(x1 - x0, y1 - y0) * margin_ratio)
    crop = (max(0, x0 - margin), max(0, y0 - margin), min(w, x1 + margin), min(h, y1 + margin))
    frames = [_crop_tensor(f, crop) for f in frames]
    masks = {k: _crop_tensor(v, crop) for k, v in masks.items()}
    flows = {k: _crop_tensor(v, crop) for k, v in flows.items()}
    if cfg.crop_size:
        frames, masks = _resize_all(frames, masks, cfg.crop_size)
        flows = _resize_flows(flows, cfg.crop_size)
    return frames, masks, flows, crop


def apply_clip_transforms(batch: dict[str, Any], cfg: AugmentationConfig) -> dict[str, Any]:
    if not cfg.enabled:
        _populate_three_frame_contract(batch)
        return batch

    frames: list[torch.Tensor] = list(batch["frames"])
    masks: dict[str, torch.Tensor] = dict(batch.get("masks", {}))
    flows: dict[str, torch.Tensor] = dict(batch.get("flows", {}))
    if "flow_gt" in batch:
        flows.setdefault("flow_gt", batch["flow_gt"])
    state = TransformState(color_mode=cfg.color_mode)

    if random.random() < cfg.temporal_reverse_prob:
        frames = list(reversed(frames))
        flows, flow_key_map = _temporal_reverse_flows(flows)
        batch.setdefault("meta", {})["temporal_reversed"] = True
        state.temporal_reversed = True
        state.temporal_flow_key_map = flow_key_map

    frames, masks = _resize_all(frames, masks, cfg.resize)
    flows = _resize_flows(flows, cfg.resize)
    frames, masks = _apply_motion_overlay(frames, masks, cfg.overlay)
    frames, masks, flows, affine = _apply_affine(frames, masks, flows, cfg.affine)
    if affine is not None:
        state.affine = {
            "angle_degrees": float(affine.angle_degrees),
            "scale": float(affine.scale),
            "translate_x": float(affine.translate_x),
            "translate_y": float(affine.translate_y),
        }
    frames, masks, flows, focus_crop = _focus_crop(frames, masks, flows, cfg)
    h, w = frames[0].shape[-2:]
    crop = None if focus_crop else _choose_crop(h, w, cfg.crop_size, cfg.crop_mode)
    if crop:
        frames = [_crop_tensor(f, crop) for f in frames]
        masks = {k: _crop_tensor(v, crop) for k, v in masks.items()}
        flows = {k: _crop_tensor(v, crop) for k, v in flows.items()}
        state.crop_xyxy = crop
    elif focus_crop:
        state.crop_xyxy = focus_crop

    if random.random() < cfg.horizontal_flip_prob:
        frames = [torch.flip(f, dims=(-1,)) for f in frames]
        masks = {k: torch.flip(v, dims=(-1,)) for k, v in masks.items()}
        flows = {k: _flip_flow(v) for k, v in flows.items()}
        state.horizontal_flipped = True

    if cfg.color_mode == "consistent" and cfg.color_jitter_strength > 0:
        brightness = 1.0 + random.uniform(-cfg.color_jitter_strength, cfg.color_jitter_strength)
        contrast = 1.0 + random.uniform(-cfg.color_jitter_strength, cfg.color_jitter_strength)
        frames = [_apply_color_params(f, brightness, contrast).clamp(0, 1) for f in frames]
    elif cfg.color_mode == "per_frame":
        frames = [_apply_color(f, cfg.color_jitter_strength).clamp(0, 1) for f in frames]

    batch["frames"] = frames
    batch["masks"] = masks
    batch["flows"] = flows
    if "flow_gt" in flows:
        batch["flow_gt"] = flows["flow_gt"]
    batch["meta"]["transform_state"] = state.__dict__
    _populate_three_frame_contract(batch)
    return batch


def _flip_flow(flow: torch.Tensor) -> torch.Tensor:
    flipped = torch.flip(flow, dims=(-1,)).clone()
    flipped[0] *= -1
    return flipped


def _temporal_reverse_flows(flows: dict[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    reversed_flows: dict[str, torch.Tensor] = {}
    key_map: dict[str, str] = {}
    processed: set[str] = set()
    for key, value in flows.items():
        if key in processed:
            continue
        pair = _temporal_reverse_flow_pair_key(key, flows)
        if pair and pair not in processed:
            reversed_flows[key] = -flows[pair]
            reversed_flows[pair] = -value
            key_map[key] = pair
            key_map[pair] = key
            processed.add(key)
            processed.add(pair)
            continue
        reversed_flows[key] = -value
        key_map[key] = key
        processed.add(key)
    return reversed_flows, key_map


def _temporal_reverse_flow_pair_key(key: str, flows: dict[str, torch.Tensor]) -> str | None:
    candidates = []
    if key.endswith("_0"):
        candidates.append(f"{key[:-2]}_1")
    elif key.endswith("_1"):
        candidates.append(f"{key[:-2]}_0")
    if "0_1" in key:
        candidates.append(key.replace("0_1", "1_0"))
    if "1_0" in key:
        candidates.append(key.replace("1_0", "0_1"))
    if "0to1" in key:
        candidates.append(key.replace("0to1", "1to0"))
    if "1to0" in key:
        candidates.append(key.replace("1to0", "0to1"))
    for candidate in candidates:
        if candidate != key and candidate in flows:
            return candidate
    return None


def _populate_three_frame_contract(batch: dict[str, Any]) -> None:
    frames = batch["frames"]
    if len(frames) >= 3:
        batch["img0"] = frames[0]
        batch["img1"] = frames[2]
        batch.setdefault("inputs", {})["img0"] = frames[0]
        batch.setdefault("inputs", {})["img1"] = frames[2]
        batch.setdefault("targets", {})["middle"] = frames[1]
    if "masks" in batch:
        batch.setdefault("masks", batch["masks"])
