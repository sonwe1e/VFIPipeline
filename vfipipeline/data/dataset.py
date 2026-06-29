from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import Dataset

from vfipipeline.config.schema import AugmentationConfig, SourceConfig

from .manifest import ClipRecord, load_manifest
from .transforms import apply_clip_transforms, _populate_three_frame_contract


def _load_image(path: str | Path) -> torch.Tensor:
    with Image.open(path) as im:
        im = im.convert("RGB")
        width, height = im.size
        data = torch.frombuffer(bytearray(im.tobytes()), dtype=torch.uint8)
        return data.view(height, width, 3).permute(2, 0, 1).float() / 255.0


class ManifestVfiDataset(Dataset):
    def __init__(
        self,
        sources: list[SourceConfig],
        augmentation: AugmentationConfig | None = None,
        sample_error_policy: str = "error",
    ) -> None:
        if sample_error_policy not in {"error", "placeholder"}:
            raise ValueError("sample_error_policy must be one of: error, placeholder")
        self.sources = sources
        self.augmentation = augmentation
        self.sample_error_policy = sample_error_policy
        self.clips: list[ClipRecord] = []
        self.source_to_indices: dict[str, list[int]] = {}
        self.video_to_indices: dict[str, list[int]] = {}
        for src in sources:
            manifest = load_manifest(src.manifest)
            manifest_sources = sorted({clip.source for clip in manifest.clips})
            if src.name not in manifest_sources:
                raise ValueError(
                    f"source {src.name!r} has no clips in manifest {src.manifest!r}; "
                    f"available manifest sources: {manifest_sources}"
                )
            for clip in manifest.clips:
                if clip.source != src.name:
                    continue
                index = len(self.clips)
                self.clips.append(clip)
                self.source_to_indices.setdefault(clip.source, []).append(index)
                self.video_to_indices.setdefault(clip.video_id, []).append(index)

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, index: int) -> dict[str, Any]:
        clip = self.clips[index]
        frames, load_errors = self._load_clip_frames(clip)
        h, w = frames[0].shape[-2:]
        masks = {
            "text_mask": torch.zeros(1, h, w),
            "sprite_mask": torch.zeros(1, h, w),
            "motion_union_mask": torch.zeros(1, h, w),
            "region_weight": torch.ones(1, h, w),
        }
        batch = {
            "frames": frames,
            "masks": masks,
            "meta": {
                "sample_id": clip.sample_id,
                "source": clip.source,
                "game": clip.game,
                "scene": clip.scene,
                "video_id": clip.video_id,
                "frame_ids": clip.frame_ids,
                "paths": clip.paths,
                "load_errors": load_errors,
                "had_load_error": bool(load_errors),
            },
        }
        if self.augmentation:
            batch = apply_clip_transforms(batch, self.augmentation)
        else:
            _populate_three_frame_contract(batch)
        return batch

    def _load_clip_frames(self, clip: ClipRecord) -> tuple[list[torch.Tensor], list[dict[str, str]]]:
        frames: list[torch.Tensor] = []
        load_errors: list[dict[str, str]] = []
        for path in clip.paths:
            try:
                frames.append(_load_image(path))
            except Exception as exc:
                if self.sample_error_policy == "error":
                    raise RuntimeError(f"failed to load frame {path!r} for sample {clip.sample_id}") from exc
                frames.append(torch.zeros(3, clip.height, clip.width))
                load_errors.append({"path": str(path), "error": f"{type(exc).__name__}: {exc}"})
        return frames, load_errors


class SyntheticVfiDataset(Dataset):
    """Small deterministic dataset for smoke tests when no manifest is available."""

    def __init__(self, length: int = 32, size: tuple[int, int] = (32, 32), augmentation: AugmentationConfig | None = None) -> None:
        self.length = length
        self.size = size
        self.augmentation = augmentation
        self.clips = []
        self.source_to_indices = {"synthetic": list(range(length))}

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> dict[str, Any]:
        gen = torch.Generator().manual_seed(index)
        h, w = self.size
        img0 = torch.rand(3, h, w, generator=gen)
        img1 = torch.rand(3, h, w, generator=gen)
        middle = (img0 + img1) * 0.5
        masks = {
            "text_mask": torch.zeros(1, h, w),
            "sprite_mask": torch.zeros(1, h, w),
            "motion_union_mask": torch.zeros(1, h, w),
            "region_weight": torch.ones(1, h, w),
        }
        batch = {
            "frames": [img0, middle, img1],
            "masks": masks,
            "meta": {
                "sample_id": f"synthetic-{index:06d}",
                "source": "synthetic",
                "game": "synthetic",
                "scene": "synthetic",
                "video_id": "synthetic/video0",
                "frame_ids": [index * 2, index * 2 + 1, index * 2 + 2],
                "paths": [],
            },
        }
        if self.augmentation:
            return apply_clip_transforms(batch, self.augmentation)
        _populate_three_frame_contract(batch)
        return batch


def collate_batch(items: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"meta": {}}
    frame_count = len(items[0].get("frames", []))
    if frame_count:
        out["frames"] = [torch.stack([item["frames"][index] for item in items], dim=0) for index in range(frame_count)]
    tensor_keys = ["img0", "img1"]
    for key in tensor_keys:
        out[key] = torch.stack([item[key] for item in items], dim=0)
    out["inputs"] = {
        "img0": out["img0"],
        "img1": out["img1"],
    }
    out["targets"] = {"middle": torch.stack([item["targets"]["middle"] for item in items], dim=0)}
    if frame_count:
        frame_map = {f"f{index}": frame for index, frame in enumerate(out["frames"])}
        out["inputs"]["frames"] = frame_map
        out["targets"]["frames"] = frame_map
    mask_keys = sorted(items[0].get("masks", {}).keys())
    out["masks"] = {key: torch.stack([item["masks"][key] for item in items], dim=0) for key in mask_keys}
    flow_keys = sorted(items[0].get("flows", {}).keys())
    if flow_keys:
        out["flows"] = {key: torch.stack([item["flows"][key] for item in items], dim=0) for key in flow_keys}
        if "flow_gt" in out["flows"]:
            out["flow_gt"] = out["flows"]["flow_gt"]
    for key in items[0]["meta"].keys():
        out["meta"][key] = [item["meta"].get(key) for item in items]
    return out
