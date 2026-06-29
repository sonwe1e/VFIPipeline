from __future__ import annotations

from bisect import bisect_right
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import Dataset

from vfipipeline.config.schema import AugmentationConfig, SourceConfig

from .manifest import ClipRecord, CompactVideoRecord, compact_video_clip, load_manifest, manifest_source_names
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
        self._explicit_clips: dict[int, ClipRecord] = {}
        self._compact_videos: list[CompactVideoRecord] = []
        self._compact_starts: list[int] = []
        self._compact_clip_offsets: list[list[int]] = []
        self.source_to_compact_videos: dict[str, list[int]] = {}
        self.source_to_indices: dict[str, list[int]] = {}
        self.video_to_indices: dict[str, list[int]] = {}
        self._length = 0
        for src in sources:
            manifest = load_manifest(src.manifest)
            manifest_sources = manifest_source_names(manifest)
            if src.name not in manifest_sources:
                raise ValueError(
                    f"source {src.name!r} has no clips in manifest {src.manifest!r}; "
                    f"available manifest sources: {manifest_sources}"
                )
            for clip in manifest.clips:
                if clip.source != src.name:
                    continue
                index = self._length
                self._length += 1
                self._explicit_clips[index] = clip
                self.clips.append(clip)
                self.source_to_indices.setdefault(clip.source, []).append(index)
                self.video_to_indices.setdefault(clip.video_id, []).append(index)
            for video in manifest.videos:
                if video.source != src.name or video.clip_count <= 0:
                    continue
                start = self._length
                self._length += video.clip_count
                video_index = len(self._compact_videos)
                self._compact_videos.append(video)
                self._compact_starts.append(start)
                self._compact_clip_offsets.append(list(manifest.clip_offsets))
                self.source_to_compact_videos.setdefault(video.source, []).append(video_index)

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, index: int) -> dict[str, Any]:
        clip = self.get_clip(index)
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

    @property
    def has_compact_manifest(self) -> bool:
        return bool(self._compact_videos)

    def get_clip(self, index: int) -> ClipRecord:
        if index < 0 or index >= self._length:
            raise IndexError(index)
        if index in self._explicit_clips:
            return self._explicit_clips[index]
        compact_pos = bisect_right(self._compact_starts, index) - 1
        if compact_pos < 0:
            raise IndexError(index)
        video = self._compact_videos[compact_pos]
        local_index = index - self._compact_starts[compact_pos]
        return compact_video_clip(video, local_index, self._compact_clip_offsets[compact_pos])

    def compact_global_index(self, video_index: int, local_index: int) -> int:
        return self._compact_starts[video_index] + local_index

    def compact_video(self, video_index: int) -> CompactVideoRecord:
        return self._compact_videos[video_index]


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
