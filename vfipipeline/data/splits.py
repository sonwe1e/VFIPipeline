from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from vfipipeline.config.schema import SourceConfig

from .manifest import compact_video_clip, iter_manifest_clips, load_manifest, manifest_source_names


@dataclass
class SplitOverlap:
    left: str
    right: str
    video_ids: list[str]
    examples: dict[str, list[dict[str, Any]]]

    def message(self) -> str:
        preview = ", ".join(self.video_ids[:10])
        suffix = "" if len(self.video_ids) <= 10 else f", ... (+{len(self.video_ids) - 10})"
        parts = [f"{self.left}/{self.right} share {len(self.video_ids)} video_id(s): {preview}{suffix}"]
        for video_id in self.video_ids[:3]:
            locations = self.examples.get(video_id, [])[:4]
            if not locations:
                continue
            rendered = []
            for loc in locations:
                rendered.append(
                    f"{loc['split']}:{loc['source']} manifest={loc['manifest']} "
                    f"clips={loc['clip_count']} sample={loc['sample_id']} path={loc['path']}"
                )
            parts.append(f"  {video_id}: " + " | ".join(rendered))
        return "\n".join(parts)


def collect_video_ids(sources: list[SourceConfig]) -> set[str]:
    return set(collect_video_locations("split", sources))


def collect_video_locations(split: str, sources: list[SourceConfig]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for source in sources:
        manifest = load_manifest(source.manifest)
        manifest_sources = manifest_source_names(manifest)
        if source.name not in manifest_sources:
            raise ValueError(
                f"source {source.name!r} has no clips in manifest {source.manifest!r}; "
                f"available manifest sources: {manifest_sources}"
            )
        if manifest.videos:
            for video in manifest.videos:
                if video.source != source.name:
                    continue
                sample = compact_video_clip(video, 0, manifest.clip_offsets)
                key = (video.video_id, source.name, source.manifest, video.source)
                grouped[key] = {
                    "split": split,
                    "source": source.name,
                    "manifest_source": video.source,
                    "manifest": source.manifest,
                    "sample_id": sample.sample_id,
                    "frame_ids": sample.frame_ids,
                    "path": sample.paths[0] if sample.paths else "",
                    "clip_count": video.clip_count,
                    "last_sample_id": sample.sample_id,
                    "last_frame_ids": sample.frame_ids,
                }
                continue
            continue
        for clip in iter_manifest_clips(manifest, source.name):
            key = (clip.video_id, source.name, source.manifest, clip.source)
            location = grouped.get(key)
            if location is None:
                location = {
                    "split": split,
                    "source": source.name,
                    "manifest_source": clip.source,
                    "manifest": source.manifest,
                    "sample_id": clip.sample_id,
                    "frame_ids": clip.frame_ids,
                    "path": clip.paths[0] if clip.paths else "",
                    "clip_count": 0,
                }
                grouped[key] = location
            location["clip_count"] += 1
            location["last_sample_id"] = clip.sample_id
            location["last_frame_ids"] = clip.frame_ids
    locations: dict[str, list[dict[str, Any]]] = {}
    for (video_id, _source, _manifest, _manifest_source), location in sorted(grouped.items()):
        locations.setdefault(video_id, []).append(location)
    return locations


def validate_video_split_overlap(
    train_sources: list[SourceConfig],
    val_sources: list[SourceConfig],
    test_sources: list[SourceConfig],
    policy: str = "error",
    logger: logging.Logger | None = None,
) -> list[SplitOverlap]:
    if policy == "ignore":
        return []
    split_locations = {
        "train": collect_video_locations("train", train_sources),
        "val": collect_video_locations("val", val_sources),
        "test": collect_video_locations("test", test_sources),
    }
    overlaps: list[SplitOverlap] = []
    pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    for left, right in pairs:
        shared = sorted(set(split_locations[left]) & set(split_locations[right]))
        if shared:
            examples = {
                video_id: split_locations[left][video_id][:2] + split_locations[right][video_id][:2]
                for video_id in shared[:10]
            }
            overlaps.append(SplitOverlap(left=left, right=right, video_ids=shared, examples=examples))
    if not overlaps:
        return []
    message = "\n".join(item.message() for item in overlaps)
    if policy == "error":
        raise ValueError(f"manifest split overlap detected:\n{message}")
    if policy == "warn" and logger:
        logger.warning("manifest split overlap detected:\n%s", message)
    return overlaps
