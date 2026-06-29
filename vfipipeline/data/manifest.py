from __future__ import annotations

import argparse
import ast
import glob
import hashlib
import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

import yaml
from PIL import Image

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
DIAGNOSTIC_EXAMPLE_LIMIT = 5


@dataclass
class FrameRecord:
    path: str
    frame_id: int
    video_id: str
    source: str
    game: str
    scene: str
    width: int
    height: int


@dataclass
class ClipRecord:
    sample_id: str
    source: str
    game: str
    scene: str
    video_id: str
    frame_ids: list[int]
    paths: list[str]
    width: int
    height: int


@dataclass
class CompactVideoRecord:
    source: str
    game: str
    scene: str
    video_id: str
    width: int
    height: int
    frame_ranges: list[list[int]]
    clip_start_ranges: list[list[int]]
    clip_count: int
    path_template: str | None = None
    frame_paths: dict[str, str] = field(default_factory=dict)
    path_compression: str = "none"


@dataclass
class FilteredClipRecord:
    reason: str
    source: str
    game: str
    scene: str
    video_id: str
    base_frame_id: int
    wanted_frame_ids: list[int]
    available_frame_ids: list[int]
    missing_frame_ids: list[int]
    paths: list[str]
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class ManifestStats:
    source: str
    glob_pattern: str
    matched_dirs: int = 0
    image_count: int = 0
    parse_failures: int = 0
    duplicate_frames: int = 0
    missing_frames: int = 0
    corrupt_images: int = 0
    resolution_changes: int = 0
    valid_clips: int = 0
    filtered_clips: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    filtered_clip_records: list[FilteredClipRecord] = field(default_factory=list)
    directory_reports: list[dict[str, Any]] = field(default_factory=list)
    manifest_format: str = "clips"
    image_probe: str = "all"
    scan_workers: int = 0
    path_compression: str = "auto"


@dataclass
class Manifest:
    version: int
    clips: list[ClipRecord]
    stats: list[ManifestStats]
    overlap_warnings: list[str]
    clip_offsets: list[int] = field(default_factory=lambda: [0, 1, 2])
    videos: list[CompactVideoRecord] = field(default_factory=list)
    manifest_format: str = "clips"

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "version": self.version,
            "format": self.manifest_format,
            "clip_offsets": list(self.clip_offsets),
            "stats": [asdict(s) for s in self.stats],
            "overlap_warnings": self.overlap_warnings,
        }
        if self.videos:
            payload["videos"] = [asdict(v) for v in self.videos]
        else:
            payload["clips"] = [asdict(c) for c in self.clips]
        return payload


def manifest_source_names(manifest: Manifest) -> list[str]:
    names = {clip.source for clip in manifest.clips}
    names.update(video.source for video in manifest.videos)
    return sorted(names)


def manifest_clip_count(manifest: Manifest, source: str | None = None) -> int:
    count = sum(1 for clip in manifest.clips if source is None or clip.source == source)
    count += sum(video.clip_count for video in manifest.videos if source is None or video.source == source)
    return count


def iter_manifest_clips(manifest: Manifest, source: str | None = None) -> Iterable[ClipRecord]:
    for clip in manifest.clips:
        if source is None or clip.source == source:
            yield clip
    for video in manifest.videos:
        if source is not None and video.source != source:
            continue
        for local_index in range(video.clip_count):
            yield compact_video_clip(video, local_index, manifest.clip_offsets)


def compact_video_clip(video: CompactVideoRecord, local_index: int, clip_offsets: Sequence[int]) -> ClipRecord:
    if local_index < 0 or local_index >= video.clip_count:
        raise IndexError(f"compact video clip index {local_index} out of range for {video.video_id!r}")
    base_frame_id = _range_value_at(video.clip_start_ranges, local_index)
    frame_ids = [base_frame_id + offset for offset in clip_offsets]
    paths = [_resolve_compact_frame_path(video, frame_id) for frame_id in frame_ids]
    return ClipRecord(
        sample_id=_stable_id([video.source, video.video_id, *frame_ids]),
        source=video.source,
        game=video.game,
        scene=video.scene,
        video_id=video.video_id,
        frame_ids=frame_ids,
        paths=paths,
        width=video.width,
        height=video.height,
    )


def summarize_manifest(manifest: Manifest | str | Path, max_examples: int = 5) -> dict[str, Any]:
    """Return a compact, log-friendly manifest diagnostic summary."""

    loaded = load_manifest(manifest) if isinstance(manifest, (str, Path)) else manifest
    summary: dict[str, Any] = {
        "version": loaded.version,
        "format": loaded.manifest_format,
        "clip_offsets": list(loaded.clip_offsets),
        "clip_count": manifest_clip_count(loaded),
        "video_count": len(loaded.videos),
        "source_count": len(loaded.stats),
        "overlap_count": len(loaded.overlap_warnings),
        "sources": [],
    }
    for stat in loaded.stats:
        source = {
            "source": stat.source,
            "glob_pattern": stat.glob_pattern,
            "matched_dirs": stat.matched_dirs,
            "image_count": stat.image_count,
            "parse_failures": stat.parse_failures,
            "duplicate_frames": stat.duplicate_frames,
            "missing_frames": stat.missing_frames,
            "corrupt_images": stat.corrupt_images,
            "resolution_changes": stat.resolution_changes,
            "valid_clips": stat.valid_clips,
            "filtered_clips": dict(stat.filtered_clips),
            "filtered_clip_record_count": len(stat.filtered_clip_records),
            "filtered_clip_examples": [asdict(record) for record in stat.filtered_clip_records[:max_examples]],
            "directories": stat.directory_reports[:max_examples],
        }
        summary["sources"].append(source)
    if loaded.overlap_warnings:
        summary["overlap_examples"] = loaded.overlap_warnings[:max_examples]
    return summary


def summarize_source_manifests(sources: list[Any], max_examples: int = 5) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for source in sources:
        manifest_path = getattr(source, "manifest", None)
        if manifest_path is None:
            continue
        summaries.append(summarize_source_manifest(source, max_examples=max_examples))
    return summaries


def summarize_source_manifest(source: Any, max_examples: int = 5) -> dict[str, Any]:
    manifest_path = getattr(source, "manifest", None)
    source_name = getattr(source, "name", "")
    if manifest_path is None:
        raise ValueError(f"source {source_name!r} has no manifest path")
    loaded = load_manifest(manifest_path)
    manifest_sources = manifest_source_names(loaded)
    if source_name not in manifest_sources:
        raise ValueError(
            f"source {source_name!r} has no clips in manifest {manifest_path!r}; "
            f"available manifest sources: {manifest_sources}"
        )
    source_overlap_warnings = [
        warning for warning in loaded.overlap_warnings if _overlap_warning_mentions_source(warning, source_name)
    ]
    filtered = Manifest(
        version=loaded.version,
        clips=[clip for clip in loaded.clips if clip.source == source_name],
        stats=[stat for stat in loaded.stats if stat.source == source_name],
        overlap_warnings=source_overlap_warnings,
        clip_offsets=list(loaded.clip_offsets),
        videos=[video for video in loaded.videos if video.source == source_name],
        manifest_format=loaded.manifest_format,
    )
    summary = summarize_manifest(filtered, max_examples=max_examples)
    summary["configured_source"] = source_name
    summary["manifest"] = str(manifest_path)
    summary["manifest_clip_count"] = manifest_clip_count(loaded)
    summary["manifest_source_count"] = len(loaded.stats)
    summary["manifest_overlap_count"] = len(loaded.overlap_warnings)
    summary["manifest_sources"] = manifest_sources
    if loaded.overlap_warnings:
        summary["manifest_overlap_examples"] = loaded.overlap_warnings[:max_examples]
    return summary


def _overlap_warning_mentions_source(warning: str, source_name: str) -> bool:
    marker = " matched by "
    if marker not in warning:
        return source_name in warning
    _, names_text = warning.rsplit(marker, 1)
    try:
        names = ast.literal_eval(names_text)
    except (SyntaxError, ValueError):
        return source_name in warning
    return isinstance(names, list) and source_name in names


def build_manifest_report(
    manifest: Manifest | str | Path,
    filtered_ratio_warn: float = 0.25,
    max_examples: int = 20,
) -> dict[str, Any]:
    if isinstance(filtered_ratio_warn, bool):
        raise ValueError("filtered_ratio_warn must be in [0, 1]")
    filtered_ratio_warn = float(filtered_ratio_warn)
    if not 0.0 <= filtered_ratio_warn <= 1.0:
        raise ValueError("filtered_ratio_warn must be in [0, 1]")
    if isinstance(max_examples, bool):
        raise ValueError("max_examples must be non-negative")
    max_examples = int(max_examples)
    if max_examples < 0:
        raise ValueError("max_examples must be non-negative")
    loaded = load_manifest(manifest) if isinstance(manifest, (str, Path)) else manifest
    report: dict[str, Any] = {
        "version": loaded.version,
        "format": loaded.manifest_format,
        "clip_offsets": list(loaded.clip_offsets),
        "thresholds": {"filtered_ratio_warn": filtered_ratio_warn},
        "totals": _manifest_totals(loaded),
        "warnings": [],
        "sources": [],
    }
    for stat in loaded.stats:
        source_report = _source_diagnostic_report(stat, filtered_ratio_warn, max_examples=max_examples)
        report["sources"].append(source_report)
        report["warnings"].extend(source_report["warnings"])
    for warning in loaded.overlap_warnings[:max_examples]:
        report["warnings"].append({"level": "warning", "source": None, "reason": "source_glob_overlap", "message": warning})
    return report


def write_manifest_report(
    manifest: Manifest | str | Path,
    output: str | Path,
    filtered_ratio_warn: float = 0.25,
    max_examples: int = 20,
) -> dict[str, Any]:
    report = build_manifest_report(manifest, filtered_ratio_warn=filtered_ratio_warn, max_examples=max_examples)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(output.suffix + ".tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(output)
    return report


def _manifest_totals(manifest: Manifest) -> dict[str, Any]:
    filtered = sum(sum(stat.filtered_clips.values()) for stat in manifest.stats)
    valid = sum(stat.valid_clips for stat in manifest.stats)
    candidates = valid + filtered
    return {
        "source_count": len(manifest.stats),
        "clip_count": manifest_clip_count(manifest),
        "video_count": len(manifest.videos),
        "image_count": sum(stat.image_count for stat in manifest.stats),
        "matched_dirs": sum(stat.matched_dirs for stat in manifest.stats),
        "valid_clips": valid,
        "filtered_clips": filtered,
        "filtered_ratio": filtered / candidates if candidates else 0.0,
        "parse_failures": sum(stat.parse_failures for stat in manifest.stats),
        "duplicate_frames": sum(stat.duplicate_frames for stat in manifest.stats),
        "missing_frames": sum(stat.missing_frames for stat in manifest.stats),
        "corrupt_images": sum(stat.corrupt_images for stat in manifest.stats),
        "resolution_changes": sum(stat.resolution_changes for stat in manifest.stats),
        "overlap_count": len(manifest.overlap_warnings),
    }


def _source_diagnostic_report(stat: ManifestStats, filtered_ratio_warn: float, max_examples: int) -> dict[str, Any]:
    filtered = sum(stat.filtered_clips.values())
    candidates = stat.valid_clips + filtered
    ratio = filtered / candidates if candidates else 0.0
    warnings = _source_warnings(stat, filtered=filtered, filtered_ratio=ratio, threshold=filtered_ratio_warn)
    empty_directories = sum(1 for report in stat.directory_reports if int(report.get("image_count", 0)) == 0)
    return {
        "source": stat.source,
        "glob_pattern": stat.glob_pattern,
        "matched_dirs": stat.matched_dirs,
        "empty_directories": empty_directories,
        "image_count": stat.image_count,
        "valid_clips": stat.valid_clips,
        "filtered_clips": filtered,
        "filtered_ratio": ratio,
        "filtered_by_reason": dict(sorted(stat.filtered_clips.items(), key=lambda item: (-item[1], item[0]))),
        "top_problem_directories": _top_problem_directories(stat.directory_reports, max_examples=max_examples),
        "filtered_clip_examples": [asdict(record) for record in stat.filtered_clip_records[:max_examples]],
        "warnings": warnings,
    }


def _source_warnings(stat: ManifestStats, filtered: int, filtered_ratio: float, threshold: float) -> list[dict[str, Any]]:
    warnings = []
    if stat.matched_dirs == 0:
        warnings.append(_warning(stat.source, "no_matched_dirs", f"glob matched no directories: {stat.glob_pattern}"))
    empty_directories = sum(1 for report in stat.directory_reports if int(report.get("image_count", 0)) == 0)
    if empty_directories > 0:
        warnings.append(_warning(stat.source, "empty_directories", f"empty_directories={empty_directories}"))
    if stat.matched_dirs > 0 and stat.image_count == 0:
        warnings.append(_warning(stat.source, "no_images", "glob matched directories but found no image files"))
    if stat.image_count > 0 and stat.valid_clips == 0:
        warnings.append(_warning(stat.source, "no_valid_clips", "source has images but no valid clips"))
    if filtered > 0 and filtered_ratio >= threshold:
        warnings.append(
            _warning(
                stat.source,
                "high_filtered_ratio",
                f"filtered ratio {filtered_ratio:.3f} exceeds threshold {threshold:.3f}",
            )
        )
    for reason, count in (
        ("parse_failures", stat.parse_failures),
        ("duplicate_frames", stat.duplicate_frames),
        ("corrupt_images", stat.corrupt_images),
        ("resolution_changes", stat.resolution_changes),
    ):
        if count > 0:
            warnings.append(_warning(stat.source, reason, f"{reason}={count}"))
    return warnings


def _warning(source: str | None, reason: str, message: str) -> dict[str, Any]:
    return {"level": "warning", "source": source, "reason": reason, "message": message}


def _top_problem_directories(reports: list[dict[str, Any]], max_examples: int) -> list[dict[str, Any]]:
    scored = []
    for report in reports:
        score = int(report.get("parse_failures", 0)) + int(report.get("duplicate_frames", 0)) + int(report.get("corrupt_images", 0))
        if int(report.get("image_count", 0)) == 0:
            score += 1
        if score > 0:
            item = dict(report)
            item["problem_count"] = score
            scored.append(item)
    return sorted(scored, key=lambda item: (-item["problem_count"], item.get("path", "")))[:max_examples]


PARSER_CONFIG_KEYS = {"regex", "frame_group", "video_group"}


class FilenameParser:
    """Default parser: frame id is the trailing numeric field."""

    def __init__(
        self,
        regex: Optional[str] = None,
        frame_group: str = "frame",
        video_group: Optional[str] = "video",
        context: str = "parser",
    ) -> None:
        if regex is not None and not isinstance(regex, str):
            raise ValueError(f"{context}.regex must be a string or null")
        if not isinstance(frame_group, str) or not frame_group.strip():
            raise ValueError(f"{context}.frame_group must be a non-empty string")
        if video_group is not None and (not isinstance(video_group, str) or not video_group.strip()):
            raise ValueError(f"{context}.video_group must be a non-empty string or null")
        try:
            self.regex = re.compile(regex) if regex else None
        except re.error as exc:
            raise ValueError(f"{context}.regex is invalid: {exc}") from exc
        self.frame_group = frame_group
        self.video_group = video_group
        self.trailing = re.compile(r"^(?P<video>.*?)(?P<frame>\d+)$")
        if self.regex:
            group_names = sorted(self.regex.groupindex)
            if self.frame_group not in self.regex.groupindex:
                raise ValueError(
                    f"{context}.frame_group {self.frame_group!r} is not a named group in regex; "
                    f"available groups: {group_names}"
                )
            if self.video_group and self.video_group not in self.regex.groupindex:
                raise ValueError(
                    f"{context}.video_group {self.video_group!r} is not a named group in regex; "
                    f"set it to null to use the directory name; available groups: {group_names}"
                )

    def parse(self, path: Path) -> tuple[str, int]:
        stem = path.stem
        if self.regex:
            match = self.regex.fullmatch(stem)
            if not match:
                raise ValueError("regex did not match")
            frame = int(match.group(self.frame_group))
            video = match.group(self.video_group) if self.video_group and self.video_group in match.groupdict() else ""
            return video or path.parent.name, frame
        match = self.trailing.match(stem)
        if not match:
            raise ValueError("no trailing numeric frame id")
        video = match.group("video") or path.parent.name
        return video, int(match.group("frame"))


def _stable_id(parts: Iterable[Any]) -> str:
    raw = "|".join(str(p) for p in parts)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def _normalize_clip_offsets(clip_offsets: Sequence[int] | Iterable[int]) -> tuple[int, ...]:
    offsets = tuple(int(value) for value in clip_offsets)
    if len(offsets) < 2:
        raise ValueError("clip_offsets must contain at least two frame offsets")
    if offsets[0] != 0:
        raise ValueError("clip_offsets must start with 0")
    if any(offset < 0 for offset in offsets):
        raise ValueError("clip_offsets must be non-negative")
    if tuple(sorted(set(offsets))) != offsets:
        raise ValueError("clip_offsets must be strictly increasing and unique")
    return offsets


def _parse_clip_offsets(raw: str | Sequence[int] | None) -> tuple[int, ...]:
    if raw is None:
        return (0, 1, 2)
    if isinstance(raw, str):
        if not raw.strip():
            return (0, 1, 2)
        return _normalize_clip_offsets([item.strip() for item in raw.split(",") if item.strip()])
    return _normalize_clip_offsets(raw)


def _filename_parser_from_config(config: Any, context: str = "parser") -> FilenameParser:
    if config is None:
        return FilenameParser(context=context)
    if not isinstance(config, Mapping):
        raise ValueError(f"{context} must be a mapping")
    unknown = sorted(set(config) - PARSER_CONFIG_KEYS)
    if unknown:
        raise ValueError(f"{context} has unknown keys: {unknown}")
    return FilenameParser(
        regex=config.get("regex"),
        frame_group=config.get("frame_group", "frame"),
        video_group=config.get("video_group", "video"),
        context=context,
    )


def _normalize_manifest_format(value: str | None) -> str:
    manifest_format = (value or "clips").strip().lower()
    aliases = {"v1": "clips", "clip": "clips", "clips": "clips", "compact": "compact", "v2": "compact"}
    if manifest_format not in aliases:
        raise ValueError("format must be one of: clips, compact")
    return aliases[manifest_format]


def _normalize_image_probe(value: str | None, manifest_format: str) -> str:
    default = "first_per_video" if manifest_format == "compact" else "all"
    image_probe = (value or default).strip().lower()
    if image_probe not in {"all", "first_per_video", "none"}:
        raise ValueError("scan.image_probe must be one of: all, first_per_video, none")
    return image_probe


def _normalize_path_compression(value: str | None) -> str:
    path_compression = (value or "auto").strip().lower()
    if path_compression not in {"auto", "none"}:
        raise ValueError("path_compression must be one of: auto, none")
    return path_compression


def _normalize_scan_workers(value: int | None) -> int:
    workers = int(value or 0)
    if workers < 0:
        raise ValueError("scan.workers must be non-negative")
    return workers


def _ranges_from_sorted_ids(ids: Sequence[int]) -> list[list[int]]:
    if not ids:
        return []
    ranges: list[list[int]] = []
    start = prev = int(ids[0])
    for raw in ids[1:]:
        value = int(raw)
        if value == prev + 1:
            prev = value
            continue
        ranges.append([start, prev])
        start = prev = value
    ranges.append([start, prev])
    return ranges


def _count_ranges(ranges: Sequence[Sequence[int]]) -> int:
    return sum(int(end) - int(start) + 1 for start, end in ranges)


def _range_value_at(ranges: Sequence[Sequence[int]], index: int) -> int:
    remaining = int(index)
    for start, end in ranges:
        length = int(end) - int(start) + 1
        if remaining < length:
            return int(start) + remaining
        remaining -= length
    raise IndexError(f"range index {index} out of bounds")


def _resolve_compact_frame_path(video: CompactVideoRecord, frame_id: int) -> str:
    if video.path_template:
        return video.path_template.format(frame=frame_id)
    key = str(frame_id)
    if key not in video.frame_paths:
        raise KeyError(f"compact video {video.video_id!r} has no path for frame {frame_id}")
    return video.frame_paths[key]


def _compact_path_template(path: Path, frame_id: int) -> str | None:
    filename = path.name
    matches = list(re.finditer(r"\d+", filename))
    for match in reversed(matches):
        if int(match.group(0)) != frame_id:
            continue
        prefix = filename[: match.start()].replace("{", "{{").replace("}", "}}")
        suffix = filename[match.end() :].replace("{", "{{").replace("}", "}}")
        width = len(match.group(0))
        templated = f"{prefix}{{frame:0{width}d}}{suffix}"
        return str(path.parent / templated)
    return None


def _compact_paths(frames: dict[int, FrameRecord], mode: str) -> tuple[str | None, dict[str, str], str]:
    if mode == "none" or not frames:
        return None, {str(frame_id): record.path for frame_id, record in sorted(frames.items())}, "none"
    template: str | None = None
    for frame_id, record in sorted(frames.items()):
        candidate = _compact_path_template(Path(record.path), frame_id)
        if candidate is None:
            return None, {str(fid): item.path for fid, item in sorted(frames.items())}, "none"
        if template is None:
            template = candidate
        elif template != candidate:
            return None, {str(fid): item.path for fid, item in sorted(frames.items())}, "none"
    return template, {}, "template"


def _probe_images(paths: Sequence[Path], workers: int) -> dict[Path, tuple[int, int] | Exception]:
    unique_paths = list(dict.fromkeys(paths))
    if workers <= 1 or len(unique_paths) <= 1:
        return {path: _safe_probe_image(path) for path in unique_paths}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        return dict(zip(unique_paths, executor.map(_safe_probe_image, unique_paths)))


def _safe_probe_image(path: Path) -> tuple[int, int] | Exception:
    try:
        return _probe_image(path)
    except Exception as exc:  # returned for diagnostics, not swallowed
        return exc


def _iter_image_files(directory: Path) -> list[Path]:
    files: list[Path] = []
    for item in directory.iterdir():
        if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS:
            files.append(item)
    return sorted(files, key=lambda p: p.name)


def _probe_image(path: Path) -> tuple[int, int]:
    with Image.open(path) as im:
        size = im.size
        im.verify()
        return size


def _record_filtered_clip(
    stat: ManifestStats,
    reason: str,
    source: str,
    game: str,
    scene: str,
    video_id: str,
    base_frame_id: int,
    wanted_frame_ids: list[int],
    frames: dict[int, FrameRecord],
    details: dict[str, Any] | None = None,
) -> None:
    available = [fid for fid in wanted_frame_ids if fid in frames]
    missing = [fid for fid in wanted_frame_ids if fid not in frames]
    stat.filtered_clip_records.append(
        FilteredClipRecord(
            reason=reason,
            source=source,
            game=game,
            scene=scene,
            video_id=video_id,
            base_frame_id=base_frame_id,
            wanted_frame_ids=list(wanted_frame_ids),
            available_frame_ids=available,
            missing_frame_ids=missing,
            paths=[frames[fid].path for fid in available],
            details=details or {},
        )
    )


def _append_limited_example(examples: list[Any], value: Any, limit: int = DIAGNOSTIC_EXAMPLE_LIMIT) -> None:
    if len(examples) < limit:
        examples.append(value)


def _validate_manifest_sources(sources: list[dict[str, Any]]) -> None:
    if not sources:
        raise ValueError("sources must be non-empty")
    seen: set[str] = set()
    for index, source in enumerate(sources):
        context = f"sources[{index}]"
        if not isinstance(source, dict):
            raise ValueError(f"{context} must be a mapping")
        name = source.get("name")
        pattern = source.get("glob")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{context}.name must be non-empty")
        if name in seen:
            raise ValueError(f"duplicate manifest source name {name!r}")
        seen.add(name)
        if not isinstance(pattern, str) or not pattern.strip():
            raise ValueError(f"{context}.glob must be non-empty")
        if "parser" in source:
            _filename_parser_from_config(source["parser"], f"{context}.parser")


def build_manifest(
    sources: list[dict[str, Any]],
    output: str | Path,
    clip_offsets: Sequence[int] | Iterable[int] = (0, 1, 2),
    parser: Optional[FilenameParser] = None,
    overlap_policy: str = "warn",
    logger: Optional[logging.Logger] = None,
    manifest_format: str = "clips",
    image_probe: str | None = None,
    scan_workers: int = 0,
    path_compression: str = "auto",
) -> Manifest:
    if overlap_policy not in {"error", "warn", "ignore"}:
        raise ValueError("overlap_policy must be one of: error, warn, ignore")
    _validate_manifest_sources(sources)
    offsets = _normalize_clip_offsets(clip_offsets)
    parser = parser or FilenameParser()
    manifest_format = _normalize_manifest_format(manifest_format)
    image_probe = _normalize_image_probe(image_probe, manifest_format)
    scan_workers = _normalize_scan_workers(scan_workers)
    path_compression = _normalize_path_compression(path_compression)
    clips: list[ClipRecord] = []
    videos: list[CompactVideoRecord] = []
    stats: list[ManifestStats] = []
    path_to_sources: dict[str, list[str]] = defaultdict(list)

    for src in sources:
        name = src["name"]
        pattern = src["glob"]
        source_parser = _filename_parser_from_config(src["parser"], f"source {name!r}.parser") if "parser" in src else parser
        directories = [Path(p) for p in glob.glob(pattern) if Path(p).is_dir()]
        stat = ManifestStats(source=name, glob_pattern=pattern, matched_dirs=len(directories))
        stat.manifest_format = manifest_format
        stat.image_probe = image_probe
        stat.scan_workers = scan_workers
        stat.path_compression = path_compression
        grouped: dict[tuple[str, str, str, str], dict[int, FrameRecord]] = defaultdict(dict)
        resolutions: dict[tuple[str, str, str, str], set[tuple[int, int]]] = defaultdict(set)
        seen_frame_paths: dict[tuple[str, str, str, str], dict[int, Path]] = defaultdict(dict)

        for directory in sorted(directories):
            parts = directory.parts
            game = parts[-2] if len(parts) >= 2 else "unknown_game"
            scene = parts[-1]
            files = _iter_image_files(directory)
            dir_report = {
                "path": str(directory),
                "image_count": len(files),
                "parse_failures": 0,
                "duplicate_frames": 0,
                "corrupt_images": 0,
                "parse_failure_examples": [],
                "duplicate_frame_examples": [],
                "corrupt_image_examples": [],
                "image_probe": image_probe,
                "scan_workers": scan_workers,
            }
            stat.image_count += len(files)
            pending: list[dict[str, Any]] = []
            for path in files:
                path_to_sources[str(path.resolve())].append(name)
                try:
                    video_local, frame_id = source_parser.parse(path)
                except ValueError:
                    stat.parse_failures += 1
                    dir_report["parse_failures"] += 1
                    _append_limited_example(dir_report["parse_failure_examples"], str(path))
                    continue
                video_id = f"{game}/{scene}/{video_local}"
                key = (name, game, scene, video_id)
                if frame_id in seen_frame_paths[key]:
                    stat.duplicate_frames += 1
                    dir_report["duplicate_frames"] += 1
                    existing_path = seen_frame_paths[key][frame_id]
                    _append_limited_example(
                        dir_report["duplicate_frame_examples"],
                        {
                            "frame_id": frame_id,
                            "video_id": video_id,
                            "path": str(path),
                            "existing_path": str(existing_path),
                        },
                    )
                    continue
                seen_frame_paths[key][frame_id] = path
                pending.append(
                    {
                        "path": path,
                        "key": key,
                        "frame_id": frame_id,
                        "video_id": video_id,
                        "game": game,
                        "scene": scene,
                    }
                )

            first_probe_by_key: dict[tuple[str, str, str, str], Path] = {}
            if image_probe == "all":
                probe_paths = [item["path"] for item in pending]
            elif image_probe == "first_per_video":
                for item in sorted(pending, key=lambda value: (value["key"], value["frame_id"])):
                    first_probe_by_key.setdefault(item["key"], item["path"])
                probe_paths = list(first_probe_by_key.values())
            else:
                probe_paths = []
            probe_results = _probe_images(probe_paths, scan_workers)
            key_sizes: dict[tuple[str, str, str, str], tuple[int, int]] = {}
            failed_keys: set[tuple[str, str, str, str]] = set()
            if image_probe == "first_per_video":
                path_to_key = {path: key for key, path in first_probe_by_key.items()}
                for path, result in probe_results.items():
                    key = path_to_key[path]
                    if isinstance(result, Exception):
                        failed_keys.add(key)
                        stat.corrupt_images += 1
                        dir_report["corrupt_images"] += 1
                        _append_limited_example(dir_report["corrupt_image_examples"], str(path))
                    else:
                        key_sizes[key] = result

            for item in pending:
                path = item["path"]
                key = item["key"]
                if key in failed_keys:
                    continue
                if image_probe == "all":
                    result = probe_results.get(path)
                    if isinstance(result, Exception):
                        stat.corrupt_images += 1
                        dir_report["corrupt_images"] += 1
                        _append_limited_example(dir_report["corrupt_image_examples"], str(path))
                        continue
                    if result is None:
                        width, height = 0, 0
                    else:
                        width, height = result
                elif image_probe == "first_per_video":
                    width, height = key_sizes[key]
                else:
                    width, height = 0, 0
                resolutions[key].add((width, height))
                grouped[key][item["frame_id"]] = FrameRecord(
                    path=str(path),
                    frame_id=item["frame_id"],
                    video_id=item["video_id"],
                    source=name,
                    game=item["game"],
                    scene=item["scene"],
                    width=width,
                    height=height,
                )
            stat.directory_reports.append(dir_report)

        max_offset = max(offsets)
        for key, frames in grouped.items():
            if len(resolutions[key]) > 1:
                stat.resolution_changes += 1
            source, game, scene, video_id = key
            frame_ids = sorted(frames)
            frame_set = set(frame_ids)
            valid_starts: list[int] = []
            for frame_id in frame_ids:
                wanted = [frame_id + off for off in offsets]
                if frame_id + max_offset > frame_ids[-1]:
                    continue
                missing = [fid for fid in wanted if fid not in frame_set]
                if missing:
                    stat.missing_frames += len(missing)
                    stat.filtered_clips["missing_frame"] += 1
                    _record_filtered_clip(
                        stat,
                        reason="missing_frame",
                        source=source,
                        game=game,
                        scene=scene,
                        video_id=video_id,
                        base_frame_id=frame_id,
                        wanted_frame_ids=wanted,
                        frames=frames,
                        details={"missing_frame_ids": missing},
                    )
                    continue
                records = [frames[fid] for fid in wanted]
                if len({(r.width, r.height) for r in records}) != 1:
                    stat.filtered_clips["resolution_mismatch"] += 1
                    _record_filtered_clip(
                        stat,
                        reason="resolution_mismatch",
                        source=source,
                        game=game,
                        scene=scene,
                        video_id=video_id,
                        base_frame_id=frame_id,
                        wanted_frame_ids=wanted,
                        frames=frames,
                        details={
                            "resolutions": {
                                str(record.frame_id): [record.width, record.height]
                                for record in records
                            }
                        },
                    )
                    continue
                valid_starts.append(frame_id)
                if manifest_format == "clips":
                    sample_id = _stable_id([source, video_id, *wanted])
                    clips.append(
                        ClipRecord(
                            sample_id=sample_id,
                            source=source,
                            game=game,
                            scene=scene,
                            video_id=video_id,
                            frame_ids=wanted,
                            paths=[r.path for r in records],
                            width=records[0].width,
                            height=records[0].height,
                        )
                    )
                    stat.valid_clips += 1
            if manifest_format == "compact" and valid_starts:
                template, frame_paths, compression = _compact_paths(frames, path_compression)
                first_record = frames[frame_ids[0]]
                clip_start_ranges = _ranges_from_sorted_ids(valid_starts)
                clip_count = _count_ranges(clip_start_ranges)
                videos.append(
                    CompactVideoRecord(
                        source=source,
                        game=game,
                        scene=scene,
                        video_id=video_id,
                        width=first_record.width,
                        height=first_record.height,
                        frame_ranges=_ranges_from_sorted_ids(frame_ids),
                        clip_start_ranges=clip_start_ranges,
                        clip_count=clip_count,
                        path_template=template,
                        frame_paths=frame_paths,
                        path_compression=compression,
                    )
                )
                stat.valid_clips += clip_count
        stats.append(stat)

    overlap = []
    for path, names in sorted(path_to_sources.items()):
        if len(set(names)) > 1:
            overlap.append(f"{path} matched by {sorted(set(names))}")
    if overlap:
        message = "\n".join(overlap[:20])
        if len(overlap) > 20:
            message += f"\n... (+{len(overlap) - 20} more)"
        if overlap_policy == "error":
            raise ValueError(f"source glob overlap detected:\n{message}")
        if overlap_policy == "warn" and logger:
            logger.warning("source glob overlap detected:\n%s", message)

    manifest = Manifest(
        version=2 if manifest_format == "compact" else 1,
        clips=clips,
        stats=stats,
        overlap_warnings=overlap,
        clip_offsets=list(offsets),
        videos=videos,
        manifest_format=manifest_format,
    )
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(output.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(manifest.to_dict(), f, ensure_ascii=False, indent=2)
    tmp.replace(output)
    if logger:
        logger.info("wrote manifest %s with %d clips", output, manifest_clip_count(manifest))
    return manifest


def load_manifest(path: str | Path) -> Manifest:
    with Path(path).open("r", encoding="utf-8") as f:
        data = json.load(f)
    videos = [
        video if isinstance(video, CompactVideoRecord) else CompactVideoRecord(**video)
        for video in data.get("videos", [])
    ]
    manifest_format = data.get("format") or ("compact" if videos else "clips")
    return Manifest(
        version=data["version"],
        clips=[ClipRecord(**item) for item in data.get("clips", [])],
        stats=[_load_manifest_stat(item) for item in data.get("stats", [])],
        overlap_warnings=list(data.get("overlap_warnings", [])),
        clip_offsets=list(data.get("clip_offsets", [0, 1, 2])),
        videos=videos,
        manifest_format=manifest_format,
    )


def _load_manifest_stat(item: dict[str, Any]) -> ManifestStats:
    data = dict(item)
    data["filtered_clip_records"] = [
        record if isinstance(record, FilteredClipRecord) else FilteredClipRecord(**record)
        for record in data.get("filtered_clip_records", [])
    ]
    data["filtered_clips"] = dict(data.get("filtered_clips", {}))
    return ManifestStats(**data)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config")
    parser.add_argument("--source", action="append", help="name=glob pattern")
    parser.add_argument("--output")
    parser.add_argument("--clip-offsets", help="comma-separated relative frame offsets, for example 0,1,2,3,4")
    parser.add_argument("--format", dest="manifest_format", choices=["clips", "compact"], default=None)
    parser.add_argument("--image-probe", choices=["all", "first_per_video", "none"], default=None)
    parser.add_argument("--scan-workers", type=int, default=0)
    parser.add_argument("--path-compression", choices=["auto", "none"], default="auto")
    parser.add_argument("--report-output")
    parser.add_argument("--filtered-ratio-warn", type=float, default=0.25)
    parser.add_argument("--report-max-examples", type=int, default=20)
    args = parser.parse_args()
    if args.config:
        with Path(args.config).open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        sources = cfg.get("sources", [])
        output = cfg["output"]
        parser_cfg = cfg.get("parser", {})
        filename_parser = _filename_parser_from_config(parser_cfg, "parser")
        overlap_policy = cfg.get("overlap_policy", "warn")
        clip_offsets = _parse_clip_offsets(cfg.get("clip_offsets"))
        manifest_format = _normalize_manifest_format(cfg.get("format", args.manifest_format))
        scan_cfg = cfg.get("scan", {}) or {}
        if not isinstance(scan_cfg, Mapping):
            raise ValueError("scan must be a mapping")
        image_probe = _normalize_image_probe(scan_cfg.get("image_probe", args.image_probe), manifest_format)
        scan_workers = _normalize_scan_workers(scan_cfg.get("workers", args.scan_workers))
        path_compression = _normalize_path_compression(cfg.get("path_compression", args.path_compression))
        report_cfg = cfg.get("report", {}) or {}
        report_output = report_cfg.get("output", args.report_output)
        filtered_ratio_warn = float(report_cfg.get("filtered_ratio_warn", args.filtered_ratio_warn))
        report_max_examples = int(report_cfg.get("max_examples", args.report_max_examples))
    else:
        if not args.source or not args.output:
            raise SystemExit("--source and --output are required when --config is not used")
        sources = []
        for item in args.source:
            name, pattern = item.split("=", 1)
            sources.append({"name": name, "glob": pattern})
        output = args.output
        filename_parser = FilenameParser()
        overlap_policy = "warn"
        clip_offsets = _parse_clip_offsets(args.clip_offsets)
        manifest_format = _normalize_manifest_format(args.manifest_format)
        image_probe = _normalize_image_probe(args.image_probe, manifest_format)
        scan_workers = _normalize_scan_workers(args.scan_workers)
        path_compression = _normalize_path_compression(args.path_compression)
        report_output = args.report_output
        filtered_ratio_warn = args.filtered_ratio_warn
        report_max_examples = args.report_max_examples
    manifest = build_manifest(
        sources=sources,
        output=output,
        clip_offsets=clip_offsets,
        parser=filename_parser,
        overlap_policy=overlap_policy,
        manifest_format=manifest_format,
        image_probe=image_probe,
        scan_workers=scan_workers,
        path_compression=path_compression,
    )
    if report_output:
        write_manifest_report(
            manifest,
            report_output,
            filtered_ratio_warn=filtered_ratio_warn,
            max_examples=report_max_examples,
        )


if __name__ == "__main__":
    main()
