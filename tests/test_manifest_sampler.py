from pathlib import Path
from collections import Counter
import subprocess
import sys

import torch
from PIL import Image
import yaml

from vfipipeline.config.schema import SourceConfig
from vfipipeline.data.dataset import ManifestVfiDataset
import vfipipeline.data.manifest as manifest_module
from vfipipeline.data.manifest import (
    build_manifest,
    build_manifest_report,
    iter_manifest_clips,
    load_manifest,
    manifest_clip_count,
    summarize_manifest,
    summarize_source_manifests,
)
from vfipipeline.data.sampler import DistributedEvalSampler, HierarchicalDistributedSampler
from vfipipeline.data.splits import collect_video_locations, validate_video_split_overlap


def _write_frame(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), color=(1, 2, 3)).save(path)


def _write_sized_frame(path: Path, size: tuple[int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=(1, 2, 3)).save(path)


def _build_source_manifest(tmp_path: Path, name: str, game: str, scene: str, videos: int = 2, frames: int = 8) -> Path:
    root = tmp_path / "data" / game / scene
    for video in range(videos):
        for frame in range(frames):
            _write_frame(root / f"video{video}_{frame:05d}.png")
    output = tmp_path / f"{name}.json"
    build_manifest([{"name": name, "glob": str(root)}], output)
    return output


def test_manifest_detects_missing_and_builds_clips(tmp_path):
    scene = tmp_path / "data" / "GameA" / "base1"
    for frame in [1, 2, 3, 5]:
        _write_frame(scene / f"video_{frame:05d}.png")
    out = tmp_path / "manifest.json"
    manifest = build_manifest([{"name": "base", "glob": str(scene)}], out)
    assert out.exists()
    assert manifest.stats[0].valid_clips == 1
    assert manifest.stats[0].missing_frames > 0
    assert manifest.stats[0].directory_reports[0]["image_count"] == 4
    summary = summarize_manifest(manifest)
    assert summary["clip_count"] == 1
    assert summary["sources"][0]["image_count"] == 4
    assert summary["sources"][0]["filtered_clips"]["missing_frame"] > 0
    assert summary["sources"][0]["filtered_clip_record_count"] > 0
    example = summary["sources"][0]["filtered_clip_examples"][0]
    assert example["reason"] == "missing_frame"
    assert example["wanted_frame_ids"] == [2, 3, 4]
    assert example["missing_frame_ids"] == [4]
    loaded = load_manifest(out)
    assert loaded.stats[0].filtered_clip_records[0].reason == "missing_frame"


def test_manifest_supports_multi_frame_clip_offsets(tmp_path):
    scene = tmp_path / "data" / "GameA" / "base1"
    for frame in range(6):
        _write_frame(scene / f"video_{frame:05d}.png")
    out = tmp_path / "manifest.json"

    manifest = build_manifest([{"name": "base", "glob": str(scene)}], out, clip_offsets=(0, 1, 2, 3, 4))
    loaded = load_manifest(out)
    summary = summarize_manifest(out)

    assert manifest.clip_offsets == [0, 1, 2, 3, 4]
    assert loaded.clip_offsets == [0, 1, 2, 3, 4]
    assert summary["clip_offsets"] == [0, 1, 2, 3, 4]
    assert manifest.stats[0].valid_clips == 2
    assert manifest.clips[0].frame_ids == [0, 1, 2, 3, 4]
    assert len(manifest.clips[0].paths) == 5


def test_manifest_rejects_invalid_clip_offsets(tmp_path):
    scene = tmp_path / "data" / "GameA" / "base1"
    for frame in range(4):
        _write_frame(scene / f"video_{frame:05d}.png")
    out = tmp_path / "manifest.json"

    invalid_values = [
        (1, 2, 3),
        (0,),
        (0, 2, 2),
        (0, 3, 2),
        (0, -1, 2),
    ]
    for offsets in invalid_values:
        try:
            build_manifest([{"name": "base", "glob": str(scene)}], out, clip_offsets=offsets)
        except ValueError as exc:
            assert "clip_offsets" in str(exc)
        else:
            raise AssertionError(f"expected invalid clip_offsets {offsets} to raise")


def test_manifest_records_resolution_mismatch_filtered_clip(tmp_path):
    scene = tmp_path / "data" / "GameA" / "base1"
    _write_sized_frame(scene / "clip_00000.png", (8, 8))
    _write_sized_frame(scene / "clip_00001.png", (10, 8))
    _write_sized_frame(scene / "clip_00002.png", (8, 8))
    out = tmp_path / "manifest.json"

    manifest = build_manifest([{"name": "base", "glob": str(scene)}], out)
    stat = manifest.stats[0]

    assert stat.valid_clips == 0
    assert stat.filtered_clips["resolution_mismatch"] == 1
    record = stat.filtered_clip_records[0]
    assert record.reason == "resolution_mismatch"
    assert record.paths == [str(scene / "clip_00000.png"), str(scene / "clip_00001.png"), str(scene / "clip_00002.png")]
    assert record.details["resolutions"]["1"] == [10, 8]


def test_manifest_report_flags_high_filtered_ratio_and_problem_dirs(tmp_path):
    scene = tmp_path / "data" / "GameA" / "base1"
    for frame in [0, 1, 2, 3, 5]:
        _write_frame(scene / f"clip_{frame:05d}.png")
    (scene / "bad_name.png").write_text("x", encoding="utf-8")
    out = tmp_path / "manifest.json"
    manifest = build_manifest([{"name": "base", "glob": str(scene)}], out)

    report = build_manifest_report(manifest, filtered_ratio_warn=0.1, max_examples=3)

    source = report["sources"][0]
    reasons = {warning["reason"] for warning in source["warnings"]}
    assert "high_filtered_ratio" in reasons
    assert "parse_failures" in reasons
    assert source["top_problem_directories"][0]["parse_failures"] == 1
    assert report["totals"]["filtered_ratio"] > 0


def test_manifest_rejects_invalid_or_duplicate_sources(tmp_path):
    scene = tmp_path / "data" / "GameA" / "base1"
    for frame in range(3):
        _write_frame(scene / f"clip_{frame:05d}.png")
    out = tmp_path / "manifest.json"

    invalid_cases = [
        ([], "sources"),
        ([{"name": "", "glob": str(scene)}], "name"),
        ([{"name": "base", "glob": ""}], "glob"),
        ([{"name": "base", "glob": str(scene)}, {"name": "base", "glob": str(scene)}], "duplicate"),
    ]
    for sources, pattern in invalid_cases:
        try:
            build_manifest(sources, out)
        except ValueError as exc:
            assert pattern in str(exc)
        else:
            raise AssertionError(f"expected invalid sources {sources!r} to raise")


def test_manifest_source_parser_override_supports_custom_filename_groups(tmp_path):
    custom_scene = tmp_path / "data" / "GameA" / "custom"
    default_scene = tmp_path / "data" / "GameB" / "default"
    for frame in range(4):
        _write_frame(custom_scene / f"clipA.frame-{frame:04d}.png")
        _write_frame(default_scene / f"videoB_{frame:05d}.png")
    out = tmp_path / "manifest.json"

    manifest = build_manifest(
        [
            {
                "name": "custom",
                "glob": str(custom_scene),
                "parser": {
                    "regex": r"(?P<video>clip[A-Z])\.frame-(?P<frame>\d+)",
                    "frame_group": "frame",
                    "video_group": "video",
                },
            },
            {"name": "default", "glob": str(default_scene)},
        ],
        out,
    )

    custom_clips = [clip for clip in manifest.clips if clip.source == "custom"]
    default_clips = [clip for clip in manifest.clips if clip.source == "default"]
    assert custom_clips
    assert default_clips
    assert custom_clips[0].video_id == "GameA/custom/clipA"
    assert custom_clips[0].frame_ids == [0, 1, 2]
    assert default_clips[0].video_id == "GameB/default/videoB_"


def test_manifest_rejects_invalid_parser_config_before_writing_output(tmp_path):
    scene = tmp_path / "data" / "GameA" / "base1"
    for frame in range(3):
        _write_frame(scene / f"clip_{frame:05d}.png")
    out = tmp_path / "manifest.json"

    invalid_cases = [
        ({"parser": "not-a-mapping"}, "parser"),
        ({"parser": {"regex": "(", "frame_group": "frame"}}, "regex"),
        ({"parser": {"regex": r"(?P<idx>\d+)", "frame_group": "frame"}}, "frame_group"),
        ({"parser": {"regex": r"(?P<frame>\d+)", "frame_group": "frame", "video_group": "video"}}, "video_group"),
        ({"parser": {"regex": r"(?P<frame>\d+)", "unknown": "x"}}, "unknown"),
        ({"parser": {"regex": r"(?P<frame>\d+)", "frame_group": ""}}, "frame_group"),
    ]
    for override, pattern in invalid_cases:
        source = {"name": "base", "glob": str(scene)}
        source.update(override)
        try:
            build_manifest([source], out)
        except ValueError as exc:
            assert pattern in str(exc)
        else:
            raise AssertionError(f"expected invalid parser config {override!r} to raise")
        assert not out.exists()


def test_manifest_report_surfaces_empty_dirs_and_file_examples(tmp_path):
    root = tmp_path / "data" / "GameA"
    empty = root / "empty_scene"
    scene = root / "base1"
    empty.mkdir(parents=True)
    _write_frame(scene / "dup_0.png")
    _write_frame(scene / "dup_00000.png")
    (scene / "bad_name.png").write_text("not an image", encoding="utf-8")
    (scene / "broken_00001.png").write_text("not an image", encoding="utf-8")
    out = tmp_path / "manifest.json"

    manifest = build_manifest([{"name": "base", "glob": str(root / "*")}], out)
    report = build_manifest_report(manifest, filtered_ratio_warn=0.0, max_examples=5)

    source = report["sources"][0]
    reasons = {warning["reason"] for warning in source["warnings"]}
    assert source["empty_directories"] == 1
    assert {"empty_directories", "parse_failures", "duplicate_frames", "corrupt_images"} <= reasons
    assert source["top_problem_directories"][0]["duplicate_frame_examples"][0]["frame_id"] == 0
    assert source["top_problem_directories"][0]["parse_failure_examples"][0].endswith("bad_name.png")
    assert source["top_problem_directories"][0]["corrupt_image_examples"][0].endswith("broken_00001.png")
    empty_reports = [item for item in source["top_problem_directories"] if item["path"] == str(empty)]
    assert empty_reports and empty_reports[0]["problem_count"] == 1


def test_manifest_report_rejects_invalid_report_options(tmp_path):
    scene = tmp_path / "data" / "GameA" / "base1"
    for frame in range(3):
        _write_frame(scene / f"clip_{frame:05d}.png")
    out = tmp_path / "manifest.json"
    manifest = build_manifest([{"name": "base", "glob": str(scene)}], out)

    for kwargs, pattern in [
        ({"filtered_ratio_warn": True}, "filtered_ratio_warn"),
        ({"filtered_ratio_warn": 1.1}, "filtered_ratio_warn"),
        ({"max_examples": True}, "max_examples"),
        ({"max_examples": -1}, "max_examples"),
    ]:
        try:
            build_manifest_report(manifest, **kwargs)
        except ValueError as exc:
            assert pattern in str(exc)
        else:
            raise AssertionError(f"expected invalid report options {kwargs!r} to raise")


def test_compact_manifest_matches_v1_clip_ids_and_uses_path_template(tmp_path):
    scene = tmp_path / "data" / "GameA" / "base1"
    for frame in range(5):
        _write_frame(scene / f"tiny_{frame:05d}.png")
    v1_path = tmp_path / "manifest_v1.json"
    v2_path = tmp_path / "manifest_v2.json"

    v1 = build_manifest([{"name": "base", "glob": str(scene)}], v1_path)
    v2 = build_manifest(
        [{"name": "base", "glob": str(scene)}],
        v2_path,
        manifest_format="compact",
        image_probe="first_per_video",
    )
    loaded = load_manifest(v2_path)
    v1_ids = [clip.sample_id for clip in v1.clips]
    v2_clips = list(iter_manifest_clips(loaded))

    assert loaded.version == 2
    assert loaded.manifest_format == "compact"
    assert loaded.clips == []
    assert manifest_clip_count(loaded) == len(v1.clips) == 3
    assert [clip.sample_id for clip in v2_clips] == v1_ids
    assert loaded.videos[0].path_template is not None
    assert "{frame:05d}" in loaded.videos[0].path_template
    assert loaded.videos[0].frame_paths == {}
    assert loaded.videos[0].frame_ranges == [[0, 4]]
    assert loaded.videos[0].clip_start_ranges == [[0, 2]]


def test_compact_manifest_path_compression_falls_back_for_irregular_names(tmp_path):
    scene = tmp_path / "data" / "GameA" / "base1"
    names = ["left_0.png", "middle_1.png", "right_2.png", "extra_3.png"]
    for name in names:
        _write_frame(scene / name)
    out = tmp_path / "manifest_v2.json"

    manifest = build_manifest(
        [
            {
                "name": "base",
                "glob": str(scene),
                "parser": {"regex": r".*_(?P<frame>\d+)", "frame_group": "frame", "video_group": None},
            }
        ],
        out,
        manifest_format="compact",
        image_probe="first_per_video",
    )

    video = manifest.videos[0]
    assert video.path_template is None
    assert video.path_compression == "none"
    assert sorted(video.frame_paths) == ["0", "1", "2", "3"]


def test_compact_manifest_first_per_video_probe_does_not_open_every_image(tmp_path, monkeypatch):
    scene = tmp_path / "data" / "GameA" / "base1"
    for frame in range(7):
        _write_frame(scene / f"tiny_{frame:05d}.png")
    out = tmp_path / "manifest_v2.json"
    probed: list[Path] = []

    def fake_probe(path: Path) -> tuple[int, int]:
        probed.append(path)
        return (8, 8)

    monkeypatch.setattr(manifest_module, "_probe_image", fake_probe)
    manifest = build_manifest(
        [{"name": "base", "glob": str(scene)}],
        out,
        manifest_format="compact",
        image_probe="first_per_video",
    )

    assert len(probed) == 1
    assert manifest.stats[0].image_probe == "first_per_video"
    assert manifest.stats[0].valid_clips == 5


def test_compact_manifest_dataset_and_sampler_are_lazy_compatible(tmp_path):
    base_scene = tmp_path / "data" / "GameA" / "base"
    hard_scene = tmp_path / "data" / "GameA" / "hard"
    for frame in range(6):
        _write_frame(base_scene / f"base_{frame:05d}.png")
        _write_frame(hard_scene / f"hard_{frame:05d}.png")
    out = tmp_path / "manifest_v2.json"
    manifest = build_manifest(
        [{"name": "base", "glob": str(base_scene)}, {"name": "hard", "glob": str(hard_scene)}],
        out,
        manifest_format="compact",
        image_probe="first_per_video",
    )
    dataset = ManifestVfiDataset(
        [
            SourceConfig(name="base", manifest=str(out), weight=0.8),
            SourceConfig(name="hard", manifest=str(out), weight=0.2),
        ]
    )
    sampler = HierarchicalDistributedSampler(
        dataset,
        [SourceConfig(name="base", manifest=str(out), weight=0.8), SourceConfig(name="hard", manifest=str(out), weight=0.2)],
        samples_per_epoch=200,
        seed=3,
    )

    assert manifest_clip_count(manifest) == 8
    assert len(dataset.clips) == 0
    assert len(dataset) == 8
    item = dataset[0]
    assert item["inputs"]["img0"].shape == (3, 8, 8)
    assert item["targets"]["middle"].shape == (3, 8, 8)
    counts = Counter(dataset.get_clip(index).source for index in sampler)
    assert counts["base"] > counts["hard"]

    src = [SourceConfig(name="base", manifest=str(out), weight=0.8), SourceConfig(name="hard", manifest=str(out), weight=0.2)]
    rank0 = HierarchicalDistributedSampler(dataset, src, samples_per_epoch=20, rank=0, world_size=2, seed=7)
    rank1 = HierarchicalDistributedSampler(dataset, src, samples_per_epoch=20, rank=1, world_size=2, seed=7)
    seq0 = list(rank0)
    seq1 = list(rank1)
    assert len(seq0) == len(seq1) == 10
    reconstructed = []
    for offset in range(len(seq0)):
        reconstructed.extend([seq0[offset], seq1[offset]])
    expected = list(HierarchicalDistributedSampler(dataset, src, samples_per_epoch=20, rank=0, world_size=1, seed=7))
    assert reconstructed == expected

    rank0.advance(3)
    resumed = HierarchicalDistributedSampler(dataset, src, samples_per_epoch=20, rank=0, world_size=2, seed=7)
    resumed.load_state_dict(rank0.state_dict())
    assert list(resumed) == seq0[3:]
    resumed.set_epoch(1)
    assert list(resumed) != seq0


def test_manifest_cli_writes_report_from_config(tmp_path):
    scene = tmp_path / "data" / "GameA" / "base1"
    for frame in [0, 1, 2, 3, 5]:
        _write_frame(scene / f"clip_{frame:05d}.png")
    manifest_path = tmp_path / "manifest.json"
    report_path = tmp_path / "manifest.report.json"
    config_path = tmp_path / "manifest.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "output": str(manifest_path),
                "overlap_policy": "warn",
                "clip_offsets": [0, 1, 2, 3],
                "parser": {"regex": None, "frame_group": "frame", "video_group": "video"},
                "report": {"output": str(report_path), "filtered_ratio_warn": 0.1, "max_examples": 2},
                "sources": [{"name": "base", "glob": str(scene)}],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    result = subprocess.run(
        [sys.executable, "-m", "vfipipeline.build_manifest", "--config", str(config_path)],
        cwd=Path(__file__).resolve().parents[1],
        text=True,
        capture_output=True,
        timeout=60,
    )

    assert result.returncode == 0, result.stderr
    assert manifest_path.exists()
    manifest = load_manifest(manifest_path)
    assert manifest.clip_offsets == [0, 1, 2, 3]
    assert manifest.clips[0].frame_ids == [0, 1, 2, 3]
    report = yaml.safe_load(report_path.read_text(encoding="utf-8"))
    assert report["clip_offsets"] == [0, 1, 2, 3]
    assert report["sources"][0]["filtered_clip_examples"]
    assert report["thresholds"]["filtered_ratio_warn"] == 0.1


def test_manifest_cli_accepts_clip_offsets_argument(tmp_path):
    scene = tmp_path / "data" / "GameA" / "base1"
    for frame in range(5):
        _write_frame(scene / f"clip_{frame:05d}.png")
    manifest_path = tmp_path / "manifest.json"

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "vfipipeline.build_manifest",
            "--source",
            f"base={scene}",
            "--output",
            str(manifest_path),
            "--clip-offsets",
            "0,1,2,3",
        ],
        cwd=Path(__file__).resolve().parents[1],
        text=True,
        capture_output=True,
        timeout=60,
    )

    assert result.returncode == 0, result.stderr
    manifest = load_manifest(manifest_path)
    assert manifest.clip_offsets == [0, 1, 2, 3]
    assert manifest.clips[0].frame_ids == [0, 1, 2, 3]


def test_summarize_source_manifests_includes_configured_source(tmp_path):
    chosen_scene = tmp_path / "data" / "GameA" / "chosen"
    ignored_scene = tmp_path / "data" / "GameA" / "ignored"
    overlap_scene = tmp_path / "data" / "GameA" / "overlap"
    for frame in range(4):
        _write_frame(chosen_scene / f"video0_{frame:05d}.png")
        _write_frame(ignored_scene / f"video0_{frame:05d}.png")
        _write_frame(overlap_scene / f"video0_{frame:05d}.png")
    manifest_path = tmp_path / "mixed.json"
    build_manifest(
        [
            {"name": "chosen", "glob": str(chosen_scene)},
            {"name": "ignored", "glob": str(ignored_scene)},
            {"name": "ignored_overlap", "glob": str(overlap_scene)},
            {"name": "ignored_overlap_copy", "glob": str(overlap_scene)},
        ],
        manifest_path,
    )

    summaries = summarize_source_manifests([SourceConfig(name="chosen", manifest=str(manifest_path), weight=1.0)])
    assert summaries[0]["configured_source"] == "chosen"
    assert summaries[0]["manifest"] == str(manifest_path)
    assert summaries[0]["clip_count"] == 2
    assert summaries[0]["manifest_clip_count"] == 8
    assert summaries[0]["manifest_overlap_count"] > 0
    assert summaries[0]["overlap_count"] == 0
    assert summaries[0]["manifest_sources"] == ["chosen", "ignored", "ignored_overlap", "ignored_overlap_copy"]
    assert [item["source"] for item in summaries[0]["sources"]] == ["chosen"]


def test_hierarchical_sampler_shards_by_rank(tmp_path):
    scene = tmp_path / "data" / "GameA" / "base1"
    for frame in range(10):
        _write_frame(scene / f"clip_{frame:05d}.png")
    out = tmp_path / "manifest.json"
    build_manifest([{"name": "base", "glob": str(scene)}], out)
    dataset = ManifestVfiDataset([SourceConfig(name="base", manifest=str(out), weight=1.0)])
    src = [SourceConfig(name="base", manifest=str(out), weight=1.0)]
    rank0 = list(HierarchicalDistributedSampler(dataset, src, samples_per_epoch=8, rank=0, world_size=2, seed=1))
    rank1 = list(HierarchicalDistributedSampler(dataset, src, samples_per_epoch=8, rank=1, world_size=2, seed=1))
    assert len(rank0) == len(rank1) == 4
    assert rank0 != rank1


def test_hierarchical_sampler_reconstructs_global_sequence_from_ranks(tmp_path):
    manifest = _build_source_manifest(tmp_path, "base", "GameA", "base1", videos=3, frames=8)
    src = [SourceConfig(name="base", manifest=str(manifest), weight=1.0)]
    dataset = ManifestVfiDataset(src)
    samples_per_epoch = 10
    world_size = 3
    total_size = 12

    rank_sequences = [
        list(HierarchicalDistributedSampler(dataset, src, samples_per_epoch=samples_per_epoch, rank=rank, world_size=world_size, seed=11))
        for rank in range(world_size)
    ]
    assert [len(seq) for seq in rank_sequences] == [4, 4, 4]

    reconstructed = []
    for offset in range(len(rank_sequences[0])):
        for rank in range(world_size):
            reconstructed.append(rank_sequences[rank][offset])

    expected = list(HierarchicalDistributedSampler(dataset, src, samples_per_epoch=total_size, rank=0, world_size=1, seed=11))
    assert reconstructed == expected


def test_hierarchical_sampler_set_epoch_and_resume_continuation(tmp_path):
    manifest = _build_source_manifest(tmp_path, "base", "GameA", "base1", videos=2, frames=10)
    src = [SourceConfig(name="base", manifest=str(manifest), weight=1.0)]
    dataset = ManifestVfiDataset(src)

    sampler = HierarchicalDistributedSampler(dataset, src, samples_per_epoch=12, rank=0, world_size=2, seed=5)
    epoch0 = list(sampler)
    sampler.advance(2)
    assert list(sampler) == epoch0[2:]

    state = sampler.state_dict()
    resumed = HierarchicalDistributedSampler(dataset, src, samples_per_epoch=12, rank=0, world_size=2, seed=5)
    resumed.load_state_dict(state)
    assert list(resumed) == epoch0[2:]

    resumed.set_epoch(0)
    assert list(resumed) == epoch0[2:]
    resumed.set_epoch(1)
    epoch1 = list(resumed)
    assert len(epoch1) == len(epoch0)
    assert epoch1 != epoch0


def test_hierarchical_sampler_source_share_matches_target_weights(tmp_path):
    easy = _build_source_manifest(tmp_path, "easy", "GameA", "base1", videos=3, frames=10)
    hard = _build_source_manifest(tmp_path, "hard", "GameB", "hard1", videos=3, frames=10)
    src = [
        SourceConfig(name="easy", manifest=str(easy), weight=0.75),
        SourceConfig(name="hard", manifest=str(hard), weight=0.25),
    ]
    dataset = ManifestVfiDataset(src)
    sampler = HierarchicalDistributedSampler(dataset, src, samples_per_epoch=4000, rank=0, world_size=1, seed=19)

    counts = Counter(dataset.clips[index].source for index in sampler)
    total = sum(counts.values())
    assert abs(counts["easy"] / total - 0.75) < 0.04
    assert abs(counts["hard"] / total - 0.25) < 0.04


def test_hierarchical_sampler_rejects_without_replacement_direct_api(tmp_path):
    manifest = _build_source_manifest(tmp_path, "base", "GameA", "base1", videos=1, frames=5)
    src = [SourceConfig(name="base", manifest=str(manifest), weight=1.0)]
    dataset = ManifestVfiDataset(src)

    try:
        HierarchicalDistributedSampler(dataset, src, samples_per_epoch=4, replacement=False)
    except ValueError as exc:
        assert "with-replacement" in str(exc)
    else:
        raise AssertionError("expected replacement=False to fail")


def test_distributed_eval_sampler_covers_each_index_once():
    rank_sequences = [list(DistributedEvalSampler(dataset_size=10, rank=rank, world_size=3)) for rank in range(3)]
    assert rank_sequences == [[0, 3, 6, 9], [1, 4, 7], [2, 5, 8]]
    flattened = sorted(index for seq in rank_sequences for index in seq)
    assert flattened == list(range(10))


def test_manifest_dataset_rejects_source_name_mismatch(tmp_path):
    manifest = _build_source_manifest(tmp_path, "scan_name", "GameA", "base1", videos=1, frames=4)
    try:
        ManifestVfiDataset([SourceConfig(name="configured", manifest=str(manifest), weight=1.0)])
    except ValueError as exc:
        message = str(exc)
        assert "configured" in message
        assert "scan_name" in message
    else:
        raise AssertionError("expected source name mismatch to raise")


def test_manifest_dataset_sample_error_policy_handles_missing_file_after_manifest(tmp_path):
    manifest = _build_source_manifest(tmp_path, "base", "GameA", "base1", videos=1, frames=4)
    src = [SourceConfig(name="base", manifest=str(manifest), weight=1.0)]
    strict = ManifestVfiDataset(src)
    missing_path = Path(strict.clips[0].paths[1])
    missing_path.unlink()

    try:
        strict[0]
    except RuntimeError as exc:
        assert "failed to load frame" in str(exc)
    else:
        raise AssertionError("expected strict dataset loading to raise")

    placeholder = ManifestVfiDataset(src, sample_error_policy="placeholder")
    item = placeholder[0]
    assert item["meta"]["had_load_error"] is True
    assert item["meta"]["load_errors"][0]["path"] == str(missing_path)
    assert torch.equal(item["frames"][1], torch.zeros_like(item["frames"][1]))


def test_manifest_source_overlap_policy_errors(tmp_path):
    scene = tmp_path / "data" / "GameA" / "base1"
    for frame in range(3):
        _write_frame(scene / f"clip_{frame:05d}.png")
    out = tmp_path / "manifest.json"
    try:
        build_manifest(
            [
                {"name": "a", "glob": str(scene)},
                {"name": "b", "glob": str(scene)},
            ],
            out,
            overlap_policy="error",
        )
    except ValueError as exc:
        assert "source glob overlap" in str(exc)
    else:
        raise AssertionError("expected source overlap to raise")


def test_split_overlap_policy_errors_on_shared_video(tmp_path):
    scene = tmp_path / "data" / "GameA" / "base1"
    for frame in range(4):
        _write_frame(scene / f"clip_{frame:05d}.png")
    train_manifest = tmp_path / "train.json"
    val_manifest = tmp_path / "val.json"
    build_manifest([{"name": "train", "glob": str(scene)}], train_manifest)
    build_manifest([{"name": "val", "glob": str(scene)}], val_manifest)
    train = [SourceConfig(name="train", manifest=str(train_manifest), weight=1.0)]
    val = [SourceConfig(name="val", manifest=str(val_manifest), weight=1.0)]
    try:
        validate_video_split_overlap(train, val, [], policy="error")
    except ValueError as exc:
        message = str(exc)
        assert "train/val share" in message
        assert "manifest=" in message
        assert "clips=" in message
        assert "sample=" in message
        assert "path=" in message
    else:
        raise AssertionError("expected train/val video overlap to raise")

    overlaps = validate_video_split_overlap(train, val, [], policy="warn")
    assert overlaps and overlaps[0].left == "train"
    assert overlaps[0].examples


def test_split_overlap_ignores_unconfigured_manifest_sources(tmp_path):
    train_scene = tmp_path / "data" / "GameA" / "train_scene"
    shared_scene = tmp_path / "data" / "GameA" / "shared_scene"
    for frame in range(4):
        _write_frame(train_scene / f"video0_{frame:05d}.png")
        _write_frame(shared_scene / f"video0_{frame:05d}.png")

    train_manifest = tmp_path / "mixed_train.json"
    val_manifest = tmp_path / "val.json"
    build_manifest(
        [
            {"name": "train", "glob": str(train_scene)},
            {"name": "ignored", "glob": str(shared_scene)},
        ],
        train_manifest,
    )
    build_manifest([{"name": "val", "glob": str(shared_scene)}], val_manifest)

    train = [SourceConfig(name="train", manifest=str(train_manifest), weight=1.0)]
    val = [SourceConfig(name="val", manifest=str(val_manifest), weight=1.0)]
    assert validate_video_split_overlap(train, val, [], policy="error") == []
    train_locations = collect_video_locations("train", train)
    assert sorted(train_locations) == ["GameA/train_scene/video0_"]


def test_split_overlap_rejects_source_name_mismatch(tmp_path):
    manifest = _build_source_manifest(tmp_path, "scan_name", "GameA", "base1", videos=1, frames=4)
    try:
        collect_video_locations("train", [SourceConfig(name="configured", manifest=str(manifest), weight=1.0)])
    except ValueError as exc:
        message = str(exc)
        assert "configured" in message
        assert "scan_name" in message
    else:
        raise AssertionError("expected split location collection to reject source mismatch")


def test_split_overlap_locations_are_video_level_aggregates(tmp_path):
    manifest = _build_source_manifest(tmp_path, "base", "GameA", "base1", videos=1, frames=7)
    locations = collect_video_locations("train", [SourceConfig(name="base", manifest=str(manifest), weight=1.0)])

    assert len(locations) == 1
    per_video = next(iter(locations.values()))
    assert len(per_video) == 1
    assert per_video[0]["clip_count"] == 5
    assert per_video[0]["sample_id"]
    assert per_video[0]["last_sample_id"]
    assert per_video[0]["path"].endswith("video0_00000.png")
