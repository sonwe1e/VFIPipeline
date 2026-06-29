from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import yaml

from tools.generate_tiny_sample import main as generate_tiny_sample
from vfipipeline.config import load_config
from vfipipeline.data.manifest import build_manifest, build_manifest_report


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_readme_html_references_existing_local_images():
    html = (REPO_ROOT / "README.html").read_text(encoding="utf-8")
    image_refs = re.findall(r'<img src="([^"]+)"', html)

    assert image_refs
    assert all((REPO_ROOT / ref).exists() for ref in image_refs)


def test_docs_use_sample_manifest_for_runnable_commands():
    sample_command = "python -m vfipipeline.build_manifest --config configs/sample_manifest.yaml"
    template_command = "python -m vfipipeline.build_manifest --config configs/manifest.yaml"

    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    agents = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")

    assert sample_command in readme
    assert sample_command in agents
    assert template_command not in readme
    assert template_command not in agents


def test_readme_html_explains_real_data_model_and_manifest_semantics():
    html = (REPO_ROOT / "README.html").read_text(encoding="utf-8")

    expected_snippets = [
        "tools/generate_tiny_sample.py</code> 只生成样例图片",
        "configs/sample_manifest.yaml</code> 是 manifest 构建配置",
        "configs/sample_train.yaml</code> 是手写的训练配置",
        "samples/tiny_vfi/manifests/",
        "根目录下的真实数据 manifest 输出目录",
        "configs/*manifest*.yaml",
        "format: compact",
        "scan.image_probe",
        "first_per_video",
        "path_compression: auto",
        "Compact Manifest v2",
        "python -m vfipipeline.build_manifest --config configs/my_game_manifest.yaml",
        "python -m vfipipeline.train --config configs/my_game_train.yaml",
        "StrictDictOutputAdapter",
        "outputs.scale1.imgt_pred",
    ]
    for snippet in expected_snippets:
        assert snippet in html


def test_tiny_sample_generator_and_manifest_config_are_usable(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    generate_tiny_sample()

    config = yaml.safe_load((REPO_ROOT / "configs/sample_manifest.yaml").read_text(encoding="utf-8"))
    manifest = build_manifest(
        config["sources"],
        config["output"],
        clip_offsets=config["clip_offsets"],
        overlap_policy=config["overlap_policy"],
    )
    report = build_manifest_report(
        manifest,
        filtered_ratio_warn=config["report"]["filtered_ratio_warn"],
        max_examples=config["report"]["max_examples"],
    )

    assert Path(config["output"]).exists()
    assert manifest.clip_offsets == [0, 1, 2]
    assert {stat.source for stat in manifest.stats} == {"tiny_train", "tiny_val", "tiny_test"}
    assert {clip.source for clip in manifest.clips} == {"tiny_train", "tiny_val", "tiny_test"}
    assert len(manifest.clips) == 9
    assert all(len(clip.paths) == 3 for clip in manifest.clips)
    assert report["totals"]["clip_count"] == 9
    assert report["totals"]["corrupt_images"] == 0


def test_tiny_sample_quickstart_train_and_standalone_eval_cli(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    generate_tiny_sample()

    manifest_config = yaml.safe_load((REPO_ROOT / "configs/sample_manifest.yaml").read_text(encoding="utf-8"))
    build_manifest(
        manifest_config["sources"],
        manifest_config["output"],
        clip_offsets=manifest_config["clip_offsets"],
        overlap_policy=manifest_config["overlap_policy"],
    )

    cfg = load_config(REPO_ROOT / "configs/sample_train.yaml")
    cfg.logging.run_root = str(tmp_path / "runs")
    for sources in (cfg.data.train_sources, cfg.data.val_sources, cfg.data.test_sources):
        for source in sources:
            source.manifest = str(tmp_path / source.manifest)
    config_path = tmp_path / "sample_train.yaml"
    config_path.write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False), encoding="utf-8")

    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    train = subprocess.run(
        [sys.executable, "-m", "vfipipeline.train", "--config", str(config_path)],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert train.returncode == 0, train.stderr

    run_dirs = sorted((tmp_path / "runs").glob("*_tiny_sample"))
    assert len(run_dirs) == 1
    checkpoint = run_dirs[0] / "checkpoints" / "final.ckpt"
    assert checkpoint.exists()

    evaluate = subprocess.run(
        [
            sys.executable,
            "-m",
            "vfipipeline.evaluate",
            "--config",
            str(config_path),
            "--checkpoint",
            str(checkpoint),
            "--split",
            "test",
        ],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert evaluate.returncode == 0, evaluate.stderr

    eval_dirs = sorted((tmp_path / "runs").glob("*_eval_test"))
    assert len(eval_dirs) == 1
    summary = json.loads((eval_dirs[0] / "test_summary.json").read_text(encoding="utf-8"))
    assert summary["record_count"] == 3
    assert summary["video_count"] == 1
    assert summary["game_count"] == 1
    metrics = (eval_dirs[0] / "metrics.jsonl").read_text(encoding="utf-8")
    assert "test/psnr_frame" in metrics
