from __future__ import annotations

from pathlib import Path
from typing import Iterable, Any

import torch

from vfipipeline.data.manifest import load_manifest, manifest_source_names
from vfipipeline.engine.checkpoint import diff_configs


def validate_checkpoint_file(
    path: str | Path | None,
    context: str = "checkpoint",
    check_loadable: bool = False,
    current_config: dict[str, Any] | None = None,
) -> None:
    if not path:
        return
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise ValueError(f"{context} does not exist: {checkpoint_path}")
    if not check_loadable and current_config is None:
        return
    try:
        payload = torch.load(checkpoint_path, map_location="meta", weights_only=False)
    except Exception as exc:
        raise ValueError(
            f"{context} cannot be loaded: {checkpoint_path}: {type(exc).__name__}: {exc}"
        ) from exc
    if not isinstance(payload, dict) or "model" not in payload:
        raise ValueError(f"{context} is not a VFIPipeline checkpoint: missing 'model' state: {checkpoint_path}")
    if current_config is None:
        return
    state = payload.get("state")
    saved_config = state.get("config") if isinstance(state, dict) else None
    if not saved_config:
        return
    diffs = diff_configs(saved_config, current_config)
    if diffs:
        preview = "\n".join(diffs[:20])
        raise ValueError(f"{context} config differs from current config:\n{preview}")


def validate_source_manifest_files(sources: Iterable[Any], context: str) -> None:
    for source in sources:
        manifest_path = Path(source.manifest)
        if not manifest_path.is_file():
            raise ValueError(f"{context} source {source.name!r} manifest does not exist: {manifest_path}")
        try:
            manifest = load_manifest(manifest_path)
        except Exception as exc:
            raise ValueError(
                f"{context} source {source.name!r} manifest cannot be loaded: {manifest_path}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        manifest_sources = manifest_source_names(manifest)
        if source.name not in manifest_sources:
            raise ValueError(
                f"{context} source {source.name!r} has no clips in manifest {manifest_path}; "
                f"available manifest sources: {manifest_sources}"
            )
