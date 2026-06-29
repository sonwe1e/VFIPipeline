from __future__ import annotations

import argparse
import json
import os

import yaml

from vfipipeline.config import load_config
from vfipipeline.data import validate_video_split_overlap
from vfipipeline.engine.artifacts import write_startup_artifacts
from vfipipeline.engine.entry_validation import validate_checkpoint_file, validate_source_manifest_files
from vfipipeline.engine.run_dir import create_run_dir
from vfipipeline.engine.trainer import Trainer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    try:
        cfg = load_config(args.config, args.overrides)
        sources = cfg.data.test_sources if args.split == "test" else cfg.data.val_sources
        if not sources:
            raise ValueError(f"data.{args.split}_sources is empty")
        validate_source_manifest_files(sources, f"data.{args.split}_sources")
        if cfg.data.split_overlap_policy == "error":
            validate_video_split_overlap(
                cfg.data.train_sources,
                cfg.data.val_sources,
                cfg.data.test_sources,
                policy="error",
            )
        validate_checkpoint_file(args.checkpoint, check_loadable=True)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    cfg.trainer.resume = args.checkpoint
    cfg.trainer.weights_only = True
    cfg.logging.run_name = f"eval_{args.split}"
    run_dir = create_run_dir(cfg)
    if int(os.environ.get("RANK", "0")) == 0:
        with (run_dir / "resolved_config.yaml").open("w", encoding="utf-8") as f:
            yaml.safe_dump(cfg.to_dict(), f, sort_keys=False, allow_unicode=True)
        write_startup_artifacts(run_dir, cfg, mode=f"eval_{args.split}", config_path=args.config, overrides=args.overrides)

    trainer = Trainer(cfg, run_dir)
    try:
        loader, _ = trainer._build_loader(train=False, split=args.split)
        trainer.checkpoints.load(
            args.checkpoint,
            trainer.model,
            optimizer=None,
            scheduler=None,
            scaler=None,
            ema=None,
            weights_only=True,
            map_location=trainer.backend.device,
        )
        summary = trainer.evaluate(args.split, loader)
        if trainer.state.rank == 0:
            (run_dir / f"{args.split}_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    finally:
        trainer.close()


if __name__ == "__main__":
    main()
