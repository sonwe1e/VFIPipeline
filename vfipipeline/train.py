from __future__ import annotations

import argparse
import os
import signal

import yaml

from vfipipeline.config import load_config
from vfipipeline.data import validate_video_split_overlap
from vfipipeline.engine.artifacts import write_startup_artifacts
from vfipipeline.engine.entry_validation import validate_checkpoint_file, validate_source_manifest_files
from vfipipeline.engine.run_dir import create_run_dir
from vfipipeline.engine.trainer import Trainer


def save_emergency_checkpoint(trainer: Trainer, signum: int) -> None:
    trainer.logger.error("received signal %s; attempting emergency checkpoint", signum)
    if trainer.state.rank == 0:
        trainer.checkpoints.save(
            "emergency.ckpt",
            trainer.model,
            trainer.optimizer,
            trainer.scheduler,
            trainer.scaler,
            trainer.ema,
            trainer._state_dict(),
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    try:
        cfg = load_config(args.config, args.overrides)
        validate_source_manifest_files(cfg.data.train_sources, "data.train_sources")
        validate_source_manifest_files(cfg.data.val_sources, "data.val_sources")
        validate_source_manifest_files(cfg.data.test_sources, "data.test_sources")
        if cfg.data.split_overlap_policy == "error":
            validate_video_split_overlap(
                cfg.data.train_sources,
                cfg.data.val_sources,
                cfg.data.test_sources,
                policy="error",
            )
        validate_checkpoint_file(
            cfg.trainer.resume,
            "trainer.resume checkpoint",
            check_loadable=True,
            current_config=None if cfg.trainer.weights_only else cfg.to_dict(),
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    rank = int(os.environ.get("RANK", "0"))
    run_dir = create_run_dir(cfg)
    if rank == 0:
        with (run_dir / "resolved_config.yaml").open("w", encoding="utf-8") as f:
            yaml.safe_dump(cfg.to_dict(), f, sort_keys=False, allow_unicode=True)
        write_startup_artifacts(run_dir, cfg, mode="train", config_path=args.config, overrides=args.overrides)

    trainer = Trainer(cfg, run_dir)

    def _handle_signal(signum, frame):  # type: ignore[no-untyped-def]
        del frame
        save_emergency_checkpoint(trainer, int(signum))
        trainer.close()
        raise SystemExit(128 + int(signum))

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, _handle_signal)

    try:
        trainer.fit()
    finally:
        trainer.close()


if __name__ == "__main__":
    main()
