# AGENTS.md

## Project Overview
VFIPipeline is a PyTorch-native video frame interpolation training framework. V1 targets three-frame interpolation while keeping the data contract, selectors, manifests, samplers, runtime backends, losses, metrics, and visualizers extensible for future multi-frame tasks.

## Required Reading
Before making architecture or training-loop changes, read:
- `PLAN.md`: the canonical framework plan, current implementation status, open risks, next priorities, and the merged disposition of the historical PALN review notes.

`PALN.md` has been merged into `PLAN.md` and removed. Do not recreate it as a separate planning source.

## Before Every Change
Before editing code, configs, tests, or docs, use this file as the routing map:
1. Identify the change category in "Change Routing Map".
2. Open the listed owner files before editing.
3. Check the related config schema, preflight/runtime checks, and tests listed for that category.
4. Update docs when behavior, commands, contracts, or file locations change.
5. Run the validation commands appropriate to the touched area.

Do not start from a broad search-and-edit pass when this file points to the relevant subsystem. Use `rg` inside the routed files to refine details.

### Fast Routing Protocol
Use this short protocol at the start of each task:
1. Name the subsystem: config, manifest, dataset, transform, sampler, model, loss, preflight, trainer, checkpoint, eval, runtime, visualization, docs, or quickstart assets.
2. Read the owner files in "Change Routing Map" before opening secondary files.
3. Check whether the change affects selector syntax, batch schema, model output schema, config validation, DDP behavior, checkpoint state, or run artifacts.
4. Check whether the change needs an example config update, README/AGENTS update, or new test fixture.
5. Run the smallest targeted test first, then broader validation when the edit touches shared behavior.

Examples:
- Perceptual loss tuning starts from `vfipipeline/losses/basic.py`, then checks `vfipipeline/losses/build.py`, config validation, `tests/test_selectors_losses.py`, and README examples.
- New overlay mask support starts from `vfipipeline/data/transforms.py`, then checks typed mask config validation, `vfipipeline/data/dataset.py`, preflight mask checks, loss mask selectors, visualization, and tests.
- A new model return contract starts from `vfipipeline/models/adapters.py` and `vfipipeline/models/forward.py`, then checks preflight and example configs.
- A quickstart docs change starts from `README.html`, `samples/tiny_vfi`, `tools/generate_tiny_sample.py`, `configs/sample_manifest.yaml`, and `configs/sample_train.yaml`.

## Architecture Overview
VFIPipeline follows this execution path:
1. `vfipipeline.train` or `vfipipeline.evaluate` loads YAML through `vfipipeline/config/load.py`.
2. Config validation rejects invalid runtime, data, loss, selector, augmentation, optimizer, scheduler, checkpoint, and interval combinations before construction.
3. Entry validation checks configured manifest files, source-name matches, split overlap policy, and checkpoint loadability before run artifacts are created.
4. `vfipipeline/engine/run_dir.py` creates the run directory; `vfipipeline/engine/artifacts.py` writes startup reproducibility artifacts.
5. `Trainer` builds runtime backend, model, output adapter, losses, eval metrics, optimizer, scheduler, scaler, EMA, data loaders, sampler, checkpoint manager, metrics writer, and async visualizer.
6. Training always runs `run_preflight` before parameter updates. Preflight resolves selectors, normalizes model outputs, checks tensor semantics, computes all configured losses, and dry-runs eval metric selectors.
7. The training loop applies augmentation and model forward, computes losses with interval zero-anchor behavior, handles DDP no-sync for accumulation, clips gradients, steps optimizer/scheduler/scaler, updates EMA, writes metrics, and queues visuals.
8. Validation/test use deterministic full-coverage eval sampling, optional distributed record gathering, summary metrics, worst-video reports, fixed-sample visualization, and optional EMA weights.
9. Checkpoints save model, optimizer, scheduler, scaler, EMA, counters, sampler, RNG, config snapshot, runtime metadata, and checkpoint metadata with atomic writes.

### Layered Design
- Config layer: dataclass structured config plus YAML loading and CLI overrides. It rejects invalid combinations before runtime construction.
- Data layer: manifest-first indexing, manifest-backed datasets, typed masks, synchronized transforms, and deterministic samplers.
- Model layer: import-path model construction, selector-based model inputs, full-batch model inputs, and output adapters that normalize real model returns into semantic dictionaries.
- Loss layer: selector-driven losses, interval gating, zero-anchor behavior for DDP safety, OHEM, and ConvNeXt perceptual features with local weights only.
- Engine layer: preflight, train/val/test loops, optimizer/scheduler/EMA/freeze, gradient accumulation, checkpoint/resume, metrics, and run artifacts.
- Runtime layer: CPU, CUDA, and Ascend NPU backends with a shared interface for autocast, scaler, distributed backend, synchronization, memory stats, device seed, and device selection.
- Visualization/logging layer: rank-aware logs, JSONL/CSV metrics, lightweight curves, non-blocking async image writing, raw image outputs, and flow visualization.

### Runtime Flow
Training has two phases:
1. Entry phase: parse config and overrides, validate source manifests, reject split leakage, precheck checkpoint/resume paths, then create the run directory and reproducibility artifacts.
2. Engine phase: build backend/model/data/loss/optimizer, run preflight, then iterate dataloader steps. Optimizer steps may occur less often than dataloader steps when gradient accumulation is enabled.

Evaluation has the same entry safety checks, then builds deterministic val/test loaders and writes summary metrics. Standalone evaluation must never silently fall back to synthetic data when a requested source is missing or invalid.

## Data And Selector Contract
- Manifest clips are generated before training. Runtime training must not glob large datasets.
- Manifest v1 uses explicit `clips`; Compact Manifest v2 uses video-level records with lazy clip generation. Keep both formats loadable unless a deliberate migration plan updates tests and docs.
- For production-scale datasets, prefer `format: compact`, `scan.image_probe: first_per_video`, and `path_compression: auto`. Use `scan.image_probe: all` for exhaustive offline validation on smaller data, and document the reduced diagnostics when using `none`.
- `clip_offsets` describes relative frame positions. Three-frame VFI uses `[0, 1, 2]`; one-to-many and sliding-window configs may use longer offsets.
- `collate_batch` exposes both list-style `batch.frames` for model code and semantic dictionaries such as `batch.inputs.frames.f0` and `batch.targets.frames.f1` for selectors.
- Production model outputs should be nested dictionaries, for example `outputs.scale1.imgt_pred`.
- Loss/eval selectors must use semantic paths rooted at `batch` or `outputs`; model input selectors must be rooted at `batch`.
- Typed masks are `batch.masks.text_mask`, `sprite_mask`, `motion_union_mask`, and `region_weight`. Add new mask names only by extending schema, validation, dataset/transforms, tests, and docs together.

## Change Routing Map
| Change type | Start here | Also inspect | Required tests/docs |
| --- | --- | --- | --- |
| YAML schema or CLI override behavior | `vfipipeline/config/schema.py`, `vfipipeline/config/load.py` | `configs/*.yaml`, `tests/test_config_preflight.py` | Update README/AGENTS when user-facing fields change. |
| Manifest scanning, parser, diagnostics, reports | `vfipipeline/data/manifest.py` | `vfipipeline/data/dataset.py`, `vfipipeline/data/sampler.py`, `vfipipeline/data/splits.py`, `vfipipeline/engine/artifacts.py`, `tests/test_manifest_sampler.py` | Preserve v1/v2 compatibility, lazy compact clips, report-oriented diagnostics, and source-aware summaries. |
| Dataset sample contract or collate output | `vfipipeline/data/dataset.py` | `vfipipeline/data/transforms.py`, `vfipipeline/engine/preflight.py`, model forward configs | Add preflight/model-forward tests for new batch fields. |
| Augmentation, overlay, focus crop, flow transforms | `vfipipeline/data/transforms.py` | `tests/test_augmentations.py`, `tests/test_flow_transforms.py`, config validation | Verify frames, masks, flow vectors, metadata stay synchronized. |
| Source weighting or distributed sampling | `vfipipeline/data/sampler.py` | `vfipipeline/data/dataset.py`, `tests/test_manifest_sampler.py`, CPU DDP tests | Check rank sharding, source share, `set_epoch`, resume continuation. |
| Model construction or output adapters | `vfipipeline/models/build.py`, `vfipipeline/models/adapters.py`, `vfipipeline/models/forward.py` | `vfipipeline/engine/preflight.py`, `configs/examples/*.yaml` | Preserve semantic dict-of-dict production outputs. |
| Loss or eval metric behavior | `vfipipeline/losses/basic.py`, `vfipipeline/losses/build.py`, `vfipipeline/engine/eval_metrics.py` | `vfipipeline/config/load.py`, `tests/test_selectors_losses.py`, `tests/test_eval_metrics.py` | Add config validation for new args and selector semantics. |
| Preflight checks | `vfipipeline/engine/preflight.py` | selectors/loss/model adapter tests | Wrong selector, dtype, shape, scale, channel, and mask cases must fail before training. |
| Training loop, accumulation, clipping, EMA, non-finite skip | `vfipipeline/engine/trainer.py` | `vfipipeline/engine/optim.py`, `freeze.py`, `ema.py`, CPU DDP tests | Preserve dataloader-step/optimizer-step semantics. |
| Checkpoint/resume | `vfipipeline/engine/checkpoint.py`, `vfipipeline/engine/trainer.py`, `vfipipeline/engine/entry_validation.py` | `tests/test_checkpoint_resume.py`, `tests/test_train_cli.py` | Preserve atomic tmp cleanup, full resume diff, weights-only fresh state, RNG warning observability. |
| Train/eval CLI entry behavior | `vfipipeline/train.py`, `vfipipeline/evaluate.py` | `vfipipeline/engine/entry_validation.py`, `run_dir.py`, `artifacts.py` | Failure paths must occur before run artifacts when possible. |
| Runtime backend, device, DDP | `vfipipeline/runtime/backends.py`, `vfipipeline/engine/trainer.py` | `tests/test_runtime_backends.py`, `tests/test_ddp_entry.py`, `tests/test_cpu_ddp_smoke.py` | Real Linux CUDA/CANN validation required when hardware-dependent. |
| Metrics and summaries | `vfipipeline/engine/metrics.py`, `vfipipeline/engine/trainer.py` | `tests/test_metrics.py`, `tests/test_periodic_test_eval.py` | Keep load-error diagnostics out of worst-video quality rankings. |
| Visualization | `vfipipeline/visualization/async_writer.py`, `vfipipeline/engine/trainer.py` | `tests/test_visualization.py`, CPU DDP fixed-sample tests | Queue must remain non-blocking; rank0 writes gathered fixed samples. |
| Run artifacts and reproducibility | `vfipipeline/engine/artifacts.py`, `vfipipeline/engine/run_dir.py` | `tests/test_repro_artifacts.py`, `tests/test_ddp_entry.py` | Preserve step semantics, manifest summaries, worker/global batch fields. |
| Quickstart sample data/docs | `samples/tiny_vfi`, `tools/generate_tiny_sample.py`, `configs/sample_*.yaml`, `README.html` | `vfipipeline.data.manifest`, `vfipipeline.train` | Run sample manifest build and sample training. |

## Common Modification Playbooks
### Add A New Loss
1. Implement the loss module or function in `vfipipeline/losses/basic.py`.
2. Register it through the loss registry/build path.
3. Add structured config validation in `vfipipeline/config/load.py` when it has special selector, mask, target, dtype, or argument requirements.
4. Add selector/preflight coverage if the loss expects a new output or batch field.
5. Add tests in `tests/test_selectors_losses.py` or `tests/test_eval_metrics.py`.
6. Update `configs/train_vfi.yaml`, `README.html`, and this file if the loss is user-facing.

### Add A New Batch Field Or Mask
1. Extend the typed schema first; do not invent a new `batch.masks.*` selector only in transforms.
2. Update dataset collation in `vfipipeline/data/dataset.py`.
3. Update synchronized transforms in `vfipipeline/data/transforms.py`.
4. Update preflight channel/shape semantics in `vfipipeline/engine/preflight.py`.
5. Update loss/eval selector validation if the field can be supervised.
6. Add focused tests for dataset output, transform synchronization, preflight failure, and loss usage.

### Add Or Change A Model Adapter
1. Start in `vfipipeline/models/adapters.py`.
2. Preserve `StrictDictOutputAdapter` as the production-safe path.
3. Avoid selector semantics that depend on list positions.
4. Add preflight tests that prove configured selectors fail early when the model output is missing or malformed.
5. Add a minimal example config only when it documents a real supported contract.

### Change Training Loop Semantics
1. Start in `vfipipeline/engine/trainer.py`.
2. Check gradient accumulation boundaries, DDP `no_sync`, non-finite skipping, EMA update timing, checkpoint timing, validation/test timing, and optimizer-step counters.
3. Check whether full resume must persist a new state field.
4. Add or update checkpoint/resume tests if counters, scheduler state, sampler state, RNG, or EMA behavior changes.
5. Update run artifact documentation when step semantics or metrics names change.

### Change Quickstart Or Sample Assets
1. Keep local image references in `README.html` pointing to files under `samples/tiny_vfi`.
2. Regenerate sample images only through `tools/generate_tiny_sample.py`.
3. Ensure `configs/sample_manifest.yaml` and `configs/sample_train.yaml` still run from the repository root.
4. Run quickstart tests plus sample manifest build and sample training.

## Detailed File Map
### Entrypoints
- `vfipipeline/train.py`: training CLI, early manifest/split/checkpoint validation, run artifact creation, signal-triggered emergency checkpoint.
- `vfipipeline/evaluate.py`: standalone val/test evaluation CLI, early split source validation, split-overlap rejection, checkpoint precheck, summary output.
- `vfipipeline/build_manifest.py`: module wrapper for manifest CLI.
- `vfipipeline/__main__.py`: package entrypoint.

### Config
- `vfipipeline/config/schema.py`: dataclass structured config definitions.
- `vfipipeline/config/load.py`: YAML loading, CLI override parsing, dataclass conversion, cross-field validation.
- `configs/smoke.yaml`: synthetic no-image CPU smoke.
- `configs/sample_manifest.yaml`: local tiny PNG manifest build.
- `configs/sample_train.yaml`: local tiny PNG training/eval smoke.
- `configs/manifest.yaml`: production manifest template; edit source globs before use.
- `configs/train_vfi.yaml`: production-oriented training template.
- `configs/examples/one_to_many.yaml`: four-frame endpoint-to-two-intermediate example.
- `configs/examples/sliding_window.yaml`: five-frame sliding-window example.

### Data
- `vfipipeline/data/manifest.py`: v1/v2 manifest dataclasses, filename parser, directory scanning, compact path compression, image probe modes, diagnostics, report export, stable IDs, source-overlap detection.
- `vfipipeline/data/dataset.py`: manifest-backed dataset, lazy compact-video clip resolution, synthetic dataset, image loading, placeholder load-error policy, batch collation.
- `vfipipeline/data/transforms.py`: resize/crop/flip/color/affine/temporal reverse/overlay/focus-crop transforms and typed mask/flow synchronization.
- `vfipipeline/data/sampler.py`: deterministic synthetic sampler, compact-aware hierarchical distributed train sampler, full-coverage eval sampler.
- `vfipipeline/data/splits.py`: video-level train/val/test overlap diagnostics and policy enforcement.

### Model
- `vfipipeline/models/build.py`: import-path model construction.
- `vfipipeline/models/adapters.py`: `DefaultOutputAdapter` and `StrictDictOutputAdapter`.
- `vfipipeline/models/forward.py`: selector-based or full-batch model invocation.
- `vfipipeline/models/dummy.py`: dummy VFI, batch-dict, one-to-many, and sliding-window smoke models.

### Loss And Metrics
- `vfipipeline/losses/registry.py`: loss registry.
- `vfipipeline/losses/basic.py`: Charbonnier/L1/MSE/SSIM/edge/smoothness/flow/perceptual/OHEM implementations.
- `vfipipeline/losses/build.py`: selector-driven loss computer and interval zero-anchor behavior.
- `vfipipeline/engine/eval_metrics.py`: optional eval metric construction and preflight selector checks.
- `vfipipeline/engine/metrics.py`: PSNR/SSIM/Charbonnier summaries, distributed record gathering, percentiles, video/game macro metrics, worst-video grouping.

### Engine
- `vfipipeline/engine/trainer.py`: main training/eval loop, DDP setup, accumulation, non-finite skip, clipping, EMA eval context, load-error metrics, checkpoint calls, visualization submit.
- `vfipipeline/engine/preflight.py`: model/batch/loss/eval dry-run and semantic tensor validation.
- `vfipipeline/engine/checkpoint.py`: atomic checkpoint save/copy/metadata, resume load, config diff.
- `vfipipeline/engine/entry_validation.py`: CLI-safe source manifest and checkpoint prechecks.
- `vfipipeline/engine/optim.py`: optimizer, scheduler, warmup wrapper, parameter groups.
- `vfipipeline/engine/freeze.py`: freeze schedule matching and DDP-safe `grad_mask`.
- `vfipipeline/engine/ema.py`: EMA state and temporary eval weight swap.
- `vfipipeline/engine/artifacts.py`: run info, dependency versions, git snapshot, manifest summary, run summary.
- `vfipipeline/engine/run_dir.py`: deterministic DDP run dir and collision-safe single-process run dir creation.
- `vfipipeline/engine/device.py`: recursive batch-to-device transfer.

### Runtime, Logging, Visualization
- `vfipipeline/runtime/backends.py`: `RuntimeBackend`, CPU, CUDA, Ascend NPU backend behavior.
- `vfipipeline/utils/logging.py`: Rich terminal logging, plain file logs, JSONL/CSV metrics, lightweight curves.
- `vfipipeline/utils/selectors.py`: semantic selector resolution and tensor summaries.
- `vfipipeline/utils/seed.py`: Python/numpy/torch seed setup.
- `vfipipeline/visualization/async_writer.py`: bounded async image writer, grid/raw image saving, flow RGB conversion and normalization records.

### Tests
- `tests/test_config_preflight.py`: config and preflight failure paths.
- `tests/test_manifest_sampler.py`: manifest, split overlap, sampler, source summaries, placeholder behavior.
- `tests/test_model_*`: adapters, forward contracts, and manifest-backed multi-frame dummy training checks.
- `tests/test_selectors_losses.py`: selectors, loss semantics, OHEM, perceptual loss.
- `tests/test_optimizer_freeze.py`: optimizer groups, freeze schedules, EMA eval.
- `tests/test_checkpoint_resume.py`: exact resume, metadata, weights-only, atomic tmp cleanup, RNG warning observability.
- `tests/test_periodic_test_eval.py`: periodic test eval and standalone eval CLI safety.
- `tests/test_quickstart_assets.py`: README.html local image references, tiny sample manifest integrity, sample train CLI, and standalone eval CLI quickstart coverage.
- `tests/test_cpu_ddp_smoke.py`: local two-process CPU DDP coverage.
- `tests/test_visualization.py`: async/raw/flow visualization behavior.

## Working Rules
- Do not use `print` in training/runtime code; use logging utilities.
- Do not rescan large datasets during training startup; build manifests first.
- Preserve Compact Manifest v2 behavior: source/video-level storage, stable sample IDs generated from source/video/frame IDs, optional path-template compression, explicit fallback paths for irregular names, and lazy clip resolution in dataset/sampler/split checks. v1 explicit `clips` manifests must remain readable for compatibility and tiny fixtures.
- Preserve manifest scan option semantics: `format` is `clips` or `compact`; `scan.image_probe=all` probes every candidate image, `first_per_video` probes one image per parsed video and records the reduced diagnostic scope, and `none` skips image probing with limited resolution/corrupt-image diagnostics. `scan.workers` is an offline manifest-build setting, not a dataloader worker setting.
- Keep directory semantics clear in docs and tests: `samples/` is committed quickstart/test fixture data; root `/manifests/` is local/production output and ignored by git; `configs/*manifest*.yaml` files are builder configs, not manifest outputs.
- Preserve train/eval CLI path safety: config/override/source/checkpoint entry errors should exit with concise stderr instead of Python tracebacks; configured source manifest files must exist, be loadable, and contain the configured source name; train and standalone eval split-overlap errors must fail before run artifacts when `data.split_overlap_policy=error`; requested checkpoint/resume files must exist, load successfully through the lightweight meta-device precheck, contain a `model` state, and for full resume pass saved-config diff validation before creating run artifacts. `trainer.weights_only=true` intentionally skips config diff validation.
- Keep manifest diagnostics report-oriented: preserve source validation, empty-directory warnings, filtered-clip examples, file-level parse/duplicate/corrupt examples, high filtered-ratio warnings, and source-level triage fields when changing manifest code. Run artifact `manifest_summary.json` must keep `clip_count` and `overlap_count` scoped to the configured source while retaining full-manifest context fields such as `manifest_clip_count` and `manifest_overlap_count`.
- Preserve manifest filename parser semantics: the default parser reads the trailing numeric field, global manifest parser config may be overridden by `sources[*].parser`, regex parsers must use named groups, and invalid parser config must fail before scanning or writing output.
- Preserve split-overlap diagnostics as video-level aggregates with `clip_count`, sample, and path examples; only count clips whose manifest `clip.source` matches the configured `SourceConfig.name`, and do not expand diagnostics back to one record per clip.
- Preserve `clip_offsets` semantics in manifest code: offsets are relative frame positions, must start at 0, must be strictly increasing, and must be recorded in generated manifests.
- Do not use list indices for model output selectors. Use semantic paths such as `outputs.scale1.imgt_pred`.
- For multi-frame batch contracts, prefer semantic frame selectors such as `batch.targets.frames.f1` instead of list/tuple indexing.
- Preserve selector syntax validation: no empty tokens, no numeric path tokens, loss/eval roots are `batch` or `outputs`, and model forward selectors resolve only from `batch`.
- Preserve loss metric-key safety: loss names are unique, non-empty, slash-free, and must not use the reserved `total` key.
- Preserve loss semantic config validation: known built-in loss types only unless registry/schema support is deliberately extended; supervised image/perceptual losses require targets; `flow_epe` requires `flow_gt`; `smoothness` must not silently ignore target, mask, or OHEM options.
- Preserve perceptual loss aliases: `perceptual`, `convnext_perceptual`, and `lpips_style` all map to the local-weight ConvNeXt perceptual implementation and must share no-download validation plus early config checks for backend, model name, `out_indices`, `feature_weights`, `max_side`, `weight_path`, match ratio, and common torchvision/timm checkpoint prefix layouts.
- Prefer `StrictDictOutputAdapter` for production training configs; keep `DefaultOutputAdapter` for smoke tests and prototypes.
- Preserve configurable model forward contracts: `selectors` resolves configured batch selectors into args/kwargs, and `batch` passes the full batch for multi-frame models.
- Do not introduce new `batch.masks.*` selector names without extending the typed mask schema and config validation.
- All training must run preflight before parameter updates.
- Preserve preflight semantic checks for configured image/flow/mask selectors, including channel expectations and numeric `outputs.scaleN.*` spatial scale checks.
- Preserve batch-size terminology: `dataloader_global_batch` is per loader step, `optimizer_global_batch` includes gradient accumulation, and throughput should use global sample counts.
- Preserve run artifact step semantics: `run_info.json` and `run_summary.json` must explain that trainer intervals use dataloader-step units, `optimizer_step` counts accumulated optimizer updates, and `global_step` is a compatibility alias.
- Preserve runtime-boundary config validation: modulo intervals and visual intervals are positive, disabled periodic features use explicit zero-capable fields, dataloader worker/prefetch settings are valid, persistent workers require workers, boolean flags must be real booleans, and augmentation crop/color modes, resize/crop sizes, probabilities, affine ranges/fill values, and focus-crop ranges must fail early when invalid.
- Preserve CLI override semantics: overrides are `key=value`, empty path tokens are invalid, nested dicts use dot paths, list entries require non-negative numeric indices such as `losses.0.weight`, and attempts to descend into scalar values must fail as config errors.
- Preserve overlay config validation: text/sprite toggles are booleans, words and asset path lists contain non-empty strings, colors are RGB/RGBA channel lists, sizes/scales are positive, motion radius is non-negative, and region weight is finite and non-negative.
- Preserve fixed-sample visualization config validation: `logging.fixed_val_sample_ids` entries must be unique non-empty strings without leading or trailing whitespace.
- Preserve gradient accumulation boundaries: final partial accumulation must flush with an optimizer step, and validation/checkpoint/test intervals must align with `gradient_accumulation_steps` so checkpoints are not written during partial accumulation.
- Preserve DDP launch validation: `runtime.ddp=true` must require torchrun-style distributed environment variables and `WORLD_SIZE > 1`; single-process runs should keep DDP disabled.
- Interval losses must remain DDP-safe through zero-anchor behavior or explicit config rejection.
- Preserve freeze strategy semantics: `auto` resolves to single-process `requires_grad` switching and distributed `grad_mask`; DDP must not dynamically change `requires_grad`.
- Preserve trainer debug/clipping semantics: `trainer.detect_anomaly` must wrap the training forward/loss/backward path, and `trainer.gradient_clip.type` supports `norm`, `value`, or `none`.
- Preserve DDP-safe non-finite skipping: `trainer.skip_non_finite` must aggregate finite flags across all ranks before any rank decides to skip backward, and skipped steps must remain visible through `train/non_finite_skip` metrics.
- Preserve scheduler warmup semantics: when `scheduler.warmup_steps > 0`, the first optimizer update must already use the first warmup LR, not the full base LR.
- Preserve scheduler config validation: `scheduler.type=none` has empty args, `cosine` requires positive `T_max`, `step` requires positive `step_size`, and `last_epoch` must come only from checkpoint resume state.
- Preserve full-image OHEM as the default, and use explicit `ohem.scope: mask` for region-only typed-mask top-k behavior.
- Keep source weights semantically defined as target sampling shares unless the config schema is deliberately extended.
- Preserve v1 train sampling semantics: `data.sample_with_replacement` is explicit, defaults to `true`, `false` must fail during config validation, and run artifacts must record both source weight semantics and replacement mode.
- Preserve checkpoint monitor semantics: validation checkpoints update `best.ckpt` from `checkpoint.monitor`, supporting `val/metric_name` or bare summary metric names, not a hard-coded metric.
- Preserve checkpoint resume separation: full resume restores optimizer/scheduler/scaler/EMA, counters, sampler, RNG, early saved-config diff validation, and checkpoint metadata; RNG capture/restore failures must be logged as warnings because exact resume is no longer guaranteed. `trainer.weights_only=true` must load only model weights, skip config diff validation, and start fresh training state.
- Preserve checkpoint atomic-write hygiene: failed checkpoint payload/copy/metadata writes must clean their `.tmp` file and leave the final target untouched.
- Preserve standalone eval safety: `vfipipeline.evaluate` must reject empty requested split sources, missing/unloadable/mismatched source manifests, split overlap under `data.split_overlap_policy=error`, and missing/unloadable checkpoint files before creating run artifacts or falling back to synthetic data.
- Preserve evaluation summary coverage counts: summaries must include `record_count`, `video_count`, and `game_count` without adding those fields to worst-video quality rankings.
- Preserve source config validation: source names are unique per split, manifests are non-empty, weights are finite and non-negative, and train weights must sum positive.
- Keep train/val/test split checks video-level, not frame-level only.
- Keep `data.sample_error_policy` defaulting to `error`; use `placeholder` only as an explicit recovery mode and preserve load-error metadata.
- Preserve load-error observability: placeholder samples must remain visible through train/eval metrics, not only hidden in per-sample metadata.
- Preserve placeholder safety-valve semantics: optional `data.max_train_load_error_sample_ratio` and `data.max_eval_load_error_sample_ratio` are sample-level ratios in `[0, 1]` and default to disabled. Training checks and rank0 train load-error metrics must use all-rank aggregated counts before updates; evaluation checks must run after distributed record aggregation.
- Keep load-error monitoring fields out of worst-video quality rankings; they should remain aggregate diagnostics, not model-quality metrics.
- Preserve temporal-reverse flow semantics: negate flow vectors, swap recognized directional key pairs, and keep transform metadata for the key map.
- Preserve affine flow semantics: apply the same full-frame affine to frames, typed masks, and flow tensors, then transform flow vectors by the affine linear matrix.
- Do not touch unrelated files unless the task requires it.
- Keep run artifacts under `runs/`; they are ignored by git.
- Preserve run directory semantics: explicit `VFIPIPELINE_RUN_DIR` is exact, DDP ranks must resolve to the same shared directory, and single-process run creation should avoid existing directory collisions with atomic directory creation.
- Preserve runtime validation: allowed devices are `auto`, `cpu`, `cuda`, `npu`, and `ascend`; allowed AMP dtypes are `fp32`, `fp16`, and `bf16`. Backends must reject invalid AMP dtype even when constructed outside config loading.

## Common Commands
```bash
python -m pytest
python -m compileall -q vfipipeline
python -m vfipipeline.train --config configs/smoke.yaml
python tools/generate_tiny_sample.py
python -m vfipipeline.build_manifest --config configs/sample_manifest.yaml
python -m vfipipeline.train --config configs/sample_train.yaml
```

## Code Map
- `vfipipeline/config`: dataclass structured config and YAML loading.
- `vfipipeline/runtime`: CUDA, Ascend NPU, and CPU backend abstraction.
- `vfipipeline/data`: manifest builder, dataset, transforms, hierarchical sampler.
- `vfipipeline/models`: model construction and output adapters.
- `vfipipeline/losses`: registry losses, selectors, OHEM, interval zero-anchor handling.
- `vfipipeline/engine`: preflight, trainer, optimizer, EMA, checkpoint, metrics.
- `vfipipeline/visualization`: async visualization writer.
- `tests`: smoke and high-risk behavior tests.
- `README.html`: guided browser-style quickstart with local sample images.
- `tools/generate_tiny_sample.py`: regenerates the tiny local PNG sample.
- `samples/tiny_vfi`: tiny train/val/test PNG clips for workflow checks.

## Validation Expectations
For normal changes, run:
1. `python -m pytest`
2. `python -m compileall -q vfipipeline`
3. `python -m vfipipeline.train --config configs/smoke.yaml`
4. For quickstart/docs changes, also run `python tools/generate_tiny_sample.py`, `python -m vfipipeline.build_manifest --config configs/sample_manifest.yaml`, and `python -m vfipipeline.train --config configs/sample_train.yaml`

When local CUDA is available, also run:
1. `python -m vfipipeline.train --config configs/smoke.yaml runtime.device=cuda runtime.amp_dtype=fp32 logging.run_name=smoke_cuda`
2. `python -m vfipipeline.train --config configs/smoke.yaml runtime.device=cuda runtime.amp_dtype=fp16 logging.run_name=smoke_cuda_fp16 trainer.max_steps=2`
3. `python -m vfipipeline.train --config configs/smoke.yaml runtime.device=cuda runtime.amp_dtype=bf16 logging.run_name=smoke_cuda_bf16 trainer.max_steps=2`
4. `python -m vfipipeline.train --config configs/sample_train.yaml runtime.device=cuda runtime.amp_dtype=fp32 logging.run_name=tiny_sample_cuda`

For distributed/runtime changes, also validate on Linux CUDA DDP and Linux CANN/NPU when hardware is available.

## Current Risk Areas
- Distributed validation/test aggregation and full-coverage eval sampling have local two-process CPU DDP coverage for uneven rank lengths and rank0 artifact writing, but are not yet validated under real multi-card Linux `torchrun`.
- Local two-process CPU DDP trainer smoke is covered through `torch.multiprocessing.spawn`; elastic `torchrun` is blocked on this Windows PyTorch build by TCPStore/libuv support.
- Current Windows workstation evidence includes RTX 4090 single-card CUDA FP32/FP16/BF16 smoke, single-card CUDA tiny PNG train/val/test, and standalone CUDA test eval. This remains single-process evidence only.
- Freeze/unfreeze schedules use DDP-safe `grad_mask` under distributed training, but real Linux multi-card CUDA/CANN validation is still pending.
- Run reproducibility artifacts are implemented but not yet validated on large real manifests or multi-rank runs.
- Metrics CSV, final/latest curve generation, flow/raw visualization, fixed flow normalization, and DDP-gathered fixed-sample eval visualization are implemented; real Linux multi-card visualization validation is still pending.
- `runtime.static_graph=True` checks loss interval combinations over a bounded LCM period and rejects oversized combinations.
- One-to-many and sliding-window contracts have example configs and preflight tests, but real multi-frame manifests and production model adapters still need dataset-level validation.
- Linux 8-card CUDA and 8-card CANN paths are not yet validated.
- `torch_npu` is not installed on the current workstation, so Ascend/CANN validation cannot be performed here.
- Real overlay asset quality, font availability, and domain-match still need dataset-level validation.
- ConvNeXt/ConvNeXtV2 perceptual loss and eval metrics require local weights for real training/evaluation quality; loaders enforce `min_weight_match_ratio` and local tests cover common torchvision `features.` plus timm `model.` prefix layouts, but full project checkpoint assets and quality still need target-dataset validation. No network downloads are performed during training or evaluation.
