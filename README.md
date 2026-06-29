# VFIPipeline

PyTorch-native training framework for video frame interpolation experiments.

The first implementation focuses on three-frame interpolation while keeping
selectors, manifests, samplers, runtime backends, and losses extensible for
multi-frame tasks.

`PLAN.md` is the canonical project plan. The historical `PALN.md` review notes
have been merged into `PLAN.md` and removed.

For a guided browser-style quickstart, open `README.html`. It includes the
local tiny image sample, the exact commands to generate a manifest, and a short
training/evaluation walkthrough.

## Quick Smoke Test

```bash
python -m vfipipeline.train --config configs/smoke.yaml
```

This runs preflight before the first optimizer step and exercises synthetic
data, losses, checkpointing, metrics, and async visualization.

If the workstation has CUDA, run a single-card smoke as well:

```bash
python -m vfipipeline.train --config configs/smoke.yaml runtime.device=cuda runtime.amp_dtype=fp32 logging.run_name=smoke_cuda
python -m vfipipeline.train --config configs/smoke.yaml runtime.device=cuda runtime.amp_dtype=fp16 logging.run_name=smoke_cuda_fp16 trainer.max_steps=2
python -m vfipipeline.train --config configs/smoke.yaml runtime.device=cuda runtime.amp_dtype=bf16 logging.run_name=smoke_cuda_bf16 trainer.max_steps=2
```

## Local Tiny Image Quickstart

The repository includes a tiny generated PNG dataset under
`samples/tiny_vfi/`. It is only for validating the workflow on a local machine,
not for measuring model quality.

```bash
python tools/generate_tiny_sample.py
python -m vfipipeline.build_manifest --config configs/sample_manifest.yaml
python -m vfipipeline.train --config configs/sample_train.yaml
```

The sample train config runs preflight, a few optimizer steps, validation, final
test evaluation, metrics, visualization, and checkpoint writing. After it
finishes, inspect the newest `runs/*_tiny_sample/` directory.

CUDA single-card tiny-sample training can be checked with:

```bash
python -m vfipipeline.train --config configs/sample_train.yaml runtime.device=cuda runtime.amp_dtype=fp32 logging.run_name=tiny_sample_cuda
```

To run standalone test evaluation after training:

```powershell
$run = Get-ChildItem runs -Directory | Where-Object Name -Like "*_tiny_sample" | Sort-Object LastWriteTime | Select-Object -Last 1
python -m vfipipeline.evaluate --config configs/sample_train.yaml --checkpoint "$($run.FullName)\checkpoints\final.ckpt" --split test
```

## CLI Overrides

Training and evaluation commands accept OmegaConf-style `key=value` overrides
after `--config`. They are useful for quick local experiments without editing a
YAML file:

```bash
python -m vfipipeline.train --config configs/smoke.yaml trainer.max_steps=4 model.args.hidden=12 losses.0.weight=0.25
```

Nested dictionaries use dot paths, and list entries use non-negative numeric
indices such as `losses.0.weight`. Invalid paths fail during config loading with
a clear `ValueError`; examples include empty path tokens, list overrides without
an index, out-of-range list indices, and attempts to descend into scalar fields
such as `trainer.max_steps.foo=1`.

## Manifest Build

```bash
python -m vfipipeline.build_manifest --config configs/sample_manifest.yaml
```

The trainer expects manifest files instead of rescanning large datasets on
every run. The command above is the runnable local sample path. For your own
data, copy or edit `configs/manifest.yaml` and replace its `sources[*].glob`
with real dataset directories before running it; the template path
`data/A/base*` is intentionally illustrative.

Manifest building records matched directories, image counts, parse failures,
duplicate frames, missing frames, corrupt images, resolution changes, filtered
clips, detailed filtered-clip path/frame/reason records, valid clips, and
source glob overlaps. `summarize_manifest` keeps logs compact by returning
counts plus capped filtered-clip examples. Source weights are interpreted as
target sampling shares by the hierarchical sampler.

Manifest builds can also write a triage report:

```yaml
report:
  output: manifests/train_game_a_base.report.json
  filtered_ratio_warn: 0.25
  max_examples: 20
```

The report contains run-level totals, per-source filtered ratios, high
filtered-ratio warnings, top problem directories, and capped filtered-clip
examples for quick dataset cleanup.

Example source config:

```yaml
data:
  train_sources:
    - name: game_a_base
      manifest: manifests/train_game_a_base.json
      weight: 0.7
    - name: game_b_hard
      manifest: manifests/train_game_b_hard.json
      weight: 0.3
  val_sources:
    - name: val
      manifest: manifests/val.json
      weight: 1.0
  test_sources:
    - name: test
      manifest: manifests/test.json
      weight: 1.0
  split_overlap_policy: error
```

Train/val/test split checks happen at video level and report source, manifest,
`clip_count`, sample, and path examples when overlap is detected. Locations are
aggregated by split/source/manifest/video instead of stored once per clip, so
large videos remain cheap to diagnose at startup. If a manifest contains
multiple sources, split checks only count clips from the configured
`SourceConfig.name`, matching the dataset loader.
Each `SourceConfig.name` must match a source name recorded in its manifest; the
dataset loader validates this before sampler construction and only loads clips
from that configured source.
Within each split, source names must be unique. Source weights must be finite
and non-negative; train source weights must sum to a positive value. For
training, weights mean target sampling shares for the hierarchical sampler.
`data.sample_with_replacement` is explicit and defaults to `true`; v1 rejects
`false` during config validation because no-replacement hierarchical sampling
is not implemented yet. Run artifacts record both `source_weight_semantics` and
`train_sampling_replacement`.
Train and standalone eval CLIs check configured manifest files exist, can be
loaded, and contain the configured source name before creating run directories
or startup artifacts. Both CLIs reject `split_overlap_policy: error` overlaps
before creating run artifacts, so typoed, corrupt, source-mismatched, or
overlapping manifest paths fail cleanly.

Manifest source definitions are validated before scanning: source names must be
non-empty and unique, and each `glob` must be non-empty. Manifest reports include
empty-directory warnings plus capped file-level examples for parse failures,
duplicate frame ids, and corrupt images, so a large scan can be triaged without
manually walking the whole tree. Report options such as `filtered_ratio_warn`
and `max_examples` are range-checked before output is written.

The default filename parser reads the trailing numeric field as the frame id and
uses the preceding stem text as the local video id. If a dataset needs a custom
filename rule, configure a regex with named groups. Parser config is validated
before scanning, and each source may override the global parser when different
games or scenes use different naming conventions:

```yaml
parser:
  regex:
  frame_group: frame
  video_group: video

sources:
  - name: game_a_base
    glob: data/GameA/base*
  - name: game_b_custom
    glob: data/GameB/custom*
    parser:
      regex: '(?P<video>.+)_frame(?P<frame>\d+)'
      frame_group: frame
      video_group: video
```

If the regex only captures a frame number, set `video_group: null`; the parser
will use the containing directory name as the local video id. Unknown parser
keys, invalid regexes, missing named groups, and non-string group names fail
early before any manifest output is written.

Manifest configs also accept `clip_offsets`. This value is saved into the
manifest and controls the number/order of frames in each clip. Offsets must be
strictly increasing, unique, non-negative, and start at 0:

```yaml
output: manifests/train_game_a_base.json
sources:
  - name: game_a_base
    glob: data/A/base*

# Three-frame middle interpolation
clip_offsets: [0, 1, 2]
```

Common variants:

```yaml
# One-to-many endpoint supervision over four frames
clip_offsets: [0, 1, 2, 3]

# Five-frame sliding-window supervision
clip_offsets: [0, 1, 2, 3, 4]
```

The same setting can be provided from the command line:

```bash
python -m vfipipeline.build_manifest --source game_a_base=data/A/base* --output manifests/game_a_base.json --clip-offsets 0,1,2,3,4
```

By default, files that become missing or corrupt after manifest creation still
fail fast:

```yaml
data:
  sample_error_policy: error  # error | placeholder
```

For long distributed runs, `placeholder` can keep all ranks alive by replacing
the failed frame with a zero tensor at the manifest resolution and recording the
failure in `batch.meta.load_errors`. Treat this as a recovery mode, not as a
substitute for rebuilding bad manifests.
Training metrics include `train/load_error_samples` and
`train/load_error_frames`. Validation/test summaries include
`load_error_sample_*` and `load_error_frames_*` fields, so placeholder
contamination is visible in JSONL/CSV and summary files. These load-error
diagnostics keep aggregate statistics but are not included in worst-video
quality rankings.

Optional sample-level abort thresholds can stop a run when placeholder recovery
is no longer just a rare fallback:

```yaml
data:
  sample_error_policy: placeholder
  max_train_load_error_sample_ratio: 0.01  # all-rank ratio, before training updates
  max_eval_load_error_sample_ratio: 0.01   # after distributed eval gather
```

Leave the thresholds empty to only report metrics. Use `0.0` to abort on any
recovered sample. In DDP, rank0 train load-error metrics are written from the
same all-rank aggregated counts used by the threshold check.

## Model Adapter Contract

Training selectors use semantic paths, not list indices. Model outputs are
adapted to nested dictionaries such as:

```python
outputs["scale1"]["imgt_pred"]
outputs["scale1"]["flowt_0"]
outputs["scale2"]["imgt_pred"]
```

Config loading validates selector syntax before preflight. Selectors must not
contain empty tokens, leading/trailing whitespace, or numeric path tokens such
as `batch.frames.0`. Loss/eval selectors must start with `batch` or `outputs`;
`model.forward_inputs` and `model.forward_kwargs` must start with `batch`
because model inputs are resolved before outputs exist.

For production training, prefer the strict adapter:

```yaml
model:
  output_adapter: vfipipeline.models.adapters:StrictDictOutputAdapter
```

It rejects tensor, tuple, and flat-dict returns so output-order mistakes fail
before training. `DefaultOutputAdapter` remains useful for smoke tests and early
prototypes, but its tuple mapping to `scale1`, `scale2`, ... is intentionally
not recommended for production models.

Model forward inputs are also configurable. The default three-frame setup calls
the model with selected tensors:

```yaml
model:
  forward_mode: selectors
  forward_inputs:
    - batch.inputs.img0
    - batch.inputs.img1
  forward_kwargs: {}
```

For richer multi-frame models, call the model with the whole batch and read
`batch["frames"]`, `batch["inputs"]`, `batch["targets"]`, masks, flows, or meta
inside your model:

```yaml
model:
  forward_mode: batch
```

`collate_batch` preserves `batch.frames` as a list of stacked BCHW tensors and
also exposes semantic frame dictionaries as `batch.inputs.frames.f0`,
`batch.targets.frames.f0`, `batch.targets.frames.f1`, and so on. Loss selectors
should use these semantic frame keys instead of numeric list indexing.

Loss selectors then use paths like:

```yaml
pred: outputs.scale1.imgt_pred
target: batch.targets.middle
mask: batch.masks.region_weight
```

Loss names are used as metric keys. They must be unique, non-empty, must not
contain `/`, and cannot use the reserved name `total`.

Config validation rejects unknown built-in loss types. Image/perceptual losses
require a `target`; `flow_epe` requires `batch.flow_gt` or
`batch.flows.flow_gt`; `smoothness` is targetless and rejects `target`, `mask`,
or `ohem` because those options would otherwise be ignored.

For endpoint-to-multiple-intermediate supervision:

```yaml
model:
  target: vfipipeline.models.dummy:OneToManyDummyVFIModel
  output_adapter: vfipipeline.models.adapters:StrictDictOutputAdapter
  forward_mode: batch
losses:
  - name: frame1_recon
    type: charbonnier
    pred: outputs.scale1.img1_pred
    target: batch.targets.frames.f1
  - name: frame2_recon
    type: charbonnier
    pred: outputs.scale1.img2_pred
    target: batch.targets.frames.f2
```

For overlapping sliding-window supervision:

```yaml
model:
  target: vfipipeline.models.dummy:SlidingWindowDummyVFIModel
  output_adapter: vfipipeline.models.adapters:StrictDictOutputAdapter
  forward_mode: batch
losses:
  - name: window1_recon
    type: charbonnier
    pred: outputs.window1.imgt_pred
    target: batch.targets.frames.f2
```

Example config files are available under `configs/examples/`. They document the
selector contract for four-frame and five-frame clips; real experiments still
need manifests built with matching `clip_offsets` and production model adapters.

`batch.masks.*` selectors are validated against the declared typed mask
contract, so new custom masks should be added to the schema deliberately before
they are used in loss configs.

Preflight runs before parameter updates and fails early if selectors, shapes,
dtypes, batch dimensions, semantic image/flow/mask channels, or numeric
`outputs.scaleN.*` spatial scales are wrong.

## Mask-Scoped OHEM

Pixel OHEM defaults to full-image top-k selection for backward compatibility.
For tiny text/sprite/region masks, use `scope: mask` so top-k is computed only
inside active mask pixels instead of mixing zeroed background into the sample:

```yaml
losses:
  - name: text_region_recon
    type: charbonnier
    pred: outputs.scale1.imgt_pred
    target: batch.targets.middle
    mask: batch.masks.text_mask
    ohem:
      ratio: 0.5
      scope: mask
      mask_threshold: 0.0
      apply_mask_weight: true
```

For `region_weight`, set `mask_threshold: 1.0` if only boosted regions should
participate.

## Overlay Augmentation

Overlay augmentation supports generated text/sprites and local assets:

```yaml
data:
  augmentation:
    overlay:
      enabled: true
      text: true
      sprite: true
      sprite_dirs: [assets/sprites]
      text_file: assets/words.txt
      font_paths: [assets/fonts/ui.ttf]
      alpha_range: [0.75, 0.95]
      scale_range: [0.8, 1.4]
      rotation_range: [-12, 12]
      motion_radius: 24
      region_weight: 2.0
    focus_crop:
      enabled: true
      margin_ratio: [0.1, 0.35]
```

The dataset returns typed masks: `text_mask`, `sprite_mask`,
`motion_union_mask`, and `region_weight`. Missing fonts or empty sprite
directories fall back to built-in rendering for smoke runs.
Overlay config is validated before training starts: `text`/`sprite` must be
booleans, `words` and asset path lists must contain non-empty strings, colors
must be RGB/RGBA channel lists, sizes and scale values must be positive,
`motion_radius` must be non-negative, and `region_weight` must be finite and
non-negative.

When temporal reverse is enabled, frames are reversed, flow vectors are
negated, and recognized directional flow keys are swapped, for example
`flowt_0 <-> flowt_1` and `flow0_1 <-> flow1_0`. The applied key map is kept in
`batch.meta.transform_state.temporal_flow_key_map`.

Full-frame affine augmentation is optional and disabled by default. When enabled,
the same transform is applied to all frames, typed masks, and flow tensors. Flow
fields are spatially sampled and then multiplied by the affine linear matrix, so
rotation and scale update the vector components.
Affine config is validated before training: probability must be in `[0, 1]`,
degrees/scale/translate values must be finite, scale values must be positive,
translate ratios must stay in `[0, 1]`, and fill values must be finite scalars
or length-1/3/4 lists.

```yaml
data:
  augmentation:
    affine:
      enabled: true
      probability: 0.2
      degrees: [-5, 5]
      scale: [0.95, 1.05]
      translate: [0.03, 0.03]
      fill: 0.0
```

## Evaluation During Training

Set `trainer.test_interval` to evaluate the configured test manifest every N
training steps. Test summaries are appended to `metrics.jsonl` under `test/*`
and worst-video details are written to JSON files in the run directory.
Validation and test loaders use deterministic full-coverage sampling instead
of training-style with-replacement sampling. In DDP, each sample is assigned to
exactly one rank and records are gathered across ranks before metrics are
summarized.
Summaries include PSNR, Charbonnier, SSIM, optional region PSNR/Charbonnier,
optional configured perceptual metrics, P10/P50/P90, video/game macro averages
for every numeric metric, and worst-video lists grouped by metric. They also
include `record_count`, `video_count`, and `game_count` so you can confirm the
evaluation covered the expected amount of data.

Standalone evaluation is also available:

```bash
python -m vfipipeline.evaluate --config configs/train_vfi.yaml --checkpoint runs/your_run/checkpoints/best.ckpt --split test
```

Standalone evaluation requires the requested split to have configured manifest
sources, such as `data.test_sources` for `--split test`; every configured
manifest must exist, load successfully, and contain the configured source name.
The checkpoint path must point to a loadable VFIPipeline checkpoint with a
`model` state; this early check uses a meta-device load so it validates
structure without materializing weight tensors on CPU. Empty split sources,
missing/corrupt/mismatched manifests, `split_overlap_policy: error` overlaps,
or missing/unloadable checkpoints fail before creating run artifacts, rather
than evaluating the synthetic smoke dataset, bypassing split-leakage checks, or
leaving an empty failed eval run.

## ConvNeXt Perceptual Loss

`type: perceptual` supports both `timm` ConvNeXtV2 Tiny and `torchvision`
ConvNeXt Tiny backends. Training does not download weights; configure a local
`weight_path` for real experiments. Use `max_side` to downsample before feature
extraction and keep perceptual loss affordable. Local checkpoints must satisfy
`min_weight_match_ratio`; load failures report matched key count plus missing,
unexpected, and shape-mismatch examples. Common torchvision `features.` and
timm `model.` wrapper-prefix checkpoint layouts are covered by local tests, but
you should still validate your actual full checkpoint assets before long runs.
Config loading validates perceptual args early: `backend`, `model_name`,
`pretrained`, `weight_path`, `out_indices`, `feature_weights`, `max_side`, and
`min_weight_match_ratio` must be well-formed before loss/eval metric
construction.
The aliases `convnext_perceptual` and `lpips_style` map to the same local-weight
ConvNeXt perceptual implementation and use the same no-download validation.

```yaml
losses:
  - name: convnextv2_perceptual
    type: perceptual
    pred: outputs.scale1.imgt_pred
    target: batch.targets.middle
    weight: 0.05
    args:
      backend: timm
      model_name: convnextv2_tiny
      weight_path: weights/convnextv2_tiny.pth
      min_weight_match_ratio: 0.75
      max_side: 224
```

The same ConvNeXt feature distance can be enabled for validation/test without
adding it to the training loss:

```yaml
eval_metrics:
  - name: convnext_perceptual
    type: perceptual
    pred: outputs.scale1.imgt_pred
    target: batch.targets.middle
    args:
      backend: timm
      model_name: convnextv2_tiny
      weight_path: weights/convnextv2_tiny.pth
      min_weight_match_ratio: 0.75
      max_side: 224
```

Eval metric selectors are checked during preflight, but feature extraction only
runs during validation/test.

## Optimizer Groups And Freeze Schedules

Optimizer parameter groups use named-parameter glob patterns. Unmatched
parameters stay in the default group.

```yaml
optimizer:
  type: adamw
  lr: 0.0002
  weight_decay: 0.0001
  param_groups:
    - name: flow
      patterns: ["flow.*"]
      lr: 0.0001
      weight_decay: 0.0
```

Freeze schedules support two strategies. `trainer.freeze_strategy: auto` uses
`requires_grad` switching in single-process training for compute savings, and
uses DDP-safe `grad_mask` under distributed training. `grad_mask` keeps
`requires_grad` stable, lets backward/DDP synchronization run, then clears
frozen parameter gradients before optimizer update so weight decay and momentum
do not move those parameters.

```yaml
trainer:
  freeze_strategy: auto  # auto | requires_grad | grad_mask
  freeze_schedules:
    - patterns: ["flow.*"]
      freeze_until_step: 10000
  ema:
    enabled: true
    decay: 0.999
    use_for_eval: true
```

Metrics and checkpoints record both `dataloader_step` and `optimizer_step`.
The legacy `step`/`global_step` value remains the dataloader-step counter for
compatibility. When `trainer.ema.use_for_eval=true`, validation/test and
best-checkpoint metric selection run with EMA weights and then restore training
weights.

`checkpoint.monitor` controls which validation metric updates `best.ckpt`.
Use either a prefixed key such as `val/psnr_frame` or the bare validation
summary key such as `psnr_frame`. If the monitor is missing from the validation
summary, the step checkpoint is still saved but `best.ckpt` is not updated.

At startup the trainer logs batch semantics explicitly:
`dataloader_global_batch = batch_size_per_device * world_size`, and
`optimizer_global_batch = dataloader_global_batch * gradient_accumulation_steps`.
Throughput and `run_summary.json` use global sample counts.

Config loading rejects trainer intervals that would break runtime modulo checks:
`max_steps`, `log_interval`, `val_interval`, `checkpoint_interval`, and
`logging.visual_interval` must be positive. `trainer.test_interval` and
`logging.curve_interval` may be zero to disable their periodic behavior.
Dataloader worker counts must be non-negative, prefetch factors positive, and
`persistent_workers` requires `num_workers > 0`.

Config booleans must be actual YAML booleans, not quoted strings. This is
checked for runtime DDP flags, trainer debug/resume flags, dataloader worker
flags, augmentation `enabled` fields, EMA flags, and enabled flags inside
augmentation dictionaries. Augmentation `crop_mode`, `color_mode`, flip/reverse
probabilities, color jitter strength, resize/crop two-item positive integer
sizes, crop <= resize, affine probability/ranges/fill values, and focus-crop
`margin_ratio` are also validated before training starts.

`trainer.detect_anomaly: true` wraps the training forward/loss/backward path in
PyTorch anomaly detection. It is intended for debugging and should normally stay
off in long runs. `trainer.gradient_clip.type` supports `norm`, `value`, and
`none`; `value` must be non-negative, and `0` disables clipping for enabled
clip types.

With `trainer.skip_non_finite: true`, NaN/Inf losses are skipped before
backward. In DDP, the finite flag is reduced across all ranks first, so one
bad rank makes every rank skip the same dataloader step instead of leaving
other ranks waiting in gradient synchronization. Skipped steps write
`train/non_finite_skip=1.0` to both `metrics.jsonl` and `metrics.csv`.

Scheduler warmup is applied before the first optimizer update. For example,
`warmup_steps: 3` uses one third of the base LR for the first optimizer update,
two thirds for the second, and the full base LR from the third update onward.
Scheduler args are validated early: `type: none` must leave `args` empty,
`type: cosine` requires positive integer `args.T_max`, and `type: step`
requires positive integer `args.step_size`. Do not set `args.last_epoch`;
resume restores scheduler state from checkpoints.

When `gradient_accumulation_steps > 1`, the trainer forces the final partial
accumulation window to take an optimizer step instead of dropping those
gradients. Validation, checkpoint, and periodic test intervals must be divisible
by `gradient_accumulation_steps`, so evaluation/checkpoint artifacts are written
at optimizer-step boundaries rather than in the middle of accumulation.

## Run Artifacts

Each training/eval run writes reproducibility files under
`runs/<run_name>/artifacts/`:

- `run_info.json`: config path, overrides, Python/platform/Torch runtime, worker
  settings, dataloader global batch, optimizer-step global batch, and the
  compatibility `derived_global_batch` field. It also records `step_semantics`:
  trainer intervals use dataloader-step units, `optimizer_step` counts optimizer
  updates after accumulation, and `global_step` is a compatibility alias.
- `dependencies.json`: installed Python package versions.
- `git.json` and `git_diff.patch`: commit, branch, short status, diff stat, and
  full local diff when available.
- `manifest_summary.json`: train/val/test manifest diagnostics or per-source
  load errors. For mixed manifests, `clip_count` is the configured source's
  actual loadable clip count and `overlap_count` only includes overlaps involving
  that source, while `manifest_clip_count`, `manifest_overlap_count`, and
  `manifest_sources` preserve full-manifest context.
- `run_summary.json`: final dataloader step, optimizer step, elapsed time,
  global sample count, global batch fields, throughput, and the same
  `step_semantics` block.

Single-process runs create directories with microsecond-resolution timestamps
and use numeric suffix fallback during directory creation when a name already exists. Explicit
`VFIPIPELINE_RUN_DIR` paths are honored exactly, and DDP runs keep a shared
deterministic directory so all ranks write to the same run.

## Checkpoint And Resume

Training writes checkpoints under `runs/<run_name>/checkpoints/`:

- `last.ckpt`: latest checkpoint.
- `best.ckpt`: best checkpoint according to `checkpoint.monitor`.
- `final.ckpt`: checkpoint written at normal training completion.

Full resume restores the complete training state and validates relevant config
differences:

```bash
python -m vfipipeline.train --config configs/train_vfi.yaml trainer.resume=runs/your_run/checkpoints/last.ckpt
```

This restores model, optimizer, scheduler, scaler, EMA, dataloader/optimizer
step counters, epoch, sampler state, RNG state, and checkpoint metadata such as
best value, best checkpoint, last checkpoint, retained step history, and
retention state.
If numpy RNG state cannot be captured or restored, the trainer writes a warning
to the run log because exact resume is no longer fully guaranteed.
Checkpoint payloads, `last.ckpt`/`best.ckpt` copies, and metadata are written
atomically; failed writes clean their `.tmp` file and leave the final target
untouched.

Use `trainer.weights_only=true` when you want to start a fresh run from old
model weights:

```bash
python -m vfipipeline.train --config configs/train_vfi.yaml trainer.resume=runs/old/checkpoints/best.ckpt trainer.weights_only=true
```

Weights-only loading intentionally loads only the model state dict. It does not
restore optimizer, scheduler, scaler, EMA, counters, epoch, sampler/RNG state,
config diff validation, or checkpoint metadata, so the new run starts from
fresh training state.
Training checks `trainer.resume` before creating run artifacts with the same
meta-device checkpoint precheck. A typoed, unloadable, or non-VFIPipeline
resume checkpoint fails without leaving an empty run directory. Full resume
also compares the checkpoint config snapshot with the current config before
creating artifacts; `trainer.weights_only=true` intentionally skips that config
diff because it starts a new training run from old weights.

## Metrics And Visualization

Metrics are appended to both `metrics.jsonl` and long-form `metrics.csv`.
At the end of training, `artifacts/metrics_curves.png` is generated from the
JSONL history. The trainer also refreshes
`artifacts/metrics_curves_latest.png` after validation/test evaluation. Set
`logging.curve_interval` to a positive dataloader-step interval to refresh the
latest curve during training as well.

Training visualization uses a bounded async queue. The writer saves both grid
PNGs and raw per-field PNGs under `visuals/raw/<sample_name>/`. Flow tensors
with two channels are converted to RGB visualizations, and the normalization
range used for each saved flow is recorded in `visuals/flow_ranges.jsonl`.
Set `logging.flow_visual_max_magnitude` to use a fixed global flow range across
runs.

Set fixed validation/test sample IDs to compare the same samples across runs:

```yaml
logging:
  fixed_val_sample_ids:
    - synthetic-000000
  curve_interval: 1000
  flow_visual_max_magnitude: 32.0
```

Each fixed sample ID must be a unique non-empty string without leading or
trailing whitespace; config validation rejects bad IDs before training starts.

In DDP runs, each rank collects matched fixed-sample tensors locally, then rank0
gathers those small CPU tensors and writes the images. This has local CPU DDP
coverage; Linux CUDA/CANN multi-card validation is still required.

## Distributed Launch

CUDA:

```bash
torchrun --nproc_per_node=8 -m vfipipeline.train --config configs/train_vfi.yaml runtime.device=cuda runtime.ddp=true
```

Ascend NPU:

```bash
torchrun --nproc_per_node=8 -m vfipipeline.train --config configs/train_vfi.yaml runtime.device=npu runtime.ddp=true
```

`runtime.ddp: true` is only for torchrun-style distributed launches. Trainer
startup requires `MASTER_ADDR`, `MASTER_PORT`, `RANK`, and `WORLD_SIZE > 1`.
For normal single-process smoke or debug runs, keep `runtime.ddp: false`.
Valid runtime devices are `auto`, `cpu`, `cuda`, `npu`, and `ascend`. Valid AMP
dtypes are `fp32`, `fp16`, and `bf16`; invalid values are rejected both during
config validation and backend construction.

`num_workers` is per rank, not per server. Local CPU DDP covers uneven-rank
validation/test aggregation and rank0 artifact writing, but Linux 8-card CUDA
and Linux 8-card CANN/NPU paths still need target-hardware validation.

On the current Windows development machine, local two-process CPU DDP is covered
through a `torch.multiprocessing.spawn` smoke test. Elastic `torchrun` itself is
blocked by this PyTorch build because TCPStore requests libuv while libuv support
is unavailable. Linux `torchrun` remains the target validation path.

## Current Risks

The framework is runnable for CPU smoke tests, but several production risks are
still open:

- Distributed val/test aggregation and full-coverage eval sampling have local
  CPU DDP coverage for uneven rank lengths and artifact writing, but still need
  real multi-card Linux `torchrun` validation.
- Freeze schedules have local CPU DDP smoke coverage through `grad_mask`, but
  still need real Linux multi-card CUDA/CANN validation.
- `static_graph=True` interval validation is bounded at LCM <= 256; larger
  interval combinations are rejected and should use stable phases or
  `static_graph=False`.
- Reproducibility artifacts still need validation on large real manifests and
  multi-rank runs.
- Fixed-sample visualization is gathered across ranks in local CPU DDP tests;
  Linux CUDA/CANN multi-card validation is still pending.
- One-to-many and sliding-window model contracts have preflight examples, but
  real multi-frame manifests, production adapters, and task-specific target
  semantics still need validation on actual datasets.
- Real overlay assets, fonts, and region weights still need dataset-level
  domain validation.
- ConvNeXt perceptual loss/eval quality depends on local weights. Common
  torchvision/timm checkpoint prefix layouts have local coverage, but real
  project checkpoints and target-domain quality still need validation. Training
  and evaluation never download weights automatically.

See `PLAN.md` for the full risk list and next priority order.

## Validation

```bash
python -m pytest
python -m compileall -q vfipipeline
python -m vfipipeline.train --config configs/smoke.yaml
```
