# Tiny VFI Sample Data

This directory contains a tiny local image dataset for quick VFIPipeline smoke runs.

Use it with:

```bash
python tools/generate_tiny_sample.py
python -m vfipipeline.build_manifest --config configs/sample_manifest.yaml
python -m vfipipeline.train --config configs/sample_train.yaml
```

The images are deliberately small and synthetic. They are only for validating
manifest building, preflight, training, validation, test evaluation, visual
output, metrics, and checkpoint plumbing on a local machine.
