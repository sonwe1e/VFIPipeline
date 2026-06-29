from __future__ import annotations

import queue
import json
import threading
from pathlib import Path

import torch
from PIL import Image, ImageDraw


def _tensor_to_image(t: torch.Tensor, flow_max_magnitude: float | None = None) -> tuple[Image.Image, dict[str, float] | None]:
    t = t.detach().float().cpu()
    if t.ndim == 4:
        t = t[0]
    if t.shape[0] == 2:
        return _flow_to_image(t, flow_max_magnitude)
    t = t.clamp(0, 1)
    if t.shape[0] == 1:
        t = t.repeat(3, 1, 1)
    array = (t.permute(1, 2, 0).numpy() * 255).astype("uint8")
    return Image.fromarray(array), None


def _flow_to_image(flow: torch.Tensor, flow_max_magnitude: float | None = None) -> tuple[Image.Image, dict[str, float]]:
    raw = flow.detach().float().cpu()
    mag = torch.linalg.vector_norm(raw, dim=0)
    norm = float(flow_max_magnitude if flow_max_magnitude is not None else mag.max().clamp_min(1e-6).item())
    clipped = raw.clamp(-norm, norm)
    r = (clipped[0] / (2.0 * norm) + 0.5).clamp(0, 1)
    g = (clipped[1] / (2.0 * norm) + 0.5).clamp(0, 1)
    b = (mag / norm).clamp(0, 1)
    array = (torch.stack([r, g, b], dim=0).permute(1, 2, 0).numpy() * 255).astype("uint8")
    return Image.fromarray(array), {"max_magnitude": norm}


class AsyncImageWriter:
    def __init__(self, out_dir: Path, max_queue: int = 8, save_raw: bool = True, flow_max_magnitude: float | None = None) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.queue: queue.Queue[tuple[str, dict[str, torch.Tensor]]] = queue.Queue(maxsize=max_queue)
        self._stop = object()
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()
        self.skipped = 0
        self.save_raw = save_raw
        self.flow_max_magnitude = flow_max_magnitude

    def submit(self, name: str, tensors: dict[str, torch.Tensor]) -> None:
        small = {k: v.detach().cpu()[:1] if v.ndim == 4 else v.detach().cpu() for k, v in tensors.items()}
        try:
            self.queue.put_nowait((name, small))
        except queue.Full:
            self.skipped += 1

    def close(self) -> None:
        self.queue.put((self._stop, {}))  # type: ignore[arg-type]
        self.thread.join(timeout=5)

    def _worker(self) -> None:
        while True:
            name, tensors = self.queue.get()
            if name is self._stop:
                return
            try:
                self._save_grid(name, tensors)
            finally:
                self.queue.task_done()

    def _save_grid(self, name: str, tensors: dict[str, torch.Tensor]) -> None:
        images = []
        flow_metadata = []
        for label, tensor in tensors.items():
            image, meta = _tensor_to_image(tensor, self.flow_max_magnitude)
            images.append((label, image))
            if meta is not None:
                flow_metadata.append({"name": name, "label": label, **meta})
            if self.save_raw:
                raw_dir = self.out_dir / "raw" / _safe_name(name)
                raw_dir.mkdir(parents=True, exist_ok=True)
                image.save(raw_dir / f"{_safe_name(label)}.png")
        if not images:
            return
        w, h = images[0][1].size
        label_h = 18
        canvas = Image.new("RGB", (w * len(images), h + label_h), "white")
        draw = ImageDraw.Draw(canvas)
        for i, (label, img) in enumerate(images):
            canvas.paste(img, (i * w, label_h))
            draw.text((i * w + 4, 2), label, fill=(0, 0, 0))
        canvas.save(self.out_dir / f"{_safe_name(name)}.png")
        if flow_metadata:
            with (self.out_dir / "flow_ranges.jsonl").open("a", encoding="utf-8") as f:
                for item in flow_metadata:
                    f.write(json.dumps(item, sort_keys=True) + "\n")


def _safe_name(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"-", "_", "."} else "_" for ch in value)
