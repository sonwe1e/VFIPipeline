from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw
from rich.console import Console
from rich.logging import RichHandler


def setup_logging(run_dir: Path, rank: int = 0, level: str = "INFO") -> logging.Logger:
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("vfipipeline")
    logger.handlers.clear()
    logger.setLevel(getattr(logging, level.upper()))
    logger.propagate = False

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    file_handler = logging.FileHandler(run_dir / f"rank{rank}.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    if rank == 0:
        rich_handler = RichHandler(console=Console(stderr=True), markup=False, rich_tracebacks=True)
        rich_handler.setLevel(getattr(logging, level.upper()))
        logger.addHandler(rich_handler)

    error_handler = logging.FileHandler(run_dir / f"rank{rank}.error.log", encoding="utf-8")
    error_handler.setLevel(logging.ERROR)
    error_handler.setFormatter(formatter)
    logger.addHandler(error_handler)
    return logger


class JsonlWriter:
    def __init__(self, path: Path, csv_path: Path | None = None) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.csv_path = csv_path if csv_path is not None else path.with_suffix(".csv")
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.csv_path.exists():
            with self.csv_path.open("w", encoding="utf-8", newline="") as f:
                csv.writer(f).writerow(["step", "dataloader_step", "optimizer_step", "key", "value"])

    def write(self, record: dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        self._write_csv(record)

    def save_curves(self, path: Path) -> None:
        records = _read_jsonl(self.path)
        series = _numeric_series(records)
        if not series:
            return
        _draw_curves(series, path)

    def _write_csv(self, record: dict[str, Any]) -> None:
        step = record.get("step", "")
        dataloader_step = record.get("dataloader_step", step)
        optimizer_step = record.get("optimizer_step", "")
        with self.csv_path.open("a", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            for key, value in sorted(record.items()):
                if key in {"step", "dataloader_step", "optimizer_step"}:
                    continue
                if isinstance(value, (int, float, str, bool)) or value is None:
                    serialized = value
                else:
                    serialized = json.dumps(value, ensure_ascii=False, sort_keys=True)
                writer.writerow([step, dataloader_step, optimizer_step, key, serialized])


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def _numeric_series(records: list[dict[str, Any]]) -> dict[str, list[tuple[float, float]]]:
    series: dict[str, list[tuple[float, float]]] = {}
    for record in records:
        step = record.get("step", record.get("dataloader_step"))
        if not isinstance(step, (int, float)):
            continue
        for key, value in record.items():
            if key in {"step", "dataloader_step", "optimizer_step"}:
                continue
            if isinstance(value, (int, float)):
                series.setdefault(key, []).append((float(step), float(value)))
    return {key: values for key, values in series.items() if values}


def _draw_curves(series: dict[str, list[tuple[float, float]]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    selected = dict(list(series.items())[:12])
    width, row_h, left, right = 960, 140, 96, 24
    top, bottom = 24, 28
    height = top + bottom + row_h * len(selected)
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    palette = [(31, 111, 235), (23, 100, 59), (150, 79, 0), (118, 75, 162), (190, 40, 40)]
    for row, (key, values) in enumerate(selected.items()):
        y0 = top + row * row_h
        plot_top = y0 + 22
        plot_bottom = y0 + row_h - 18
        x0, x1 = left, width - right
        draw.text((12, y0 + 2), key, fill=(0, 0, 0))
        draw.rectangle((x0, plot_top, x1, plot_bottom), outline=(210, 216, 226))
        xs = [item[0] for item in values]
        ys = [item[1] for item in values]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        if max_x == min_x:
            max_x = min_x + 1.0
        if max_y == min_y:
            max_y = min_y + 1.0
        points = [
            (
                x0 + int((x - min_x) / (max_x - min_x) * (x1 - x0)),
                plot_bottom - int((y - min_y) / (max_y - min_y) * (plot_bottom - plot_top)),
            )
            for x, y in values
        ]
        if len(points) == 1:
            px, py = points[0]
            draw.ellipse((px - 2, py - 2, px + 2, py + 2), fill=palette[row % len(palette)])
        else:
            draw.line(points, fill=palette[row % len(palette)], width=2)
        draw.text((12, plot_top), f"max {max_y:.4g}", fill=(80, 88, 104))
        draw.text((12, plot_bottom - 12), f"min {min_y:.4g}", fill=(80, 88, 104))
    image.save(path)


def log_table(logger: logging.Logger, title: str, rows: list[dict[str, Any]]) -> None:
    if not rows:
        logger.info("%s: <empty>", title)
        return
    keys = list(rows[0].keys())
    rendered_rows = [[str(row.get(key, "")) for key in keys] for row in rows]
    widths = [
        max(len(key), *(len(row[index]) for row in rendered_rows))
        for index, key in enumerate(keys)
    ]
    border = "-+-".join("-" * width for width in widths)
    lines = [
        title,
        " | ".join(key.ljust(widths[index]) for index, key in enumerate(keys)),
        border,
    ]
    for row in rendered_rows:
        lines.append(" | ".join(value.ljust(widths[index]) for index, value in enumerate(row)))
    logger.info("\n%s", "\n".join(lines))
