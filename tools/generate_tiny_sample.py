from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw


def main() -> None:
    root = Path("samples/tiny_vfi")
    splits = [
        ("train", "GameTinyTrain", "scene_a", (32, 84, 160), (225, 82, 82)),
        ("val", "GameTinyVal", "scene_a", (42, 132, 90), (240, 184, 72)),
        ("test", "GameTinyTest", "scene_a", (118, 88, 168), (82, 190, 220)),
    ]
    for split, game, scene, bg_color, fg_color in splits:
        directory = root / split / game / scene
        directory.mkdir(parents=True, exist_ok=True)
        for frame in range(5):
            image = Image.new("RGB", (64, 64), bg_color)
            draw = ImageDraw.Draw(image)
            x = 8 + frame * 7
            y = 10 + frame * 5
            draw.rectangle((x, y, x + 18, y + 18), fill=fg_color)
            draw.line((0, 50 + frame, 63, 44 - frame), fill=(245, 245, 245), width=2)
            draw.text((4, 4), f"{split[:1].upper()}{frame}", fill=(255, 255, 255))
            image.save(directory / f"tiny_{frame:05d}.png")


if __name__ == "__main__":
    main()
