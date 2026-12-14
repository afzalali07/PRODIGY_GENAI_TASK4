"""Generate paired semantic facade label maps and shaded facade renders (256x128)."""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Tuple

from PIL import Image, ImageDraw

TASK_DIR = Path(__file__).resolve().parent.parent

# Semantic class palette for the input condition map.
SEMANTIC_SKY = (22, 52, 165)
SEMANTIC_WALL = (52, 112, 224)
SEMANTIC_ROOF = (0, 212, 218)
SEMANTIC_WINDOW = (255, 168, 24)
SEMANTIC_DOOR = (218, 38, 48)
SEMANTIC_GROUND = (44, 132, 74)

WALL_PALETTES = [
    ((186, 108, 86), (156, 84, 65)),   # Terracotta brick
    ((214, 198, 168), (186, 168, 138)), # Sandstone cream
    ((154, 162, 172), (124, 132, 144)), # Slate limestone
    ((198, 160, 102), (168, 132, 78)),  # Warm ochre
    ((148, 166, 150), (118, 138, 122)), # Muted sage plaster
]


def _draw_sky_and_ground(
    render: Image.Image,
    label: Image.Image,
    size: int,
    ground_y: int,
    rng: random.Random,
) -> None:
    r_draw = ImageDraw.Draw(render)
    l_draw = ImageDraw.Draw(label)

    warm_sky = rng.random() < 0.35
    for y in range(ground_y):
        t = y / max(ground_y - 1, 1)
        if warm_sky:
            col = (
                int(115 + 115 * t),
                int(155 + 55 * t),
                int(215 - 35 * t),
            )
        else:
            col = (
                int(105 + 85 * t),
                int(165 + 55 * t),
                int(235 - 10 * t),
            )
        r_draw.line([(0, y), (size - 1, y)], fill=col)

    l_draw.rectangle([0, 0, size - 1, ground_y - 1], fill=SEMANTIC_SKY)
    l_draw.rectangle([0, ground_y, size - 1, size - 1], fill=SEMANTIC_GROUND)

    # Shaded sidewalk and curb line
    r_draw.rectangle([0, ground_y, size - 1, ground_y + 2], fill=(158, 156, 148))
    r_draw.rectangle([0, ground_y + 3, size - 1, size - 1], fill=(102, 104, 108))


def generate_facade_pair(size: int, rng: random.Random) -> Tuple[Image.Image, Image.Image]:
    """Synthesize one paired (semantic_map, shaded_facade) sample of (size, size)."""
    label = Image.new("RGB", (size, size), SEMANTIC_SKY)
    render = Image.new("RGB", (size, size), (140, 190, 235))

    ground_y = size - rng.randint(14, 18)
    _draw_sky_and_ground(render, label, size, ground_y, rng)

    r_draw = ImageDraw.Draw(render)
    l_draw = ImageDraw.Draw(label)

    margin_x = rng.randint(10, 20)
    x0 = margin_x
    x1 = size - margin_x - rng.randint(0, 6)
    floors = rng.choice([2, 3])
    floor_h = rng.randint(24, 28) if floors == 3 else rng.randint(30, 36)
    building_h = floors * floor_h + 10
    y0 = max(14, ground_y - building_h)
    y1 = ground_y

    wall_light, wall_dark = rng.choice(WALL_PALETTES)
    roof_h = rng.randint(7, 11)

    # Semantic wall and roof cornice
    l_draw.rectangle([x0, y0, x1, y1 - 1], fill=SEMANTIC_WALL)
    l_draw.rectangle([x0 - 2, y0 - roof_h, x1 + 2, y0], fill=SEMANTIC_ROOF)

    # Rendered wall with subtle masonry rows and side shadow
    r_draw.rectangle([x0, y0, x1, y1 - 1], fill=wall_light)
    for row_y in range(y0 + 4, y1, 6):
        r_draw.line([(x0, row_y), (x1, row_y)], fill=wall_dark)
    # Right-edge ambient shadow
    r_draw.rectangle([x1 - 5, y0, x1, y1 - 1], fill=wall_dark)

    # Roof cornice with under-shadow
    r_draw.rectangle([x0 - 2, y0 - roof_h, x1 + 2, y0], fill=(78, 74, 82))
    r_draw.rectangle([x0 - 2, y0, x1 + 2, y0 + 2], fill=(48, 44, 52))

    # Windows and entrance door arranged in neat bays
    cols = rng.choice([3, 4])
    bay_w = (x1 - x0 - 12) // cols
    win_w = max(10, bay_w - 10)
    door_col = rng.randrange(cols)

    for floor in range(floors):
        floor_top = y0 + 8 + floor * floor_h
        for col in range(cols):
            cx = x0 + 8 + col * bay_w + (bay_w - win_w) // 2
            is_door = (floor == floors - 1) and (col == door_col)

            if is_door:
                dx0 = cx - 1
                dx1 = cx + win_w + 1
                dy0 = floor_top
                dy1 = y1 - 1
                l_draw.rectangle([dx0, dy0, dx1, dy1], fill=SEMANTIC_DOOR)
                # Recessed paneled wooden door + stone step
                r_draw.rectangle([dx0, dy0, dx1, dy1], fill=(56, 36, 28))
                r_draw.rectangle([dx0 + 2, dy0 + 2, dx1 - 2, dy1 - 2], fill=(96, 54, 38))
                r_draw.rectangle([dx0 - 2, dy1 - 2, dx1 + 2, dy1], fill=(175, 170, 160))
            else:
                wx0 = cx
                wx1 = cx + win_w
                wy0 = floor_top + 1
                wy1 = min(y1 - 6, wy0 + floor_h - 10)
                l_draw.rectangle([wx0, wy0, wx1, wy1], fill=SEMANTIC_WINDOW)

                # Recessed window frame, sill, sky reflection, and mullion
                r_draw.rectangle([wx0 - 1, wy0 - 1, wx1 + 1, wy1 + 1], fill=(64, 68, 76))
                r_draw.rectangle([wx0, wy0, wx1, wy1], fill=(74, 126, 168))
                mid_y = (wy0 + wy1) // 2
                r_draw.rectangle([wx0, wy0, wx1, mid_y], fill=(116, 174, 212))
                mid_x = (wx0 + wx1) // 2
                r_draw.line([(mid_x, wy0), (mid_x, wy1)], fill=(224, 224, 220))
                r_draw.line([(wx0, mid_y), (wx1, mid_y)], fill=(224, 224, 220))
                r_draw.rectangle([wx0 - 2, wy1 + 1, wx1 + 2, wy1 + 3], fill=(204, 198, 188))

    return label, render


def build_paired_dataset(
    out_dir: Path,
    train_count: int = 120,
    val_count: int = 20,
    size: int = 128,
    seed: int = 42,
) -> None:
    """Create train/ and val/ directories of side-by-side [label | render] PNGs."""
    rng = random.Random(seed)
    for split, count in (("train", train_count), ("val", val_count)):
        split_dir = out_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(1, count + 1):
            label, render = generate_facade_pair(size=size, rng=rng)
            paired = Image.new("RGB", (size * 2, size))
            paired.paste(label, (0, 0))
            paired.paste(render, (size, 0))
            paired.save(split_dir / f"facade_{idx:03d}.png")
    print(f"Generated {train_count} train and {val_count} val pairs in {out_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate paired architectural facade dataset.")
    parser.add_argument("--out-dir", type=Path, default=TASK_DIR / "data")
    parser.add_argument("--train-count", type=int, default=120)
    parser.add_argument("--val-count", type=int, default=20)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    build_paired_dataset(
        out_dir=args.out_dir,
        train_count=args.train_count,
        val_count=args.val_count,
        size=args.size,
        seed=args.seed,
    )
