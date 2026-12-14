"""CLI inference script for translating a semantic facade map with trained Pix2Pix."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image

from dataset import normalized_tensor_to_pil, pil_to_normalized_tensor
from models import UNetGenerator

TASK_DIR = Path(__file__).resolve().parent.parent


@torch.no_grad()
def translate_image(
    checkpoint: Path,
    input_path: Path,
    output_path: Path,
    is_side_by_side: bool = True,
) -> None:
    """Translate an input semantic map (or left half of a paired PNG) to a facade."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint, map_location=device, weights_only=True)
    image_size = int(ckpt.get("image_size", 128))
    base_channels = int(ckpt.get("base_channels", 24))

    generator = UNetGenerator(base_channels=base_channels).to(device)
    generator.load_state_dict(ckpt["state_dict"])
    generator.eval()

    img = Image.open(input_path).convert("RGB")
    if is_side_by_side and img.width >= img.height * 2:
        img = img.crop((0, 0, img.width // 2, img.height))
    if img.size != (image_size, image_size):
        img = img.resize((image_size, image_size), Image.NEAREST)

    inp_t = pil_to_normalized_tensor(img).unsqueeze(0).to(device)
    pred_t = generator(inp_t).squeeze(0)
    pred_pil = normalized_tensor_to_pil(pred_t)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    comparison = Image.new("RGB", (image_size * 2, image_size))
    comparison.paste(img, (0, 0))
    comparison.paste(pred_pil, (image_size, 0))
    comparison.save(output_path)
    print(f"Saved translated output pair to: {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Pix2Pix cGAN image-to-image translation.")
    parser.add_argument("--checkpoint", type=Path, default=TASK_DIR / "models" / "pix2pix_generator.pt")
    parser.add_argument("--input", type=Path, default=TASK_DIR / "data" / "val" / "facade_001.png")
    parser.add_argument("--output", type=Path, default=TASK_DIR / "outputs" / "translated_sample.png")
    parser.add_argument("--single-input", action="store_true", help="Input is already a single layout image.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    translate_image(
        checkpoint=args.checkpoint,
        input_path=args.input,
        output_path=args.output,
        is_side_by_side=not args.single_input,
    )
