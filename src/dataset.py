"""PyTorch Dataset for loading side-by-side Pix2Pix paired images."""

from __future__ import annotations

import random
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def pil_to_normalized_tensor(img: Image.Image) -> torch.Tensor:
    """Convert an RGB PIL image [0, 255] to a CHW float tensor in [-1, 1]."""
    arr = np.asarray(img, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def normalized_tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    """Convert a CHW float tensor in [-1, 1] back to an RGB PIL image."""
    arr = ((tensor.detach().cpu().clamp(-1.0, 1.0) + 1.0) * 127.5).permute(1, 2, 0).numpy()
    return Image.fromarray(arr.astype(np.uint8))


class PairedImageDataset(Dataset):
    """Loads [input | target] side-by-side PNGs with optional horizontal flip."""

    def __init__(
        self,
        folder: Path,
        image_size: int = 128,
        augment: bool = False,
    ) -> None:
        self.files: List[Path] = sorted(folder.glob("*.png"))
        if not self.files:
            raise ValueError(f"No PNG pairs found in {folder}")
        self.image_size = image_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        path = self.files[idx]
        paired = Image.open(path).convert("RGB")
        half_w = paired.width // 2

        inp_img = paired.crop((0, 0, half_w, paired.height))
        tgt_img = paired.crop((half_w, 0, paired.width, paired.height))

        if inp_img.size != (self.image_size, self.image_size):
            inp_img = inp_img.resize((self.image_size, self.image_size), Image.NEAREST)
            tgt_img = tgt_img.resize((self.image_size, self.image_size), Image.BICUBIC)

        if self.augment and random.random() < 0.5:
            inp_img = inp_img.transpose(Image.FLIP_LEFT_RIGHT)
            tgt_img = tgt_img.transpose(Image.FLIP_LEFT_RIGHT)

        return (
            pil_to_normalized_tensor(inp_img),
            pil_to_normalized_tensor(tgt_img),
            path.name,
        )
