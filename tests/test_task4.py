"""Unit tests for Task 4 Pix2Pix U-Net, PatchGAN, losses, and paired dataset."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import torch

TASK_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = TASK_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dataset import PairedImageDataset, normalized_tensor_to_pil, pil_to_normalized_tensor  # noqa: E402
from generate_dataset import build_paired_dataset  # noqa: E402
from models import PatchGANDiscriminator, Pix2PixLoss, UNetGenerator  # noqa: E402


class TestPix2PixArchitecture(unittest.TestCase):
    """Verify Pix2Pix Generator/Discriminator shapes and loss behavior."""

    def test_unet_generator_preserves_shape_and_range(self) -> None:
        gen = UNetGenerator(base_channels=16)
        gen.eval()
        x = torch.randn(2, 3, 128, 128)
        with torch.no_grad():
            out = gen(x)
        self.assertEqual(tuple(out.shape), (2, 3, 128, 128))
        self.assertGreaterEqual(float(out.min()), -1.0)
        self.assertLessEqual(float(out.max()), 1.0)

    def test_patchgan_discriminator_outputs_patch_grid(self) -> None:
        disc = PatchGANDiscriminator(base_channels=16)
        inp = torch.randn(2, 3, 128, 128)
        tgt = torch.randn(2, 3, 128, 128)
        logits = disc(inp, tgt)
        self.assertEqual(tuple(logits.shape), (2, 1, 14, 14))

    def test_pix2pix_losses_are_positive_scalars(self) -> None:
        loss_fn = Pix2PixLoss(lambda_l1=100.0)
        real_logits = torch.ones(2, 1, 14, 14)
        fake_logits = torch.zeros(2, 1, 14, 14)
        d_loss = loss_fn.discriminator_loss(real_logits, fake_logits)
        self.assertGreater(float(d_loss), 0.0)

        fake_img = torch.zeros(2, 3, 128, 128)
        real_img = torch.ones(2, 3, 128, 128)
        g_total, gan_v, l1_v = loss_fn.generator_loss(fake_logits, fake_img, real_img)
        self.assertAlmostEqual(l1_v, 1.0, places=5)
        self.assertGreater(float(g_total), gan_v)


class TestPairedDataset(unittest.TestCase):
    """Verify paired facade generation, tensor normalization, and dataset loading."""

    def test_paired_generation_and_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            build_paired_dataset(tmp_path, train_count=3, val_count=1, size=128, seed=7)
            ds = PairedImageDataset(tmp_path / "train", image_size=128, augment=False)
            self.assertEqual(len(ds), 3)

            inp, tgt, name = ds[0]
            self.assertTrue(name.endswith(".png"))
            self.assertEqual(tuple(inp.shape), (3, 128, 128))
            self.assertEqual(tuple(tgt.shape), (3, 128, 128))
            self.assertGreaterEqual(float(inp.min()), -1.0)
            self.assertLessEqual(float(tgt.max()), 1.0)

            pil_img = normalized_tensor_to_pil(tgt)
            roundtrip = pil_to_normalized_tensor(pil_img)
            self.assertEqual(tuple(roundtrip.shape), (3, 128, 128))


if __name__ == "__main__":
    unittest.main()
