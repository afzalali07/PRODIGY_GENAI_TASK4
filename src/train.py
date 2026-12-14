"""Train Pix2Pix cGAN (U-Net Generator + PatchGAN Discriminator) on paired facades."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader

from dataset import PairedImageDataset, normalized_tensor_to_pil
from generate_dataset import build_paired_dataset
from models import PatchGANDiscriminator, Pix2PixLoss, UNetGenerator, init_weights

TASK_DIR = Path(__file__).resolve().parent.parent


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_psnr(fake: torch.Tensor, real: torch.Tensor) -> float:
    """Compute PSNR (dB) on images mapped from [-1, 1] to [0, 1]."""
    fake_01 = (fake.clamp(-1.0, 1.0) + 1.0) * 0.5
    real_01 = (real.clamp(-1.0, 1.0) + 1.0) * 0.5
    mse = torch.mean((fake_01 - real_01) ** 2).item()
    if mse < 1e-10:
        return 100.0
    return 10.0 * math.log10(1.0 / mse)


def build_grid(
    rows_imgs: List[List[Image.Image]],
    col_headers: List[str],
    row_labels: List[str] | None = None,
    padding: int = 8,
) -> Image.Image:
    """Build a labeled grid of uniform-size PIL images."""
    num_rows = len(rows_imgs)
    num_cols = len(col_headers)
    cell_w, cell_h = rows_imgs[0][0].size
    header_h = 26
    left_w = 88 if row_labels else 0

    canvas_w = left_w + num_cols * cell_w + (num_cols + 1) * padding
    canvas_h = header_h + num_rows * cell_h + (num_rows + 1) * padding
    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(18, 22, 30))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    for c_idx, title in enumerate(col_headers):
        x = left_w + padding + c_idx * (cell_w + padding)
        draw.text((x + 4, 6), title, fill=(235, 240, 248), font=font)

    for r_idx, imgs in enumerate(rows_imgs):
        y = header_h + padding + r_idx * (cell_h + padding)
        if row_labels:
            draw.text((8, y + cell_h // 2 - 6), row_labels[r_idx], fill=(200, 210, 225), font=font)
        for c_idx, img in enumerate(imgs):
            x = left_w + padding + c_idx * (cell_w + padding)
            canvas.paste(img, (x, y))

    return canvas


@torch.no_grad()
def evaluate_validation(
    generator: UNetGenerator,
    val_loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    """Compute mean L1 error and PSNR across the held-out validation split."""
    generator.eval()
    total_l1 = 0.0
    total_psnr = 0.0
    count = 0

    for inp, tgt, _ in val_loader:
        inp = inp.to(device)
        tgt = tgt.to(device)
        fake = generator(inp)
        batch_n = inp.size(0)
        total_l1 += torch.nn.functional.l1_loss(fake, tgt).item() * batch_n
        total_psnr += compute_psnr(fake, tgt) * batch_n
        count += batch_n

    return {
        "val_l1": total_l1 / max(count, 1),
        "val_psnr": total_psnr / max(count, 1),
    }


def train(args: argparse.Namespace) -> None:
    """Train Pix2Pix cGAN and save best generator, metrics, and visual grids."""
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not (args.data_dir / "train").exists() or not (args.data_dir / "val").exists():
        build_paired_dataset(
            out_dir=args.data_dir,
            train_count=120,
            val_count=20,
            size=args.image_size,
            seed=args.seed,
        )

    train_ds = PairedImageDataset(args.data_dir / "train", image_size=args.image_size, augment=True)
    val_ds = PairedImageDataset(args.data_dir / "val", image_size=args.image_size, augment=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    generator = UNetGenerator(base_channels=args.base_channels).to(device)
    discriminator = PatchGANDiscriminator(base_channels=args.base_channels).to(device)
    generator.apply(init_weights)
    discriminator.apply(init_weights)

    criterion = Pix2PixLoss(lambda_l1=args.lambda_l1)
    opt_g = torch.optim.Adam(generator.parameters(), lr=args.lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=args.lr, betas=(0.5, 0.999))

    args.model_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.model_dir / "pix2pix_generator.pt"

    # Fixed validation samples for epoch progression tracking
    probe_indices = [0, 1, 2]
    probe_inputs = torch.stack([val_ds[i][0] for i in probe_indices]).to(device)
    probe_targets = [normalized_tensor_to_pil(val_ds[i][1]) for i in probe_indices]
    probe_inp_pils = [normalized_tensor_to_pil(val_ds[i][0]) for i in probe_indices]

    snapshot_epochs = sorted({1, max(1, args.epochs // 3), max(1, (2 * args.epochs) // 3), args.epochs})
    snapshots: Dict[int, List[Image.Image]] = {}

    best_val_l1 = float("inf")
    history: List[Dict[str, float]] = []
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        generator.train()
        discriminator.train()
        ep_start = time.time()
        sum_d = 0.0
        sum_g = 0.0
        sum_gan = 0.0
        sum_l1 = 0.0

        for inp, tgt, _ in train_loader:
            inp = inp.to(device)
            tgt = tgt.to(device)

            # 1. Update Discriminator: real vs fake pairs
            opt_d.zero_grad()
            with torch.no_grad():
                fake_detached = generator(inp)
            real_logits = discriminator(inp, tgt)
            fake_logits = discriminator(inp, fake_detached)
            d_loss = criterion.discriminator_loss(real_logits, fake_logits)
            d_loss.backward()
            opt_d.step()

            # 2. Update Generator: fool Discriminator + L1 closeness to ground truth
            opt_g.zero_grad()
            fake_img = generator(inp)
            fake_logits_for_g = discriminator(inp, fake_img)
            g_loss, gan_val, l1_val = criterion.generator_loss(fake_logits_for_g, fake_img, tgt)
            g_loss.backward()
            opt_g.step()

            sum_d += d_loss.item()
            sum_g += g_loss.item()
            sum_gan += gan_val
            sum_l1 += l1_val

        steps = max(len(train_loader), 1)
        val_stats = evaluate_validation(generator, val_loader, device)
        ep_time = time.time() - ep_start

        record = {
            "epoch": epoch,
            "d_loss": round(sum_d / steps, 4),
            "g_total_loss": round(sum_g / steps, 4),
            "g_gan_loss": round(sum_gan / steps, 4),
            "g_l1_loss": round(sum_l1 / steps, 4),
            "val_l1": round(val_stats["val_l1"], 4),
            "val_psnr": round(val_stats["val_psnr"], 2),
            "epoch_seconds": round(ep_time, 2),
        }
        history.append(record)

        if epoch == 1 or epoch % 3 == 0 or epoch == args.epochs:
            print(
                f"[Epoch {epoch:02d}/{args.epochs}] "
                f"D={record['d_loss']:.4f} | G={record['g_total_loss']:.4f} "
                f"(L1={record['g_l1_loss']:.4f}) | val_L1={record['val_l1']:.4f} | "
                f"val_PSNR={record['val_psnr']:.2f} dB | {ep_time:.1f}s",
                flush=True,
            )

        if val_stats["val_l1"] < best_val_l1:
            best_val_l1 = val_stats["val_l1"]
            torch.save(
                {
                    "state_dict": generator.state_dict(),
                    "image_size": args.image_size,
                    "base_channels": args.base_channels,
                    "epoch": epoch,
                    "val_l1": record["val_l1"],
                    "val_psnr": record["val_psnr"],
                },
                ckpt_path,
            )

        if epoch in snapshot_epochs:
            generator.eval()
            with torch.no_grad():
                preds = generator(probe_inputs)
            snapshots[epoch] = [normalized_tensor_to_pil(preds[i]) for i in range(len(probe_indices))]

    total_time = time.time() - start_time

    # Reload best generator for final validation comparison grid
    best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    generator.load_state_dict(best_ckpt["state_dict"])
    generator.eval()

    # Build epoch progression grid
    prog_headers = ["Input Map", *[f"Epoch {ep}" for ep in snapshot_epochs], "Ground Truth"]
    prog_rows: List[List[Image.Image]] = []
    for i in range(len(probe_indices)):
        row = [probe_inp_pils[i], *[snapshots[ep][i] for ep in snapshot_epochs], probe_targets[i]]
        prog_rows.append(row)
    prog_grid = build_grid(
        prog_rows,
        col_headers=prog_headers,
        row_labels=[f"Val #{i + 1}" for i in probe_indices],
    )
    prog_grid.save(args.output_dir / "pix2pix_epoch_progression.png")

    # Build final 5-sample validation comparison grid
    val_sample_count = min(5, len(val_ds))
    val_rows: List[List[Image.Image]] = []
    val_row_labels: List[str] = []
    with torch.no_grad():
        for idx in range(val_sample_count):
            inp_t, tgt_t, fname = val_ds[idx]
            pred_t = generator(inp_t.unsqueeze(0).to(device)).squeeze(0)
            val_rows.append(
                [
                    normalized_tensor_to_pil(inp_t),
                    normalized_tensor_to_pil(pred_t),
                    normalized_tensor_to_pil(tgt_t),
                ]
            )
            val_row_labels.append(fname.replace(".png", ""))

    val_grid = build_grid(
        val_rows,
        col_headers=["Input Semantic Map", "Pix2Pix Generated", "Ground Truth"],
        row_labels=val_row_labels,
    )
    val_grid.save(args.output_dir / "pix2pix_val_comparison.png")

    summary = {
        "architecture": "Pix2Pix (7-level U-Net Generator + PatchGAN Discriminator)",
        "device": str(device),
        "train_pairs": len(train_ds),
        "val_pairs": len(val_ds),
        "image_size": args.image_size,
        "base_channels": args.base_channels,
        "generator_params": sum(p.numel() for p in generator.parameters()),
        "discriminator_params": sum(p.numel() for p in discriminator.parameters()),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "lambda_l1": args.lambda_l1,
        "best_epoch": int(best_ckpt["epoch"]),
        "best_val_l1": float(best_ckpt["val_l1"]),
        "best_val_psnr": float(best_ckpt["val_psnr"]),
        "total_training_seconds": round(total_time, 2),
        "history": history,
    }
    metrics_path = args.output_dir / "training_metrics.json"
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"\nBest Pix2Pix checkpoint: epoch {best_ckpt['epoch']} | "
        f"val_L1={best_ckpt['val_l1']:.4f} | val_PSNR={best_ckpt['val_psnr']:.2f} dB"
    )
    print(f"Saved checkpoint to: {ckpt_path}")
    print(f"Saved metrics & visual grids to: {args.output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Pix2Pix cGAN on paired facades.")
    parser.add_argument("--data-dir", type=Path, default=TASK_DIR / "data")
    parser.add_argument("--model-dir", type=Path, default=TASK_DIR / "models")
    parser.add_argument("--output-dir", type=Path, default=TASK_DIR / "outputs")
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--base-channels", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lambda-l1", type=float, default=100.0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
