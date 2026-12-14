"""Pix2Pix cGAN architecture: U-Net Generator, PatchGAN Discriminator, and loss."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


def init_weights(module: nn.Module, std: float = 0.02) -> None:
    """Initialize Conv and BatchNorm weights following Isola et al. (2017)."""
    classname = module.__class__.__name__
    if "Conv" in classname and hasattr(module, "weight") and module.weight is not None:
        nn.init.normal_(module.weight.data, 0.0, std)
    elif "BatchNorm" in classname and hasattr(module, "weight") and module.weight is not None:
        nn.init.normal_(module.weight.data, 1.0, std)
        nn.init.constant_(module.bias.data, 0.0)


class UNetDownBlock(nn.Module):
    """Encoder block: Conv(stride=2) -> optional BatchNorm -> LeakyReLU(0.2)."""

    def __init__(self, in_ch: int, out_ch: int, normalize: bool = True) -> None:
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=not normalize)
        ]
        if normalize:
            layers.append(nn.BatchNorm2d(out_ch))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNetUpBlock(nn.Module):
    """Decoder block: ConvTranspose(stride=2) -> BatchNorm -> optional Dropout -> ReLU."""

    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0) -> None:
        super().__init__()
        layers = [
            nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        layers.append(nn.ReLU(inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        return torch.cat([out, skip], dim=1)


class UNetGenerator(nn.Module):
    """7-level U-Net Generator with skip connections for 128x128 Pix2Pix."""

    def __init__(self, in_channels: int = 3, out_channels: int = 3, base_channels: int = 32) -> None:
        super().__init__()
        ngf = base_channels
        # Encoder: 128 -> 64 -> 32 -> 16 -> 8 -> 4 -> 2 -> 1
        self.down1 = UNetDownBlock(in_channels, ngf, normalize=False)
        self.down2 = UNetDownBlock(ngf, ngf * 2)
        self.down3 = UNetDownBlock(ngf * 2, ngf * 4)
        self.down4 = UNetDownBlock(ngf * 4, ngf * 8)
        self.down5 = UNetDownBlock(ngf * 8, ngf * 8)
        self.down6 = UNetDownBlock(ngf * 8, ngf * 8)
        self.down7 = UNetDownBlock(ngf * 8, ngf * 8, normalize=False)

        # Decoder with concatenated skip connections
        self.up1 = UNetUpBlock(ngf * 8, ngf * 8, dropout=0.5)
        self.up2 = UNetUpBlock(ngf * 16, ngf * 8, dropout=0.5)
        self.up3 = UNetUpBlock(ngf * 16, ngf * 8)
        self.up4 = UNetUpBlock(ngf * 16, ngf * 4)
        self.up5 = UNetUpBlock(ngf * 8, ngf * 2)
        self.up6 = UNetUpBlock(ngf * 4, ngf)

        self.final = nn.Sequential(
            nn.ConvTranspose2d(ngf * 2, out_channels, kernel_size=4, stride=2, padding=1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d1 = self.down1(x)
        d2 = self.down2(d1)
        d3 = self.down3(d2)
        d4 = self.down4(d3)
        d5 = self.down5(d4)
        d6 = self.down6(d5)
        d7 = self.down7(d6)

        u1 = self.up1(d7, d6)
        u2 = self.up2(u1, d5)
        u3 = self.up3(u2, d4)
        u4 = self.up4(u3, d3)
        u5 = self.up5(u4, d2)
        u6 = self.up6(u5, d1)
        return self.final(u6)


class PatchGANDiscriminator(nn.Module):
    """Conditional PatchGAN Discriminator classifying NxN image patches as real/fake."""

    def __init__(self, in_channels: int = 3, base_channels: int = 32) -> None:
        super().__init__()
        ndf = base_channels
        self.model = nn.Sequential(
            UNetDownBlock(in_channels * 2, ndf, normalize=False),   # 128 -> 64
            UNetDownBlock(ndf, ndf * 2),                             # 64 -> 32
            UNetDownBlock(ndf * 2, ndf * 4),                         # 32 -> 16
            nn.Conv2d(ndf * 4, ndf * 8, kernel_size=4, stride=1, padding=1, bias=False),  # 16 -> 15
            nn.BatchNorm2d(ndf * 8),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf * 8, 1, kernel_size=4, stride=1, padding=1),  # 15 -> 14
        )

    def forward(self, inp: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        paired = torch.cat([inp, target], dim=1)
        return self.model(paired)


class Pix2PixLoss:
    """Combined adversarial BCE + L1 reconstruction loss for Pix2Pix cGAN."""

    def __init__(self, lambda_l1: float = 100.0) -> None:
        self.lambda_l1 = lambda_l1
        self.bce = nn.BCEWithLogitsLoss()
        self.l1 = nn.L1Loss()

    def discriminator_loss(
        self,
        real_logits: torch.Tensor,
        fake_logits: torch.Tensor,
    ) -> torch.Tensor:
        real_loss = self.bce(real_logits, torch.ones_like(real_logits))
        fake_loss = self.bce(fake_logits, torch.zeros_like(fake_logits))
        return 0.5 * (real_loss + fake_loss)

    def generator_loss(
        self,
        fake_logits: torch.Tensor,
        fake_img: torch.Tensor,
        real_img: torch.Tensor,
    ) -> Tuple[torch.Tensor, float, float]:
        gan_loss = self.bce(fake_logits, torch.ones_like(fake_logits))
        l1_loss = self.l1(fake_img, real_img)
        total = gan_loss + self.lambda_l1 * l1_loss
        return total, gan_loss.item(), l1_loss.item()
