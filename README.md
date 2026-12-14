# Task 4: Image-to-Image Translation with cGAN (Pix2Pix)

PyTorch implementation of **Pix2Pix** (*Image-to-Image Translation with Conditional Adversarial Networks*, Isola et al., 2017), translating color-coded **semantic facade layout maps** into **shaded architectural facades**.

## Folder Structure

```text

├── data/
│   ├── train/                         # 120 paired [semantic_map | facade_render] PNGs (256x128)
│   └── val/                           # 20 held-out validation pairs
├── src/
│   ├── __init__.py
│   ├── generate_dataset.py            # Synthetic paired facade layout -> render generator
│   ├── dataset.py                     # PairedImageDataset normalizing pairs to [-1, 1]
│   ├── models.py                      # 7-level UNetGenerator, PatchGANDiscriminator, Pix2PixLoss
│   ├── train.py                       # Adversarial + L1 training loop & visual grid generator
│   └── translate.py                   # CLI inference on unseen semantic layout maps
├── tests/
│   └── test_task4.py                  # Unit tests for U-Net shapes, PatchGAN logits, losses, dataset
├── outputs/
│   ├── pix2pix_val_comparison.png     # Unseen validation results: Input | Pix2Pix | Ground Truth
│   ├── pix2pix_epoch_progression.png  # Visual progression across Epochs 1, 6, 12, and 18
│   ├── translated_sample.png          # CLI single-image translation sample
│   └── training_metrics.json          # Epoch-by-epoch G/D losses, val L1, and val PSNR
├── Task_4_Pix2Pix_cGAN.ipynb
├── requirements.txt
└── README.md
```

## Architecture & Training Summary

- **Generator (`UNetGenerator`, `5,886,411` parameters)**: 7-level encoder-decoder U-Net (`128×128` → `1×1` bottleneck → `128×128`) with skip connections, dropout (`0.5`) on upper decoder blocks, and `Tanh` output.
- **Discriminator (`PatchGANDiscriminator`, `393,145` parameters)**: Conditional PatchGAN taking concatenated `[input, target_or_fake]` (`6` channels) and outputting a `14×14` patch validity logit map.
- **Objective (`Pix2PixLoss`)**: $\mathcal{L}_G = \mathcal{L}_{\text{cGAN}} + \lambda \mathcal{L}_{L1}$ with $\lambda = 100.0$, trained with Adam (`lr=3e-4`, $\beta_1=0.5, \beta_2=0.999$) for `18` epochs (`342.08s` total on CPU).

### Observed Validation Progress (`outputs/training_metrics.json`)

| Epoch | Discriminator Loss | Generator L1 Loss | Validation L1 | Validation PSNR |
| ---: | ---: | ---: | ---: | ---: |
| `1` | `0.4841` | `0.3124` | `0.3375` | `14.03 dB` |
| `6` | `0.5437` | `0.1383` | `0.1429` | `19.40 dB` |
| `12` | `0.1816` | `0.1308` | `0.1430` | `19.23 dB` |
| `17` *(Best)* | `0.4846` | `0.1168` | **`0.1312`** | **`19.77 dB`** |

## Visual Results

- **Validation Comparison (`outputs/pix2pix_val_comparison.png`)**:
  ![Pix2Pix Validation Comparison](outputs/pix2pix_val_comparison.png)
- **Epoch Progression (`outputs/pix2pix_epoch_progression.png`)**:
  ![Pix2Pix Epoch Progression](outputs/pix2pix_epoch_progression.png)

> **Note on model weights:** `models/` is excluded via `.gitignore`. Running `train.py` reproduces `models/pix2pix_generator.pt`.

## How to Run

1. **Install dependencies:**
   ```bash
   pip install -r "requirements.txt"
   ```

2. **Train Pix2Pix cGAN (automatically generates paired dataset if missing):**
   ```bash
   python "src/train.py" --epochs 18 --base-channels 24 --batch-size 8 --lr 3e-4
   ```

3. **Translate an unseen semantic facade layout:**
   ```bash
   python "src/translate.py" --input "data/val/facade_001.png" --output "outputs/translated_sample.png"
   ```

4. **Run unit tests:**
   ```bash
   python -m unittest discover -s "tests" -v
   ```
