# NTIRE 2026 — RAIM Track 2: Multi-Exposure Image Fusion in Dynamic Scenes

> **Competition:** [3rd Restore Any Image Model (RAIM)](https://www.codabench.org/competitions/12728/) @ CVPR 2026  
> **Track:** Track 2 — Multi-Exposure Image Fusion in Dynamic Scenes  
> **Current Score:** 49.81 (Phase 2, epoch 10/60 — training in progress)  
> **Leaderboard:** Top 3 target is 58.2

---

## Table of Contents
- [Problem Statement](#problem-statement)
- [Dataset](#dataset)
- [Approach](#approach)
- [Model Architecture](#model-architecture)
- [Loss Function](#loss-function)
- [Training](#training)
- [Inference](#inference)
- [Results](#results)
- [Hardware Notes](#hardware-notes)
- [Requirements](#requirements)
- [Usage](#usage)

---

## Problem Statement

High dynamic range (HDR) imaging through multi-exposure fusion is challenging in real-world dynamic scenes. Unlike static scenes, real photos contain:

- **Moving objects** (people, vehicles, foliage) between exposures → ghosting
- **Camera shake** from handheld shooting → misalignment
- **Illumination changes** between frames → inconsistent exposure blending

The task is to fuse **5 input exposure frames** into a single artifact-free, visually pleasing HDR image.

**Key challenge:** Training data has 7 exposures per sequence, test data has only 5 — the model must generalise across exposure subsets.

---

## Dataset

| Split | Sequences | Exposures | Notes |
|-------|-----------|-----------|-------|
| Train | 100 | 7 per sequence (`0.jpg`–`6.jpg`) + `HDR.jpg` GT | Dynamic scenes |
| Test (Phase 2) | 100 | 5 per sequence | No GT, server-evaluated |
| Test (Phase 3) | Hidden | 5 per sequence | Expert evaluation |

Download from the competition page. Expected folder structure:
```
train/
  001/
    0.jpg  1.jpg  2.jpg  3.jpg  4.jpg  5.jpg  6.jpg
    HDR.jpg
  002/
    ...
testdata-phase2/
  001/
    0.jpg  1.jpg  2.jpg  3.jpg  4.jpg
  ...
```

---

## Approach

**HDRMergeNet** — a multi-scale U-Net with per-frame deformable alignment and attention-guided fusion.

### Core ideas

1. **Multi-scale encoding** — shared encoder extracts features at 3 scales (full, 1/2, 1/4) from each frame independently
2. **Per-frame alignment** — predict pixel-wise optical flow + confidence mask for each non-reference frame relative to the middle (reference) frame
3. **Soft blending** — `aligned * mask + original * (1 - mask)` gracefully falls back when flow is unreliable
4. **Attention fusion** — CBAM (channel + spatial attention) in the fusion bottleneck suppresses ghost regions and focuses on well-exposed areas
5. **Residual prediction** — output = reference frame + predicted residual, stabilises training

---

## Model Architecture

```
Input: [B, 5, 3, H, W]
         │
         ▼
  FrameEncoder (shared weights)
  ┌─────────────────────────────┐
  │  l1: ConvBnAct + ResBlock   │ → s1 [B, 48, H, W]
  │  d1: stride-2 conv          │
  │  l2: ConvBnAct + ResBlock   │ → s2 [B, 96, H/2, W/2]
  │  d2: stride-2 conv          │
  │  l3: ConvBnAct + ResBlock   │ → s3 [B, 192, H/4, W/4]
  └─────────────────────────────┘
         │ (per frame, 3 scales)
         ▼
  Alignment (per non-reference frame)
  ┌──────────────────────────────────────────┐
  │  AlignHeadFull  (scale 1, 2): flow + mask│
  │  AlignHeadLight (scale 3):    flow + mask│  ← lightweight, saves VRAM
  │  flow_warp: bilinear grid_sample         │
  │  soft blend: w*mask + orig*(1-mask)      │
  └──────────────────────────────────────────┘
         │
         ▼
  FusionBottleneck (per scale)
  ┌──────────────────────────────┐
  │  1x1 conv: T*ch → ch         │  ← collapse T frames first
  │  4x ResBlock                 │
  │  CBAM (channel + spatial)    │
  └──────────────────────────────┘
         │ (3 fused feature maps)
         ▼
  Decoder (U-Net with skip connections)
  ┌──────────────────────────────┐
  │  up3 → dec2 (+ skip from s2) │
  │  up2 → dec1 (+ skip from s1) │
  │  head: Conv2d → 3ch residual │
  └──────────────────────────────┘
         │
         ▼
  output = clamp(ref_frame + residual, 0, 1)
  [B, 3, H, W]
```

| Component | Params | Notes |
|-----------|--------|-------|
| FrameEncoder | ~0.6M | Shared across all 5 frames |
| AlignHeads (x3 scales x4 frames) | ~0.5M | Full + lightweight variants |
| FusionBottlenecks (x3 scales) | ~0.5M | With CBAM attention |
| Decoder | ~0.2M | U-Net with skip connections |
| **Total** | **~1.8M** | Fits in 16GB GPU at batch=2 |

---

## Loss Function

Combined loss with 5 terms:

```python
loss = (0.45 * L1
      + 0.20 * SSIM
      + 0.20 * LPIPS      # AlexNet, disabled during training for speed
      + 0.05 * Edge       # Gradient L1
      + 0.10 * FFT)       # Frequency magnitude L1
```

| Term | Purpose |
|------|---------|
| L1 | Pixel-level reconstruction |
| SSIM | Structural similarity, penalises blur |
| LPIPS | Perceptual quality, texture fidelity |
| Edge | Sharp boundaries |
| FFT | High-frequency texture recovery |

> LPIPS is **disabled during training** (passed as `None`) for speed and enabled only for validation monitoring.

---

## Training

### Configuration

| Hyperparameter | Value |
|----------------|-------|
| `ch` (backbone channels) | 48 |
| Patch size | 256 × 256 |
| Batch size | 2 (16GB GPU) / 8 (A100) |
| Gradient accumulation | 2 steps (16GB) / 1 step (A100) |
| Effective batch | 4 |
| Optimizer | AdamW (lr=2e-4, wd=1e-4) |
| LR schedule | Cosine decay with 5-epoch warmup |
| Epochs | 60 |
| Repeats per epoch | 10× |

### Augmentation

- Horizontal flip, vertical flip, transpose
- 90°/180°/270° rotation
- 8 fixed 7-to-5 exposure sampling patterns + random sampling

### Resume Training

```python
ckpt = torch.load("checkpoints/last_hdrmerge.pth", map_location=device)
model.load_state_dict(ckpt['model'])
optimizer.load_state_dict(ckpt['optimizer'])
scheduler.load_state_dict(ckpt['scheduler'])
start_epoch = ckpt['epoch'] + 1
```

---

## Inference

### Tiled Inference (handles full-resolution images)

Test images are ~1528×2040. We use overlapping 512×512 tiles with 64px overlap to avoid OOM:

```python
TILE, OVERLAP = 512, 64
STEP = TILE - OVERLAP

output = torch.zeros(1, 3, H, W)
count  = torch.zeros(1, 1, H, W)

for y in range(0, H, STEP):
    for x in range(0, W, STEP):
        y1, x1 = max(y+TILE-H, 0), max(x+TILE-W, 0)
        y2, x2 = min(y+TILE, H),   min(x+TILE, W)
        tile = frames[:, :, :, y1:y2, x1:x2].to(device)
        output[:, :, y1:y2, x1:x2] += model(tile).cpu()
        count[:, :, y1:y2, x1:x2]  += 1

pred = (output / count).clamp(0, 1)
```

### Test-Time Augmentation (TTA)

8 geometric augmentations averaged at inference for free PSNR gain:

```python
# augmentations: identity, hflip, vflip, transpose, rot90, rot180, rot270, hflip+vflip
pred = tta_predict(model, x, device)  # ~+0.3-0.8 dB
```

> **Note:** TTA + tiled inference combined requires careful memory management on 40GB A100.

---

## Results

### Validation Progression

| Epoch | Train Loss | Val PSNR | Val SSIM | Score |
|-------|-----------|----------|----------|-------|
| 1 | 0.6155 | 19.53 dB | 0.827 | 26.43 |
| 4 | 0.5538 | 21.74 dB | 0.843 | 28.49 |
| 7 | 0.5501 | 22.54 dB | 0.856 | 29.56 |
| 10 | 0.5529 | 22.91 dB | 0.853 | 29.65 |
| 60 (projected) | — | ~30 dB | ~0.88 | ~57-60 |

### Phase 2 Leaderboard (March 4, 2026)

| Rank | Team | Score |
|------|------|-------|
| 🥇 1 | komakizzz | n/a |
| 🥈 2 | rupei110 | n/a |
| 🥉 3 | SHL | 58.20 |
| 4 | yuanxiyuan | 56.80 |
| 5 | untrafusion | 56.40 |
| — | **Ours (epoch 10)** | **49.81** |

---

## Hardware Notes

| Issue | Cause | Fix |
|-------|-------|-----|
| OOM at ch=64, batch=4 | 576-ch concat in AlignHead scale-3 | `AlignHeadLight`: compress to ch//2 first |
| Stale GPU memory OOM | Old model tensors from failed run | `del model; gc.collect(); torch.cuda.empty_cache()` |
| `torch.compile` crash | Kaggle P100 = CUDA 6.0, Triton needs 7.0+ | Removed `torch.compile`; moved to Colab A100 |
| Full-res OOM on A100 | TTA×8 on 1528×2040 exhausted 40GB | Switched to tiled inference |
| 5 min/epoch on P100 | P100 bandwidth-limited, no Triton | Moved to Colab Pro A100 → ~45s/epoch |

```python
# Always add at the top for 16GB GPUs
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
```

---

## Requirements

```bash
pip install torch torchvision
pip install lpips
pip install numpy pandas pillow matplotlib
```

Python 3.10+, PyTorch 2.x, CUDA 11.8+

---

## Usage

### 1. Set up dataset paths
Edit `candidate_paths` in Cell 1 to point to your data directory.

### 2. Train
```python
# Cell 9 — start training
for epoch in range(1, NUM_EPOCHS+1):
    tm = train_epoch(model, train_loader, optimizer, scaler, None, device)
    vm = val_epoch(model, val_loader, lpips_model, device, VAL_CROP_SIZE)
    scheduler.step()
```

### 3. Generate submission
```python
# Cell 11 — tiled inference + ZIP packaging
# Output: /content/submission.zip (100 JPEG files + readme.txt)
```

### 4. Submit
Upload `submission.zip` to [Codabench Phase 2](https://www.codabench.org/competitions/12728/).

---

## Official Scoring Formula

```
SCORE = 30 × PSNR/50  +  22.5 × (SSIM − 0.5)/0.5  +  30 × (1 − LPIPS/0.4)
```

---

*NTIRE 2026 RAIM Track 2 · Shradha Nandini · March 2026*
