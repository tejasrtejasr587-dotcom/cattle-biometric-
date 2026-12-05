# ARCHITECTURAL DESIGN — Phase 4: Stage 2 Dual-Branch Feature Extraction

## 1. Data & Tensor Flow Map

### Input per sample:
- face_crop: [B, 3, 224, 224] float32 — preprocessed face ROI from YOLOv8
- muzzle_crop: [B, 3, 224, 224] float32 — preprocessed muzzle ROI (nostrils to lip line)

### Branch A (Face):
- EfficientNetV2-S backbone (timm) → [B, 1280, 7, 7] feature map
- Global Average Pooling → [B, 1280]
- L2 Normalize → [B, 1280] unit-norm embedding

### Branch B (Muzzle):
- EfficientNetV2-S backbone (timm) → [B, 1280, 7, 7] feature map
- SpatialAttention module → gated feature map [B, 1280, 7, 7]
- Global Average Pooling → [B, 1280] attended embedding
- L2 Normalize → [B, 1280] unit-norm embedding

### Loss Function (ArcFace/SubCenterArcFace):
- Input: [B, 1280] normalized features; labels: [B] cow_id indices
- Output: cross-entropy loss, modified logits [B, n_cows]

### Fusion (Stage 3, out of Phase 4 scope):
- cosine_similarity(face_emb, muzzle_emb) → S_face, S_muzzle
- S_final = 0.3 * S_muzzle + 0.7 * S_face (default; muzzle prioritized)
- Matched Cow_ID if S_final ≥ τ else "Unknown Cow"

## 2. API & Library Signatures (Pinned)

| Library | Version | Key Import | Key Signature |
|---------|---------|------------|---------------|
| **torch** | 2.3.0 | `import torch; import torch.nn as nn` | `torch.nn.Module()`; `torch.optim.AdamW(params, lr=1e-4, weight_decay=1e-2)`; `torch.cuda.amp.autocast()`; `torch.cuda.grad_scaler()` |
| **timm** | 1.0.9 | `import timm; model = timm.create_model('efficientnet_v2_s', pretrained=True, num_classes=512)` | Returns nn.Module; output [B, 512] if num_classes=512 |
| **pytorch-metric-learning** | 2.1.0 | `from pytorch_metric_learning.losses import ArcFaceLoss, SubCenterArcFaceLoss` | `ArcFaceLoss(512, n_cows, m=0.5, s=30.0)`; `loss(features, labels)` |
| **albumentations** | 1.4.2 | `from albumentations import Compose; from albumentations.pytorch import ToTensorV2` | `A.Compose([...])`; `ToTensorV2()` |
| **ultralytics** | 8.3.x | `from ultralytics import YOLO` | `model = YOLO('yolov8n.pt')`; `results = model(image)` |

## 3. Failure-Mode & Edge-Case Audit (≥4 Items)

| # | Failure Mode | Prevention in Design |
|---|-------------|----------------------|
| **1** | **NaN/Inf gradients under AMP** | - `torch.cuda.amp.autocast()` + `torch.cuda.grad_scaler()` for backward pass<br>- `torch.nancheck(loss, 'loss')` in training loop<br>- Gradient clipping: `torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)` |
| **2** | **SpatialAttention with batch_size = 1** | - Use adaptive pooling and LayerNorm that handles single samples<br>- No batch-statistics-dependent layers (no BN without eps adjustment) |
| **3** | **Identity leakage across splits** | - Open-Set Identity-Disjoint Splitting enforced in Phase 2 (proven zero overlap)<br>- All images of same cow go to one split only |
| **4** | **ArcFace loss NaN with unseen classes** | - Initialize ArcFace weight to unit norm<br>- Use `cosine_similarity` with `clamp(0, 1)` for sin(theta) computation<br>- Easy margin fallback if cos(theta_m) < 0 |
| **5** | **Muzzle crop with no detection** | - Return structured RECAPTURE_REQUIRED status<br>- Dynamic weight adjustment: w1↓, w2↑ when muzzle confidence low |
| **6** | **NaN in L2-normalized embeddings** | - Use `F.normalize(embed, p=2, dim=1, eps=1e-5)` with explicit eps<br>- Check for NaN after normalization: `assert not torch.isnan(norms).any()` |
| **7** | **Learning rate too high → divergence** | - Cosine annealing schedule: `lr_max * (1 + cos(epoch/epochs * pi)) / 2`<br>- Warmup period for first few epochs |
| **8** | **Checkpoint corruption** | - Use `torch.save({...}, path)` with epoch, step, optimizer state, RNG state<br>- Load with `map_location=device` for CPU/GPU flexibility |

## 4. Tensor Flow Trace

```
Input: face_crop [B,3,224,224] → Branch A backbone → GAP → [B,1280] → L2 normalize → [B,1280] unit-norm
       muzzle_crop [B,3,224,224] → Branch B backbone → GAP → [B,1280] → SpatialAttention → multiply → GAP → [B,1280] → L2 normalize → [B,1280] attended

ArcFace Loss:
  features [B,1280] → linear → [B,n_cows] cosine sims → add angular margin m=0.5 → scale s=30.0 → cross-entropy loss → logits [B,n_cows]

Optimizer: AdamW lr=1e-4, weight_decay=1e-2
LR schedule: cosine annealing with warmup
AMP: autocast + grad_scaler → guaranteed finite loss
```