# Transformer-based Pollen Particle Classifier

Python implementation of:

> **"A transformer-based network for pollen particle classification"**  
> Dezhong Xu, Jianqiang Li — Beijing University of Technology  
> IEEE MLBDBI 2022

---
The Authors of this repository hold no rights to this work, this is merely an implementation of the cited work.
## Architecture

```
Image  ─►  DenseNet-121 ─► 1×1 conv ─► spatial tokens ─┐
                                                          ├─► TAM ─► Linear ─► Softmax
Text   ─►  BERT          ─► [CLS] vec ─► Linear ─────────┘
(region, month)
```

| Component | Role |
|-----------|------|
| **BERT** (`bert-base-uncased`) | Encodes spatio-temporal text ("Changping, May") |
| **DenseNet-121** | Extracts visual features from microscope crops |
| **TAM** (Transformer Aggregation Module) | Cross-modal fusion via encoder-decoder transformer |
| **Softmax head** | Classifies into 7 pollen species |

The key insight of the paper: adding **region + month** text context alongside the image
reduces misclassification caused by species that only appear in specific locations and seasons
(e.g. Artemisia in Changping in January/February, not December).

---

## 7 Pollen Classes

| Class | Samples | Key feature |
|-------|---------|-------------|
| Artemisia | 1765 | Spherical, 26–25 µm, three-lobed polar view |
| Chenopodiaceae | 1394 | Spherical, 20–30 µm, evenly distributed round holes |
| Cupressaceae | 1100 | Spherical ~36 µm, sparse surface particles |
| Pinaceae | 717 | 67–95 µm, two well-developed air pockets |
| Moraceae | 315 | ~16 µm, three inconspicuous granular decorations |
| Salicaceae_Salix | 179 | Oblong, reticular surface patterns |
| Gramineae | 149 | Round, three-lobed opposing view |

---

## Files

```
pollen_classifier/
  model.py          ← PollenClassifier, TAM, TextEncoder, VisualEncoder
  dataset.py        ← PollenDataset, SyntheticPollenDataset, transforms
  train.py          ← training loop (Adam optimiser, cosine LR)
  predict.py        ← single-image inference with confidence bars
  test_model.py     ← unit tests (no real images needed)
  requirements.txt
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run unit tests (smoke-test, no GPU/images needed)
```bash
python test_model.py
```

### 3. Train on synthetic data
```bash
python train.py --synthetic --epochs 5 --batch_size 4
```

### 4. Train on real data

Organise your dataset as:
```
data/
  Artemisia/
    img_001.jpg
    img_001.json   ← {"region": "Changping", "month": "Feb"}
  Chenopodiaceae/
    ...
```

Then:
```bash
python train.py \
    --data_root ./data \
    --epochs 50 \
    --batch_size 16 \
    --lr 1e-4
```

### 5. Inference
```bash
python predict.py \
    --image ./sample.jpg \
    --region Changping \
    --month May \
    --checkpoint ./checkpoints/best_model.pt
```

---

## Reported Results (Table III)

| Method | Accuracy | F-measure |
|--------|----------|-----------|
| Unimodal DenseNet | 0.9033 | 0.9032 |
| Visual-BERT | 0.9130 | 0.9131 |
| Pixel-BERT | 0.9130 | 0.9132 |
| **According to Authors of this implementation (TAM)** | **0.9311** | **0.9312** |

---

## Key Hyperparameters

| Parameter | Default | Notes |
|-----------|---------|-------|
| `d_model` | 256 | Shared projection dimension |
| `nhead` | 8 | Multi-head attention heads |
| `encoder_layers` | 2 | TAM encoder depth |
| `decoder_layers` | 2 | TAM decoder depth |
| `num_queries` | 16 | Learnable object queries |
| `lr` | 1e-4 | Adam, fixed (as in paper) |
| `batch_size` | 16 | |
