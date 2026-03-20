"""
Unit tests — verify shapes and forward passes without real data.
Run: python test_model.py
"""

import torch
from transformers import BertTokenizer

from model import (
    PositionalEncoding,
    TextEncoder,
    VisualEncoder,
    TransformerAggregationModule,
    PollenClassifier,
)
from dataset import SyntheticPollenDataset, build_dataloaders, POLLEN_CLASSES

BERT = "bert-base-uncased"
DEVICE = torch.device("cpu")
B = 2          # batch size
D = 64         # small d_model for speed
NUM_CLS = 7


def test_positional_encoding():
    pe = PositionalEncoding(d_model=D)
    x = torch.zeros(B, 10, D)
    out = pe(x)
    assert out.shape == (B, 10, D), f"Got {out.shape}"
    print("✓ PositionalEncoding")


def test_visual_encoder():
    enc = VisualEncoder(out_dim=D, pretrained=False).to(DEVICE)
    img = torch.rand(B, 3, 224, 224)
    z = enc(img)
    # spatial tokens: 224/32 = 7, so 7*7 = 49 tokens
    assert z.shape[0] == B and z.shape[2] == D, f"Got {z.shape}"
    print(f"✓ VisualEncoder  output: {z.shape}")


def test_tam():
    tam = TransformerAggregationModule(
        d_model=D, nhead=4, num_encoder_layers=1, num_decoder_layers=1,
        dim_feedforward=128, num_queries=8
    ).to(DEVICE)
    vis = torch.rand(B, 49, D)
    txt = torch.rand(B, D)
    out = tam(vis, txt)
    assert out.shape == (B, D), f"Got {out.shape}"
    print(f"✓ TAM  output: {out.shape}")


def test_full_model():
    print("Loading tokenizer (may download ~500 KB) …")
    tokenizer = BertTokenizer.from_pretrained(BERT)

    model = PollenClassifier(
        num_classes=NUM_CLS,
        bert_name=BERT,
        d_model=D,
        nhead=4,
        num_encoder_layers=1,
        num_decoder_layers=1,
        dim_feedforward=128,
        num_queries=8,
    ).to(DEVICE)

    images     = torch.rand(B, 3, 224, 224)
    texts      = ["Changping, May", "Haidian, August"]
    enc        = tokenizer(texts, padding="max_length", max_length=32,
                           truncation=True, return_tensors="pt")

    logits = model(
        images,
        enc["input_ids"],
        enc["attention_mask"],
        enc["token_type_ids"],
    )
    assert logits.shape == (B, NUM_CLS), f"Got {logits.shape}"
    print(f"✓ PollenClassifier  logits: {logits.shape}")


def test_synthetic_dataset():
    print("Loading tokenizer …")
    tokenizer = BertTokenizer.from_pretrained(BERT)
    ds = SyntheticPollenDataset(tokenizer, num_samples=16, img_size=224)
    sample = ds[0]
    assert sample["image"].shape == (3, 224, 224)
    assert sample["input_ids"].ndim == 1
    print(f"✓ SyntheticPollenDataset  label={POLLEN_CLASSES[sample['label'].item()]}")


def test_dataloader():
    tokenizer = BertTokenizer.from_pretrained(BERT)
    ds = SyntheticPollenDataset(tokenizer, num_samples=32)
    train_loader, val_loader, test_loader = build_dataloaders(ds, batch_size=8, num_workers=0)
    batch = next(iter(train_loader))
    assert batch["image"].shape[0] <= 8
    print(f"✓ DataLoader  batch image shape: {batch['image'].shape}")


if __name__ == "__main__":
    print("=" * 50)
    print("Running unit tests …")
    print("=" * 50)
    test_positional_encoding()
    test_visual_encoder()
    test_tam()
    test_full_model()
    test_synthetic_dataset()
    test_dataloader()
    print("\nAll tests passed ✓")
