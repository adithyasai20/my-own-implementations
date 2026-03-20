"""
Training & evaluation script for the transformer-based pollen classifier.

Usage:
    # Quick smoke-test with synthetic data (no GPU / real images needed):
    python train.py --synthetic --epochs 3 --batch_size 4

    # Train on real data:
    python train.py --data_root /path/to/pollen_dataset \
                    --epochs 50 --batch_size 16 --lr 1e-4

Metrics reported: accuracy and F-measure (F1), matching Table III of the paper.
"""

import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import accuracy_score, f1_score
from transformers import BertTokenizer

from model import PollenClassifier
from dataset import (
    PollenDataset,
    SyntheticPollenDataset,
    build_dataloaders,
    get_train_transforms,
    get_val_transforms,
    POLLEN_CLASSES,
)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(model: nn.Module, loader, device: torch.device):
    model.eval()
    all_preds, all_labels = [], []

    for batch in loader:
        images         = batch["image"].to(device)
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        token_type_ids = batch["token_type_ids"].to(device)
        labels         = batch["label"].to(device)

        logits = model(images, input_ids, attention_mask, token_type_ids)
        preds  = logits.argmax(dim=-1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    f1  = f1_score(all_labels, all_preds, average="weighted", zero_division=0)
    return acc, f1


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # --- Tokenizer ---
    print("Loading BERT tokenizer …")
    tokenizer = BertTokenizer.from_pretrained(args.bert_name)

    # --- Dataset ---
    if args.synthetic:
        print("Using SYNTHETIC dataset (smoke-test mode).")
        dataset = SyntheticPollenDataset(
            tokenizer=tokenizer,
            num_samples=args.synthetic_size,
            num_classes=len(POLLEN_CLASSES),
            img_size=args.img_size,
            max_length=args.max_length,
        )
    else:
        print(f"Loading real dataset from: {args.data_root}")
        # Use separate transforms for train vs val/test
        # We build a single dataset here; transforms are applied uniformly.
        # For production, build separate Dataset objects with different transforms.
        dataset = PollenDataset(
            root=args.data_root,
            tokenizer=tokenizer,
            transform=get_val_transforms(args.img_size),
            max_length=args.max_length,
        )

    train_loader, val_loader, test_loader = build_dataloaders(
        dataset,
        train_ratio=0.7,
        val_ratio=0.15,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    print(
        f"Dataset splits → train: {len(train_loader.dataset)}, "
        f"val: {len(val_loader.dataset)}, test: {len(test_loader.dataset)}"
    )

    # --- Model ---
    print("Building PollenClassifier …")
    model = PollenClassifier(
        num_classes=len(POLLEN_CLASSES),
        bert_name=args.bert_name,
        d_model=args.d_model,
        nhead=args.nhead,
        num_encoder_layers=args.encoder_layers,
        num_decoder_layers=args.decoder_layers,
        dim_feedforward=args.dim_ff,
        dropout=args.dropout,
        num_queries=args.num_queries,
        freeze_bert=args.freeze_bert,
    ).to(device)

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {num_params:,}")

    # --- Optimiser (Adam, fixed LR as in the paper) ---
    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss()

    # --- Checkpoint directory ---
    ckpt_dir = Path(args.output_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best_val_acc = 0.0

    # --- Epoch loop ---
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        t0 = time.time()

        for step, batch in enumerate(train_loader):
            images         = batch["image"].to(device)
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_type_ids = batch["token_type_ids"].to(device)
            labels         = batch["label"].to(device)

            optimizer.zero_grad()
            logits = model(images, input_ids, attention_mask, token_type_ids)
            loss   = criterion(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_loss += loss.item()

            if (step + 1) % args.log_every == 0:
                avg = epoch_loss / (step + 1)
                print(f"  Epoch {epoch}/{args.epochs}  Step {step+1}/{len(train_loader)}  Loss={avg:.4f}")

        scheduler.step()

        # Validation
        val_acc, val_f1 = evaluate(model, val_loader, device)
        elapsed = time.time() - t0
        print(
            f"Epoch {epoch:3d} | loss={epoch_loss/len(train_loader):.4f} "
            f"| val_acc={val_acc:.4f} | val_f1={val_f1:.4f} | {elapsed:.1f}s"
        )

        # Save best checkpoint
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            ckpt_path = ckpt_dir / "best_model.pt"
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_acc": val_acc,
                    "val_f1": val_f1,
                },
                ckpt_path,
            )
            print(f"  ✓ Saved best checkpoint → {ckpt_path}")

    # --- Final test evaluation ---
    print("\n=== Test evaluation ===")
    # Load best weights
    ckpt = torch.load(ckpt_dir / "best_model.pt", map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    test_acc, test_f1 = evaluate(model, test_loader, device)
    print(f"Test Accuracy : {test_acc:.4f}")
    print(f"Test F-measure: {test_f1:.4f}")
    print(
        "\nTable III (paper) for reference:\n"
        "  Unimodal DenseNet  | acc=0.9033 | F1=0.9032\n"
        "  Visual-BERT        | acc=0.9130 | F1=0.9131\n"
        "  Pixel-BERT         | acc=0.9130 | F1=0.9132\n"
        "  Ours (TAM)         | acc=0.9311 | F1=0.9312\n"
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Pollen Transformer Classifier")

    # Data
    p.add_argument("--data_root",      default="./data",          help="Path to pollen dataset root")
    p.add_argument("--synthetic",      action="store_true",        help="Use synthetic data (no real images)")
    p.add_argument("--synthetic_size", type=int, default=256,      help="Number of synthetic samples")
    p.add_argument("--img_size",       type=int, default=224)
    p.add_argument("--max_length",     type=int, default=64,       help="BERT token max length")

    # Model
    p.add_argument("--bert_name",      default="bert-base-uncased")
    p.add_argument("--d_model",        type=int, default=256)
    p.add_argument("--nhead",          type=int, default=8)
    p.add_argument("--encoder_layers", type=int, default=2)
    p.add_argument("--decoder_layers", type=int, default=2)
    p.add_argument("--dim_ff",         type=int, default=1024)
    p.add_argument("--dropout",        type=float, default=0.1)
    p.add_argument("--num_queries",    type=int, default=16,       help="Number of TAM object queries")
    p.add_argument("--freeze_bert",    action="store_true",        help="Freeze BERT backbone")

    # Training
    p.add_argument("--epochs",         type=int,   default=50)
    p.add_argument("--batch_size",     type=int,   default=16)
    p.add_argument("--lr",             type=float, default=1e-4,   help="Adam learning rate")
    p.add_argument("--weight_decay",   type=float, default=1e-4)
    p.add_argument("--num_workers",    type=int,   default=2)
    p.add_argument("--log_every",      type=int,   default=10)
    p.add_argument("--output_dir",     default="./checkpoints")

    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)
