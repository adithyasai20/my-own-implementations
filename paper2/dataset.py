"""
Dataset utilities for the pollen particle classification task.

The dataset has two modalities:
  1. Pollen microscope images  (cropped from 110000×50000 optical scans)
  2. Text describing spatial (region) and temporal (month) context

Pollen species (7 classes from the paper):
  0 Artemisia
  1 Chenopodiaceae
  2 Cupressaceae
  3 Pinaceae
  4 Moraceae
  5 Salicaceae_Salix
  6 Gramineae

Text examples (from Table II – Haidian region info):
  "Changping, May"   →  class Chenopodiaceae  (Apr/May/Jun)
  "Haidian, August"  →  class Artemisia       (Jan/Feb ... wait, see Table II)
"""

import os
import json
from typing import List, Tuple, Optional, Dict

import torch
from torch.utils.data import Dataset, DataLoader, random_split
from PIL import Image
import torchvision.transforms as T
from transformers import BertTokenizer


# ---------------------------------------------------------------------------
# Class definitions matching the paper's dataset
# ---------------------------------------------------------------------------

POLLEN_CLASSES = [
    "Artemisia",
    "Chenopodiaceae",
    "Cupressaceae",
    "Pinaceae",
    "Moraceae",
    "Salicaceae_Salix",
    "Gramineae",
]

# Table II in the paper: region × month → valid classes
# (simplified – each pollen appears in specific months per region)
HAIDIAN_SCHEDULE: Dict[str, List[str]] = {
    "Artemisia":        ["Jan", "Feb"],
    "Chenopodiaceae":   ["Apr", "May", "Jun"],
    "Cupressaceae":     ["Apr", "May", "Jun"],
    "Pinaceae":         ["Jul", "Aug"],
    "Moraceae":         ["Jul", "Aug"],
    "Salicaceae_Salix": ["Apr", "May", "Jun", "Jul", "Aug"],
    "Gramineae":        ["Sept", "Oct"],
}

REGIONS = [
    "Changping", "Chaoyang", "Fangshan", "Fengtai",
    "Haidian", "Huairou", "Mentougou", "Miyun",
    "Pinggu", "Shijingshan", "Shunyi", "Yanqing",
]

MONTHS = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sept", "Oct", "Nov", "Dec",
]


# ---------------------------------------------------------------------------
# Image transforms
# ---------------------------------------------------------------------------

def get_train_transforms(img_size: int = 224) -> T.Compose:
    return T.Compose([
        T.Resize((img_size, img_size)),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]),
    ])


def get_val_transforms(img_size: int = 224) -> T.Compose:
    return T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]),
    ])


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class PollenDataset(Dataset):
    """
    Multimodal pollen dataset.

    Expects a root directory with structure:
        root/
          Artemisia/
            img_001.jpg
            img_001.json   ← {"region": "Changping", "month": "Feb"}
            ...
          Chenopodiaceae/
            ...
          ...

    The JSON sidecar file provides the spatial/temporal context used to
    build the text input to BERT ("region, month").

    If no JSON sidecar is present the text is left as an empty string
    (graceful degradation).
    """

    def __init__(
        self,
        root: str,
        tokenizer: BertTokenizer,
        transform: Optional[T.Compose] = None,
        max_length: int = 64,
    ):
        self.transform = transform or get_val_transforms()
        self.tokenizer = tokenizer
        self.max_length = max_length

        self.samples: List[Tuple[str, str, int]] = []  # (img_path, text, label)

        for label_idx, class_name in enumerate(POLLEN_CLASSES):
            class_dir = os.path.join(root, class_name)
            if not os.path.isdir(class_dir):
                continue
            for fname in sorted(os.listdir(class_dir)):
                if not fname.lower().endswith((".jpg", ".jpeg", ".png", ".tif")):
                    continue
                img_path = os.path.join(class_dir, fname)
                # Try to load JSON sidecar for text context
                json_path = os.path.splitext(img_path)[0] + ".json"
                text = ""
                if os.path.isfile(json_path):
                    with open(json_path) as f:
                        meta = json.load(f)
                    region = meta.get("region", "")
                    month = meta.get("month", "")
                    text = f"{region}, {month}".strip(", ")
                self.samples.append((img_path, text, label_idx))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        img_path, text, label = self.samples[idx]

        # --- Image ---
        image = Image.open(img_path).convert("RGB")
        image = self.transform(image)

        # --- Text tokenisation ---
        encoding = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        return {
            "image":          image,
            "input_ids":      encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "token_type_ids": encoding["token_type_ids"].squeeze(0),
            "label":          torch.tensor(label, dtype=torch.long),
        }


# ---------------------------------------------------------------------------
# Synthetic dataset for testing without real images
# ---------------------------------------------------------------------------

class SyntheticPollenDataset(Dataset):
    """
    Generates random (image, text) pairs for unit-testing the model
    without real pollen images.
    """

    def __init__(
        self,
        tokenizer: BertTokenizer,
        num_samples: int = 256,
        num_classes: int = 7,
        img_size: int = 224,
        max_length: int = 64,
    ):
        self.tokenizer = tokenizer
        self.num_samples = num_samples
        self.num_classes = num_classes
        self.img_size = img_size
        self.max_length = max_length

        # Pre-generate random labels and texts
        import random
        self.labels = [random.randint(0, num_classes - 1) for _ in range(num_samples)]
        self.texts = []
        for lbl in self.labels:
            region = random.choice(REGIONS)
            months = HAIDIAN_SCHEDULE[POLLEN_CLASSES[lbl]]
            month = random.choice(months)
            self.texts.append(f"{region}, {month}")

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        image = torch.rand(3, self.img_size, self.img_size)

        encoding = self.tokenizer(
            self.texts[idx],
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        return {
            "image":          image,
            "input_ids":      encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "token_type_ids": encoding["token_type_ids"].squeeze(0),
            "label":          torch.tensor(self.labels[idx], dtype=torch.long),
        }


# ---------------------------------------------------------------------------
# DataLoader helper
# ---------------------------------------------------------------------------

def build_dataloaders(
    dataset: Dataset,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    batch_size: int = 16,
    num_workers: int = 2,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Split a dataset and return (train, val, test) DataLoaders."""
    n = len(dataset)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    n_test = n - n_train - n_val

    generator = torch.Generator().manual_seed(seed)
    train_ds, val_ds, test_ds = random_split(
        dataset, [n_train, n_val, n_test], generator=generator
    )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    return train_loader, val_loader, test_loader
