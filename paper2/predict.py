"""
Inference script — predict the pollen species of a single image.

Usage:
    python predict.py \
        --image /path/to/pollen_crop.jpg \
        --region Changping \
        --month May \
        --checkpoint ./checkpoints/best_model.pt
"""

import argparse
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import BertTokenizer

from model import PollenClassifier
from dataset import get_val_transforms, POLLEN_CLASSES


def predict(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- Build and load model ---
    print("Loading model …")
    tokenizer = BertTokenizer.from_pretrained(args.bert_name)

    model = PollenClassifier(
        num_classes=len(POLLEN_CLASSES),
        bert_name=args.bert_name,
        d_model=args.d_model,
        pretrained_cnn=False,   # weights come from checkpoint
    ).to(device)

    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"Loaded checkpoint (val_acc={ckpt.get('val_acc', '?'):.4f})")

    # --- Prepare inputs ---
    transform = get_val_transforms(args.img_size)
    image = Image.open(args.image).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(device)

    text = f"{args.region}, {args.month}".strip(", ")
    encoding = tokenizer(
        text,
        padding="max_length",
        truncation=True,
        max_length=args.max_length,
        return_tensors="pt",
    )
    input_ids      = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)
    token_type_ids = encoding["token_type_ids"].to(device)

    # --- Run inference ---
    with torch.no_grad():
        logits = model(image_tensor, input_ids, attention_mask, token_type_ids)
        probs  = F.softmax(logits, dim=-1).squeeze(0)
        pred   = probs.argmax().item()

    print(f"\nInput text : \"{text}\"")
    print(f"Prediction : {POLLEN_CLASSES[pred]}  (confidence: {probs[pred].item():.2%})\n")
    print("Class probabilities:")
    for i, (cls, prob) in enumerate(zip(POLLEN_CLASSES, probs.tolist())):
        bar = "█" * int(prob * 40)
        marker = " ◄" if i == pred else ""
        print(f"  {cls:<20} {prob:6.2%}  {bar}{marker}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--image",      required=True)
    p.add_argument("--region",     default="",             help="e.g. Changping")
    p.add_argument("--month",      default="",             help="e.g. May")
    p.add_argument("--checkpoint", default="./checkpoints/best_model.pt")
    p.add_argument("--bert_name",  default="bert-base-uncased")
    p.add_argument("--d_model",    type=int, default=256)
    p.add_argument("--img_size",   type=int, default=224)
    p.add_argument("--max_length", type=int, default=64)
    args = p.parse_args()
    predict(args)
