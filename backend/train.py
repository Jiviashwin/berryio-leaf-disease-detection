"""Train the EfficientNet-B0 leaf classifier and report held-out test results.

Usage: python train.py "/path/to/Mulberry Data" [--cache DIR] [--epochs N]
The dataset folder needs one subfolder per class, named as in COLAB_3_CLASSES.
"""
import argparse
import copy
import hashlib
import json
import os
import random
import re
import tempfile
from concurrent.futures import ThreadPoolExecutor

import certifi
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torchvision import transforms as T

from model_runner import COLAB_3_CLASSES, build_colab_model

# Python from python.org on macOS has no CA bundle, which breaks the weight download
os.environ.setdefault("SSL_CERT_FILE", certifi.where())

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
SEED = 42
BLOCK = 10  # consecutive photos often show the same leaf, so they stay in one split
NORMALIZE = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
TRAIN_TF = T.Compose([
    T.RandomResizedCrop(224, scale=(0.6, 1.0)),
    T.RandomHorizontalFlip(),
    T.RandomVerticalFlip(),
    T.RandomRotation(20),
    T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.03),
    T.ToTensor(),
    NORMALIZE,
])
EVAL_TF = T.Compose([T.Resize((224, 224)), T.ToTensor(), NORMALIZE])


def prepare(path, cache):
    """Return (sha256, path of a small cached copy) for one photo."""
    with open(path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    small = os.path.join(cache, digest + ".png")
    if not os.path.exists(small):
        img = Image.open(path)
        img.draft("RGB", (1024, 1024))
        ImageOps.exif_transpose(img).convert("RGB").resize((288, 288), Image.LANCZOS).save(small)
    return digest, small


def split_blocks(items, rng):
    """Split name-ordered items roughly 70/15/15, keeping blocks of neighbours together."""
    blocks = [items[i:i + BLOCK] for i in range(0, len(items), BLOCK)]
    rng.shuffle(blocks)
    n = max(1, round(len(blocks) * 0.15))
    flat = lambda bs: [x for b in bs for x in b]
    return {"test": flat(blocks[:n]), "val": flat(blocks[n:2 * n]), "train": flat(blocks[2 * n:])}


def load_splits(data_dir, cache):
    natural = lambda s: [int(p) if p.isdigit() else p.lower() for p in re.split(r"(\d+)", s)]
    files = []
    for label, name in enumerate(COLAB_3_CLASSES):
        folder = os.path.join(data_dir, name)
        names = [f for f in os.listdir(folder) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        files += [(os.path.join(folder, f), label) for f in sorted(names, key=natural)]
    with ThreadPoolExecutor(6) as pool:
        prepared = list(pool.map(lambda x: prepare(x[0], cache), files))

    labels_by_hash = {}
    for (_, label), (digest, _) in zip(files, prepared):
        labels_by_hash.setdefault(digest, set()).add(label)
    seen, per_class = set(), [[] for _ in COLAB_3_CLASSES]
    for (path, label), (digest, small) in zip(files, prepared):
        # Drop repeats, and photos filed under two different classes
        if digest in seen or len(labels_by_hash[digest]) > 1:
            continue
        seen.add(digest)
        per_class[label].append((small, label, path))

    rng = random.Random(SEED)
    splits = {"train": [], "val": [], "test": []}
    for items in per_class:
        for key, part in split_blocks(items, rng).items():
            splits[key] += part
    hashes = {k: {s for s, _, _ in v} for k, v in splits.items()}
    assert not (hashes["train"] & hashes["test"] or hashes["train"] & hashes["val"] or hashes["val"] & hashes["test"])
    print(f"{len(files)} photos, {len(files) - sum(map(len, per_class))} duplicates or conflicts removed;",
          {k: len(v) for k, v in splits.items()}, flush=True)
    return splits


def scores(confusion):
    """Accuracy, macro-F1 and per-class metrics from a [true][predicted] matrix."""
    tp = np.diag(confusion).astype(float)
    precision = tp / np.maximum(confusion.sum(0), 1)
    recall = tp / np.maximum(confusion.sum(1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    return {
        "accuracy": round(float(tp.sum() / confusion.sum()), 4),
        "macro_f1": round(float(f1.mean()), 4),
        "per_class": {
            c: {"precision": round(float(precision[i]), 4), "recall": round(float(recall[i]), 4),
                "f1": round(float(f1[i]), 4), "support": int(confusion[i].sum())}
            for i, c in enumerate(COLAB_3_CLASSES)
        },
        "confusion_matrix": confusion.tolist(),
    }


def evaluate(model, images, labels, device):
    model.eval()
    confusion = np.zeros((len(COLAB_3_CLASSES),) * 2, dtype=int)
    with torch.no_grad():
        for i in range(0, len(labels), 64):
            pred = model(images[i:i + 64].to(device)).argmax(1).cpu()
            np.add.at(confusion, (labels[i:i + 64].numpy(), pred.numpy()), 1)
    return scores(confusion)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data_dir")
    parser.add_argument("--cache", default=os.path.join(tempfile.gettempdir(), "berryio_cache"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=4)
    args = parser.parse_args()

    os.makedirs(args.cache, exist_ok=True)
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    splits = load_splits(args.data_dir, args.cache)

    open_all = lambda part: [Image.open(p).convert("RGB") for p, _, _ in splits[part]]
    labels = {k: torch.tensor([y for _, y, _ in v]) for k, v in splits.items()}
    train_images = open_all("train")
    fixed = {k: torch.stack([EVAL_TF(im) for im in open_all(k)]) for k in ("val", "test")}

    model = build_colab_model("transfer", len(COLAB_3_CLASSES)).to(device)
    counts = torch.bincount(labels["train"], minlength=len(COLAB_3_CLASSES)).float()
    loss_fn = nn.CrossEntropyLoss(weight=(counts.sum() / (len(counts) * counts)).to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)

    best, best_state, stale = -1.0, None, 0
    with ThreadPoolExecutor(6) as pool:
        for epoch in range(1, args.epochs + 1):
            model.train()
            total = 0.0
            order = torch.randperm(len(train_images))
            for i in range(0, len(order) - 1, 32):
                idx = order[i:i + 32]
                x = torch.stack(list(pool.map(lambda j: TRAIN_TF(train_images[j]), idx.tolist()))).to(device)
                loss = loss_fn(model(x), labels["train"][idx].to(device))
                optimizer.zero_grad(); loss.backward(); optimizer.step()
                total += loss.item() * len(idx)
            scheduler.step()
            val = evaluate(model, fixed["val"], labels["val"], device)
            print(f"epoch {epoch:2d} loss {total / len(order):.4f} val acc {val['accuracy']:.4f} macro-F1 {val['macro_f1']:.4f}", flush=True)
            if val["macro_f1"] > best:
                best, best_state, stale = val["macro_f1"], copy.deepcopy(model.state_dict()), 0
            else:
                stale += 1
                if stale >= args.patience:
                    break

    model.load_state_dict(best_state)
    result = {
        "model": "EfficientNet-B0 (ImageNet pretrained, fine-tuned)",
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "best_val_macro_f1": best,
        "test": evaluate(model, fixed["test"], labels["test"], device),
        "test_files": [os.path.relpath(p, args.data_dir) for _, _, p in splits["test"]],
    }
    torch.save({k: v.cpu() for k, v in best_state.items()}, os.path.join(MODELS_DIR, "berryio_efficientnet_b0.pth"))
    with open(os.path.join(MODELS_DIR, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result["test"], indent=2))


if __name__ == "__main__":
    main()
