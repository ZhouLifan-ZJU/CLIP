"""
Zero-shot ImageNet baseline for CLIP.
- Loads a subset of ImageNet arranged as ImageFolder (class-per-folder).
- Builds text prompts per class, runs CLIP RN50 by default, and reports top-1 accuracy.
- Optionally saves per-image predictions for later analysis.
"""
import argparse
import json
import os
from typing import Dict, List, Tuple

import torch
from torch.utils.data import DataLoader
from torchvision import datasets
from tqdm import tqdm

import clip


def _load_class_map(class_map_path: str) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    if not class_map_path:
        return mapping
    ext = os.path.splitext(class_map_path)[1].lower()
    with open(class_map_path, "r", encoding="utf-8") as f:
        if ext == ".json":
            data = json.load(f)
            if not isinstance(data, dict):
                raise ValueError("JSON class map must be an object of {folder: label}")
            mapping = {str(k): str(v) for k, v in data.items()}
        else:
            for line in f:
                if not line.strip():
                    continue
                parts = [p.strip() for p in line.split(",")]
                if len(parts) != 2:
                    raise ValueError("Text class map must have 'folder,label' per line")
                mapping[parts[0]] = parts[1]
    return mapping


def _build_text_features(class_names: List[str], model, device, template: str) -> torch.Tensor:
    prompts = [template.format(name.replace("_", " ").replace("-", " ")) for name in class_names]
    tokens = clip.tokenize(prompts).to(device)
    with torch.no_grad():
        text_features = model.encode_text(tokens)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    return text_features


def evaluate(args) -> Tuple[float, List[Dict]]:
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, preprocess = clip.load(args.model, device=device)

    dataset = datasets.ImageFolder(args.data_root, transform=preprocess)
    class_map = _load_class_map(args.class_map)
    class_names = [class_map.get(cls, cls) for cls in dataset.classes]

    text_features = _build_text_features(class_names, model, device, args.template)

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        pin_memory=torch.cuda.is_available(),
    )

    correct_top1 = 0
    total = 0
    saved_preds: List[Dict] = []

    with torch.no_grad():
        for images, targets in tqdm(loader, desc="eval", ncols=80):
            images = images.to(device)
            targets = targets.to(device)

            image_features = model.encode_image(images)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)

            logits = model.logit_scale.exp() * image_features @ text_features.t()
            probs = logits.softmax(dim=-1)

            top1 = probs.argmax(dim=-1)
            correct_top1 += (top1 == targets).sum().item()
            total += targets.size(0)

            if args.save_preds:
                for idx, pred_idx in enumerate(top1.tolist()):
                    saved_preds.append(
                        {
                            "path": dataset.samples[total - targets.size(0) + idx][0],
                            "target": class_names[targets[idx].item()],
                            "pred": class_names[pred_idx],
                            "confidence": probs[idx, pred_idx].item(),
                        }
                    )

    acc = 100.0 * correct_top1 / max(total, 1)
    return acc, saved_preds


def parse_args():
    parser = argparse.ArgumentParser(description="CLIP zero-shot ImageNet baseline")
    parser.add_argument("--data-root", required=True, help="Path to ImageFolder subset of ImageNet")
    parser.add_argument("--model", default="RN50", help="CLIP backbone (default: RN50)")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--template", default="a photo of a {}.", help="Prompt template")
    parser.add_argument("--class-map", default=None, help="Optional path to JSON or csv (folder,label)")
    parser.add_argument("--save-preds", default=None, help="Optional path to save per-image predictions (jsonl)")
    parser.add_argument("--device", default=None, help="Force device, e.g., cpu or cuda:0")
    return parser.parse_args()


def main():
    args = parse_args()
    acc, preds = evaluate(args)
    print(f"Zero-shot top1 accuracy: {acc:.2f}%")

    if args.save_preds:
        os.makedirs(os.path.dirname(args.save_preds) or ".", exist_ok=True)
        with open(args.save_preds, "w", encoding="utf-8") as f:
            for row in preds:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"Saved predictions to {args.save_preds}")


if __name__ == "__main__":
    main()
