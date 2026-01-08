from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader
from torchvision import datasets
from tqdm import tqdm

import clip

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from clip_adapter import AdapterConfig, VisualAdapter, infer_image_feature_dim


def load_class_map(class_map_path: Optional[str]) -> Dict[str, str]:
    if not class_map_path:
        return {}
    with open(class_map_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("class-map JSON must be an object of {folder: label}")
    return {str(k): str(v) for k, v in data.items()}


def build_text_features(class_names: List[str], clip_model, device: str, template: str) -> torch.Tensor:
    prompts = [template.format(name.replace("_", " ").replace("-", " ")) for name in class_names]
    tokens = clip.tokenize(prompts).to(device)
    with torch.no_grad():
        text_features = clip_model.encode_text(tokens)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    return text_features


def accuracy_topk(logits: torch.Tensor, targets: torch.Tensor, k: int = 1) -> int:
    _, pred = logits.topk(k, dim=-1)
    return int(pred.eq(targets.view(-1, 1)).any(dim=1).sum().item())


def evaluate(
    loader: DataLoader,
    clip_model,
    text_features: torch.Tensor,
    device: str,
    adapter: Optional[VisualAdapter],
) -> Tuple[float, float]:
    correct1 = 0
    correct5 = 0
    total = 0
    with torch.no_grad():
        for images, targets in tqdm(loader, desc="eval", ncols=80):
            images = images.to(device)
            targets = targets.to(device)

            image_features = clip_model.encode_image(images)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)

            if adapter is not None:
                image_features = adapter(image_features)
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)

            logits = clip_model.logit_scale.exp() * image_features @ text_features.t()
            correct1 += accuracy_topk(logits, targets, k=1)
            correct5 += accuracy_topk(logits, targets, k=5)
            total += targets.size(0)

    if total == 0:
        return 0.0, 0.0
    return 100.0 * correct1 / total, 100.0 * correct5 / total


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate baseline CLIP vs CLIP-Adapter (visual adapter only).")
    p.add_argument("--data-root", required=True, help="ImageFolder root.")
    p.add_argument("--class-map", required=True, help="Path to wnid_to_label.json.")
    p.add_argument("--model", default="RN50")
    p.add_argument("--device", default=None)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--template", default="a photo of a {}.")

    p.add_argument("--adapter-ckpt", default=None, help="Path to adapter checkpoint (.pt). If omitted, only baseline is evaluated.")
    p.add_argument("--alpha", type=float, default=None, help="Override alpha at eval time (optional).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    clip_model, preprocess = clip.load(args.model, device=device)
    clip_model.eval()

    dataset = datasets.ImageFolder(args.data_root, transform=preprocess)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        pin_memory=torch.cuda.is_available(),
    )

    class_map = load_class_map(args.class_map)
    class_names = [class_map.get(cls, cls) for cls in dataset.classes]
    text_features = build_text_features(class_names, clip_model, device, args.template)

    base1, base5 = evaluate(loader, clip_model, text_features, device, adapter=None)
    print(f"Baseline  top1: {base1:.2f}% | top5: {base5:.2f}%")

    if not args.adapter_ckpt:
        return

    ckpt = torch.load(args.adapter_ckpt, map_location="cpu")
    feature_dim = infer_image_feature_dim(clip_model)
    cfg = ckpt.get("adapter_config", {}) if isinstance(ckpt, dict) else {}
    bottleneck = int(cfg.get("bottleneck_dim", max(1, feature_dim // 4)))
    alpha = float(cfg.get("alpha", 0.2))
    learnable_alpha = bool(cfg.get("learnable_alpha", False))
    adapter_type = str(cfg.get("adapter_type", "mlp"))
    dropout = float(cfg.get("dropout", 0.0))
    act = str(cfg.get("act", "relu"))
    layernorm = bool(cfg.get("layernorm", False))
    zero_init = bool(cfg.get("zero_init", True))
    if args.alpha is not None:
        alpha = float(args.alpha)
        learnable_alpha = False

    adapter = VisualAdapter(
        AdapterConfig(
            input_dim=feature_dim,
            bottleneck_dim=bottleneck,
            alpha=alpha,
            learnable_alpha=learnable_alpha,
            adapter_type="gated" if adapter_type == "gated" else "mlp",
            dropout=dropout,
            act="gelu" if act == "gelu" else "relu",
            layernorm=layernorm,
            zero_init=zero_init,
        )
    ).to(device)
    adapter.load_state_dict(ckpt["adapter_state_dict"], strict=True)
    adapter.eval()

    ada1, ada5 = evaluate(loader, clip_model, text_features, device, adapter=adapter)
    print(f"Adapter    top1: {ada1:.2f}% | top5: {ada5:.2f}% | alpha={float(adapter.alpha):.3f}")


if __name__ == "__main__":
    main()

