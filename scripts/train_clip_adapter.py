from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from tqdm import tqdm

import clip

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from clip_adapter import AdapterConfig, VisualAdapter, infer_image_feature_dim


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_class_map(class_map_path: Optional[str]) -> Dict[str, str]:
    if not class_map_path:
        return {}
    with open(class_map_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("class-map JSON must be an object of {folder: label}")
    return {str(k): str(v) for k, v in data.items()}


def build_text_features(
    class_names: List[str],
    clip_model,
    device: str,
    template: str,
) -> torch.Tensor:
    prompts = [template.format(name.replace("_", " ").replace("-", " ")) for name in class_names]
    tokens = clip.tokenize(prompts).to(device)
    with torch.no_grad():
        text_features = clip_model.encode_text(tokens)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    return text_features


def make_fewshot_split(
    dataset: datasets.ImageFolder,
    shots_per_class: int,
    seed: int,
) -> Tuple[Subset, Subset]:
    by_class: Dict[int, List[int]] = defaultdict(list)
    for idx, (_, target) in enumerate(dataset.samples):
        by_class[int(target)].append(idx)

    rng = random.Random(seed)
    train_indices: List[int] = []
    eval_indices: List[int] = []

    for class_idx, indices in by_class.items():
        indices_sorted = sorted(indices, key=lambda i: dataset.samples[i][0])
        rng.shuffle(indices_sorted)
        k = min(shots_per_class, len(indices_sorted))
        train_indices.extend(indices_sorted[:k])
        eval_indices.extend(indices_sorted[k:])

    train_indices.sort()
    eval_indices.sort()
    return Subset(dataset, train_indices), Subset(dataset, eval_indices)


def accuracy_topk(logits: torch.Tensor, targets: torch.Tensor, k: int = 1) -> int:
    _, pred = logits.topk(k, dim=-1)
    correct = pred.eq(targets.view(-1, 1)).any(dim=1).sum().item()
    return int(correct)


def build_train_transform(preprocess, augment: bool) -> object:
    if not augment:
        return preprocess

    n_px = 224
    mean = (0.48145466, 0.4578275, 0.40821073)
    std = (0.26862954, 0.26130258, 0.27577711)

    try:
        if hasattr(preprocess, "transforms") and preprocess.transforms:
            first = preprocess.transforms[0]
            n_px = int(getattr(first, "size", n_px))
            last = preprocess.transforms[-1]
            mean = tuple(getattr(last, "mean", mean))
            std = tuple(getattr(last, "std", std))
    except Exception:
        pass

    try:
        from torchvision.transforms import InterpolationMode

        bicubic = InterpolationMode.BICUBIC
    except Exception:
        bicubic = transforms.InterpolationMode.BICUBIC  # type: ignore[attr-defined]

    return transforms.Compose(
        [
            transforms.RandomResizedCrop(n_px, scale=(0.7, 1.0), interpolation=bicubic),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.Lambda(convert_to_rgb),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )


def convert_to_rgb(image):
    return image.convert("RGB")


def build_lr_scheduler(optimizer: torch.optim.Optimizer, total_steps: int, warmup_steps: int):
    def lr_lambda(step: int) -> float:
        if total_steps <= 0:
            return 1.0
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + torch.cos(torch.tensor(progress * 3.1415926535))).item()

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train CLIP-Adapter (visual adapter only) with few-shot ImageFolder.")
    p.add_argument("--data-root", required=True, help="ImageFolder root (WNID folders).")
    p.add_argument("--eval-data-root", default=None, help="Optional ImageFolder root for evaluation (defaults to split from --data-root).")
    p.add_argument("--class-map", required=True, help="Path to wnid_to_label.json.")
    p.add_argument("--model", default="RN50", help="CLIP backbone (default: RN50).")
    p.add_argument("--device", default=None, help="cpu or cuda:0; default auto.")

    p.add_argument("--shots", type=int, default=16, help="Shots per class for training split.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--augment", action="store_true", help="Enable light augmentation on training images.")

    p.add_argument("--adapter-dim", type=int, default=None, help="Bottleneck dim (default: D//4).")
    p.add_argument("--alpha", type=float, default=0.2)
    p.add_argument("--learnable-alpha", action="store_true")
    p.add_argument("--adapter-type", choices=["mlp", "gated"], default="mlp")
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--act", choices=["relu", "gelu"], default="relu")
    p.add_argument("--layernorm", action="store_true")
    p.add_argument("--no-zero-init", action="store_true", help="Disable zero-init of adapter output projection.")
    p.add_argument("--template", default="a photo of a {}.", help="Prompt template.")

    p.add_argument("--save", required=True, help="Output checkpoint path (.pt).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    clip_model, preprocess = clip.load(args.model, device=device)
    clip_model.eval()
    for p in clip_model.parameters():
        p.requires_grad = False

    train_transform = build_train_transform(preprocess, augment=args.augment)
    dataset = datasets.ImageFolder(args.data_root, transform=train_transform)
    class_map = load_class_map(args.class_map)
    class_names = [class_map.get(cls, cls) for cls in dataset.classes]
    text_features = build_text_features(class_names, clip_model, device, args.template)

    train_set, split_eval_set = make_fewshot_split(dataset, shots_per_class=args.shots, seed=args.seed)
    if len(train_set) == 0:
        raise RuntimeError("Empty training set; check --data-root and --shots.")

    if args.eval_data_root:
        eval_dataset = datasets.ImageFolder(args.eval_data_root, transform=preprocess)
        eval_set = eval_dataset
    else:
        eval_set = split_eval_set

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    eval_loader = DataLoader(
        eval_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    feature_dim = infer_image_feature_dim(clip_model)
    bottleneck = args.adapter_dim or max(1, feature_dim // 4)
    adapter = VisualAdapter(
        AdapterConfig(
            input_dim=feature_dim,
            bottleneck_dim=bottleneck,
            alpha=args.alpha,
            learnable_alpha=args.learnable_alpha,
            adapter_type=args.adapter_type,
            dropout=args.dropout,
            act=args.act,
            layernorm=args.layernorm,
            zero_init=not args.no_zero_init,
        )
    ).to(device)

    optimizer = torch.optim.AdamW(adapter.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=float(args.label_smoothing))

    total_steps = args.epochs * max(1, len(train_loader))
    warmup_steps = int(float(args.warmup_ratio) * float(total_steps))
    scheduler = build_lr_scheduler(optimizer, total_steps=total_steps, warmup_steps=warmup_steps)

    def run_eval() -> Tuple[float, float]:
        adapter.eval()
        correct1 = 0
        correct5 = 0
        total = 0
        with torch.no_grad():
            for images, targets in eval_loader:
                images = images.to(device)
                targets = targets.to(device)
                image_features = clip_model.encode_image(images)
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                image_features = adapter(image_features)
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)

                logits = clip_model.logit_scale.exp() * image_features @ text_features.t()
                correct1 += accuracy_topk(logits, targets, k=1)
                correct5 += accuracy_topk(logits, targets, k=5)
                total += targets.size(0)
        if total == 0:
            return 0.0, 0.0
        return 100.0 * correct1 / total, 100.0 * correct5 / total

    best_acc1 = -1.0
    os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        adapter.train()
        running_loss = 0.0
        correct1 = 0
        total = 0

        for images, targets in tqdm(train_loader, desc=f"train e{epoch}", ncols=80):
            images = images.to(device)
            targets = targets.to(device)

            with torch.no_grad():
                image_features = clip_model.encode_image(images)
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)

            image_features = adapter(image_features)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)

            logits = clip_model.logit_scale.exp() * image_features @ text_features.t()
            loss = loss_fn(logits, targets)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip and args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(adapter.parameters(), float(args.grad_clip))
            optimizer.step()
            scheduler.step()
            global_step += 1

            running_loss += float(loss.item()) * targets.size(0)
            correct1 += accuracy_topk(logits, targets, k=1)
            total += targets.size(0)

        train_acc1 = 100.0 * correct1 / max(total, 1)
        train_loss = running_loss / max(total, 1)
        eval_acc1, eval_acc5 = run_eval()
        print(
            f"epoch {epoch:03d} | loss {train_loss:.4f} | train@1 {train_acc1:.2f}% | eval@1 {eval_acc1:.2f}% | eval@5 {eval_acc5:.2f}% | alpha {float(adapter.alpha):.3f}"
        )

        if eval_acc1 > best_acc1:
            best_acc1 = eval_acc1
            torch.save(
                {
                    "clip_model": args.model,
                    "template": args.template,
                    "class_map": os.path.abspath(args.class_map),
                    "data_root": os.path.abspath(args.data_root),
                    "shots": args.shots,
                    "seed": args.seed,
                    "adapter_config": {
                        "input_dim": feature_dim,
                        "bottleneck_dim": bottleneck,
                        "alpha": float(adapter.alpha),
                        "learnable_alpha": args.learnable_alpha,
                        "adapter_type": args.adapter_type,
                        "dropout": float(args.dropout),
                        "act": args.act,
                        "layernorm": bool(args.layernorm),
                        "zero_init": bool(not args.no_zero_init),
                    },
                    "adapter_state_dict": adapter.state_dict(),
                    "best_eval_acc1": best_acc1,
                },
                args.save,
            )
            print(f"saved best checkpoint to {args.save}")


if __name__ == "__main__":
    main()

