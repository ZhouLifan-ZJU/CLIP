from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import defaultdict
from dataclasses import asdict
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


def load_class_map(class_map_path: str) -> Dict[str, str]:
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


def make_fewshot_indices(samples: List[Tuple[str, int]], shots_per_class: int, seed: int) -> Tuple[List[int], List[int]]:
    by_class: Dict[int, List[int]] = defaultdict(list)
    for idx, (_, target) in enumerate(samples):
        by_class[int(target)].append(idx)

    rng = random.Random(seed)
    train_indices: List[int] = []
    eval_indices: List[int] = []
    for class_idx, indices in by_class.items():
        indices_sorted = sorted(indices, key=lambda i: samples[i][0])
        rng.shuffle(indices_sorted)
        k = min(shots_per_class, len(indices_sorted))
        train_indices.extend(indices_sorted[:k])
        eval_indices.extend(indices_sorted[k:])

    train_indices.sort()
    eval_indices.sort()
    return train_indices, eval_indices


def convert_to_rgb(image):
    return image.convert("RGB")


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


def accuracy_topk(logits: torch.Tensor, targets: torch.Tensor, k: int = 1) -> int:
    _, pred = logits.topk(k, dim=-1)
    return int(pred.eq(targets.view(-1, 1)).any(dim=1).sum().item())


@torch.no_grad()
def evaluate(
    loader: DataLoader,
    clip_model,
    adapter: VisualAdapter,
    text_features: torch.Tensor,
    device: str,
) -> Tuple[float, float]:
    adapter.eval()
    correct1 = 0
    correct5 = 0
    total = 0
    for images, targets in loader:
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


def train_one(
    *,
    train_loader: DataLoader,
    eval_loader: DataLoader,
    clip_model,
    text_features: torch.Tensor,
    device: str,
    feature_dim: int,
    adapter_dim: int,
    alpha: float,
    adapter_type: str,
    act: str,
    layernorm: bool,
    dropout: float,
    zero_init: bool,
    lr: float,
    weight_decay: float,
    label_smoothing: float,
    epochs: int,
    grad_clip: float,
) -> Tuple[Dict, Dict]:
    adapter = VisualAdapter(
        AdapterConfig(
            input_dim=feature_dim,
            bottleneck_dim=adapter_dim,
            alpha=alpha,
            learnable_alpha=False,
            adapter_type="gated" if adapter_type == "gated" else "mlp",
            dropout=dropout,
            act="gelu" if act == "gelu" else "relu",
            layernorm=layernorm,
            zero_init=zero_init,
        )
    ).to(device)

    optimizer = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=float(label_smoothing))

    best_eval1 = -1.0
    best_state = None
    last_metrics: Dict = {}

    for epoch in range(1, epochs + 1):
        adapter.train()
        running_loss = 0.0
        correct1 = 0
        total = 0
        for images, targets in train_loader:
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
            if grad_clip and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(adapter.parameters(), float(grad_clip))
            optimizer.step()

            running_loss += float(loss.item()) * targets.size(0)
            correct1 += accuracy_topk(logits, targets, k=1)
            total += targets.size(0)

        train1 = 100.0 * correct1 / max(1, total)
        train_loss = running_loss / max(1, total)
        eval1, eval5 = evaluate(eval_loader, clip_model, adapter, text_features, device)
        last_metrics = {"epoch": epoch, "train_loss": train_loss, "train_top1": train1, "eval_top1": eval1, "eval_top5": eval5}
        if eval1 > best_eval1:
            best_eval1 = eval1
            best_state = {k: v.detach().cpu() for k, v in adapter.state_dict().items()}

    config = {
        "adapter_config": asdict(adapter.config),
        "optim": {"lr": lr, "weight_decay": weight_decay},
        "label_smoothing": float(label_smoothing),
        "epochs": int(epochs),
        "best_eval_top1": float(best_eval1),
        "last": last_metrics,
    }
    artifact = {
        "adapter_state_dict": best_state if best_state is not None else {k: v.detach().cpu() for k, v in adapter.state_dict().items()},
        "best_eval_top1": float(best_eval1),
        "adapter_config": asdict(adapter.config),
    }
    return config, artifact


def parse_csv_floats(s: str) -> List[float]:
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def parse_csv_ints(s: str) -> List[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]

def parse_csv_seeds(s: str) -> List[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Grid search CLIP-Adapter (alpha x adapter-dim) on a few-shot ImageFolder.")
    p.add_argument("--data-root", required=True, help="ImageFolder root (e.g., val_imagefolder_mini5).")
    p.add_argument("--class-map", required=True, help="Path to wnid_to_label.json.")
    p.add_argument("--model", default="RN50")
    p.add_argument("--device", default=None)
    p.add_argument("--template", default="a photo of a {}.")

    p.add_argument("--shots", type=int, default=3, help="Train shots per class (mini5 recommends 3).")
    p.add_argument("--seeds", default="0", help="Comma-separated seeds to average over (e.g., 0,1).")
    p.add_argument("--grid-epochs", type=int, default=2)
    p.add_argument("--final-epochs", type=int, default=10, help="Retrain best config for this many epochs (0 to skip).")
    p.add_argument("--final-seed", type=int, default=0, help="Seed used for the final retrain.")
    p.add_argument("--final-save", default=None, help="Optional path to save final best MLP adapter (e.g., outputs/adapter_best_mlp.pt).")

    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--augment", action="store_true")

    p.add_argument("--adapter-type", choices=["mlp", "gated"], default="mlp")
    p.add_argument("--act", choices=["relu", "gelu"], default="gelu")
    p.add_argument("--layernorm", action="store_true")
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--no-zero-init", action="store_true")

    p.add_argument("--alphas", default="0.05,0.1,0.2,0.3,0.5")
    p.add_argument("--adapter-dims", default="64,128,256")
    p.add_argument("--out-dir", default="outputs/grid")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    seeds = parse_csv_seeds(args.seeds)

    clip_model, preprocess = clip.load(args.model, device=device)
    clip_model.eval()
    for p in clip_model.parameters():
        p.requires_grad = False

    train_transform = build_train_transform(preprocess, augment=args.augment)
    train_dataset = datasets.ImageFolder(args.data_root, transform=train_transform)
    eval_dataset = datasets.ImageFolder(args.data_root, transform=preprocess)

    if train_dataset.classes != eval_dataset.classes:
        raise RuntimeError("Train/Eval dataset classes mismatch; check --data-root.")

    class_map = load_class_map(args.class_map)
    class_names = [class_map.get(cls, cls) for cls in train_dataset.classes]
    text_features = build_text_features(class_names, clip_model, device, args.template)

    feature_dim = infer_image_feature_dim(clip_model)
    alphas = parse_csv_floats(args.alphas)
    dims = parse_csv_ints(args.adapter_dims)

    os.makedirs(args.out_dir, exist_ok=True)
    results_path = os.path.join(args.out_dir, "grid_results.jsonl")
    best_path = os.path.join(args.out_dir, "best_adapter.pt")
    best_cfg_path = os.path.join(args.out_dir, "best_config.json")

    best_eval1 = -1.0  # best avg over seeds
    best_cfg: Dict = {}
    best_artifact: Dict = {}

    total_runs = len(alphas) * len(dims)
    run_idx = 0
    print(f"Grid search runs: {total_runs} | seeds={seeds} | device={device}")

    with open(results_path, "a", encoding="utf-8") as f:
        for adapter_dim in dims:
            for alpha in alphas:
                run_idx += 1
                per_seed: List[Dict] = []
                per_seed_best: List[float] = []
                best_seed_artifact: Optional[Dict] = None
                start = time.time()

                for seed in seeds:
                    set_seed(seed)
                    train_indices, eval_indices = make_fewshot_indices(
                        train_dataset.samples, shots_per_class=args.shots, seed=seed
                    )
                    train_set = Subset(train_dataset, train_indices)
                    eval_set = Subset(eval_dataset, eval_indices)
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

                    cfg, artifact = train_one(
                        train_loader=train_loader,
                        eval_loader=eval_loader,
                        clip_model=clip_model,
                        text_features=text_features,
                        device=device,
                        feature_dim=feature_dim,
                        adapter_dim=adapter_dim,
                        alpha=alpha,
                        adapter_type=args.adapter_type,
                        act=args.act,
                        layernorm=bool(args.layernorm),
                        dropout=float(args.dropout),
                        zero_init=bool(not args.no_zero_init),
                        lr=float(args.lr),
                        weight_decay=float(args.weight_decay),
                        label_smoothing=float(args.label_smoothing),
                        epochs=int(args.grid_epochs),
                        grad_clip=float(args.grad_clip),
                    )
                    per_seed.append({"seed": seed, "best_eval_top1": cfg["best_eval_top1"], "last": cfg["last"]})
                    per_seed_best.append(float(cfg["best_eval_top1"]))
                    if best_seed_artifact is None or float(cfg["best_eval_top1"]) >= max(per_seed_best):
                        best_seed_artifact = artifact

                elapsed = time.time() - start
                avg_best = sum(per_seed_best) / max(1, len(per_seed_best))
                row = {
                    "run": run_idx,
                    "total_runs": total_runs,
                    "alpha": alpha,
                    "adapter_dim": adapter_dim,
                    "best_eval_top1_avg": avg_best,
                    "per_seed": per_seed,
                    "elapsed_sec": elapsed,
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                print(f"[{run_idx:02d}/{total_runs}] alpha={alpha:.3f} dim={adapter_dim:4d} | avg_best_eval@1={avg_best:.2f}% | {elapsed:.1f}s")

                if float(avg_best) > best_eval1:
                    best_eval1 = float(avg_best)
                    best_cfg = row
                    best_artifact = best_seed_artifact or {}
                    torch.save(
                        {
                            "clip_model": args.model,
                            "template": args.template,
                            "class_map": os.path.abspath(args.class_map),
                            "data_root": os.path.abspath(args.data_root),
                            "shots": args.shots,
                            "seed": best_cfg.get("per_seed", [{}])[0].get("seed", 0),
                            "adapter_config": best_artifact.get("adapter_config", {}),
                            "adapter_state_dict": best_artifact.get("adapter_state_dict", {}),
                            "best_eval_acc1": best_eval1,
                        },
                        best_path,
                    )
                    with open(best_cfg_path, "w", encoding="utf-8") as cfg_f:
                        json.dump(best_cfg, cfg_f, ensure_ascii=False, indent=2)

    if args.final_epochs and int(args.final_epochs) > 0 and best_cfg:
        print(f"Retraining best config for {int(args.final_epochs)} epochs (seed={int(args.final_seed)})...")
        alpha = float(best_cfg["alpha"])
        adapter_dim = int(best_cfg["adapter_dim"])
        set_seed(int(args.final_seed))
        train_indices, eval_indices = make_fewshot_indices(
            train_dataset.samples, shots_per_class=args.shots, seed=int(args.final_seed)
        )
        train_set = Subset(train_dataset, train_indices)
        eval_set = Subset(eval_dataset, eval_indices)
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
        cfg, artifact = train_one(
            train_loader=train_loader,
            eval_loader=eval_loader,
            clip_model=clip_model,
            text_features=text_features,
            device=device,
            feature_dim=feature_dim,
            adapter_dim=adapter_dim,
            alpha=alpha,
            adapter_type=args.adapter_type,
            act=args.act,
            layernorm=bool(args.layernorm),
            dropout=float(args.dropout),
            zero_init=bool(not args.no_zero_init),
            lr=float(args.lr),
            weight_decay=float(args.weight_decay),
            label_smoothing=float(args.label_smoothing),
            epochs=int(args.final_epochs),
            grad_clip=float(args.grad_clip),
        )
        final_path = os.path.join(args.out_dir, "best_final.pt")
        torch.save(
            {
                "clip_model": args.model,
                "template": args.template,
                "class_map": os.path.abspath(args.class_map),
                "data_root": os.path.abspath(args.data_root),
                "shots": args.shots,
                "seed": int(args.final_seed),
                "adapter_config": artifact["adapter_config"],
                "adapter_state_dict": artifact["adapter_state_dict"],
                "best_eval_acc1": float(cfg["best_eval_top1"]),
            },
            final_path,
        )
        print(f"Saved: {final_path} (best_eval@1={float(cfg['best_eval_top1']):.2f}%)")
        if args.final_save:
            os.makedirs(os.path.dirname(args.final_save) or ".", exist_ok=True)
            torch.save(
                {
                    "clip_model": args.model,
                    "template": args.template,
                    "class_map": os.path.abspath(args.class_map),
                    "data_root": os.path.abspath(args.data_root),
                    "shots": args.shots,
                    "seed": int(args.final_seed),
                    "adapter_config": artifact["adapter_config"],
                    "adapter_state_dict": artifact["adapter_state_dict"],
                    "best_eval_acc1": float(cfg["best_eval_top1"]),
                },
                args.final_save,
            )
            print(f"Saved final model copy to {args.final_save}")

    print(f"Done. Results: {results_path}")
    print(f"Best checkpoint: {best_path}")


if __name__ == "__main__":
    main()
