import argparse
import os
import re
import tarfile
import tempfile
from collections import Counter
from typing import Dict, List, Optional, Tuple


VAL_RE = re.compile(r"ILSVRC2012_val_(\d+)\.(?:JPEG|JPG|PNG)$", re.IGNORECASE)


def _read_lines(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def _extract_one(tar_path: str, member_endswith: str, out_path: str) -> str:
    with tarfile.open(tar_path, "r:*") as tar:
        members = [m for m in tar.getmembers() if m.name.endswith(member_endswith)]
        if not members:
            raise FileNotFoundError(f"Did not find '{member_endswith}' inside {tar_path}")
        if len(members) > 1:
            raise RuntimeError(
                f"Found multiple matches for '{member_endswith}' inside {tar_path}: "
                + ", ".join(m.name for m in members[:5])
                + ("..." if len(members) > 5 else "")
            )
        member = members[0]
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with tar.extractfile(member) as src:
            if src is None:
                raise RuntimeError(f"Failed to extract '{member.name}' from {tar_path}")
            with open(out_path, "wb") as dst:
                dst.write(src.read())
    return out_path


def _load_ground_truth(gt_path: str) -> List[int]:
    return [int(x) for x in _read_lines(gt_path)]


def _load_id_to_wnid_from_meta(meta_mat_path: str) -> Dict[int, str]:
    try:
        from scipy.io import loadmat  # type: ignore
    except Exception as e:
        raise RuntimeError("This script requires scipy. Install it with: pip install scipy") from e

    mat = loadmat(meta_mat_path, squeeze_me=True, struct_as_record=False)
    synsets = mat.get("synsets")
    if synsets is None:
        raise KeyError("meta.mat does not contain 'synsets'")

    id_to_wnid: Dict[int, str] = {}
    for s in synsets:
        ilsvrc_id = getattr(s, "ILSVRC2012_ID", None)
        wnid = getattr(s, "WNID", None)
        if ilsvrc_id is None or wnid is None:
            continue
        try:
            ilsvrc_id_int = int(ilsvrc_id)
        except Exception:
            continue
        if 1 <= ilsvrc_id_int <= 1000:
            id_to_wnid[ilsvrc_id_int] = str(wnid)

    if len(id_to_wnid) != 1000:
        raise RuntimeError(
            f"Expected 1000 ImageNet-1k classes from meta.mat, got {len(id_to_wnid)}. "
            "Make sure you are using the official ILSVRC2012 devkit."
        )
    return id_to_wnid


def _list_val_members(val_tar: str) -> List[Tuple[int, str]]:
    items: List[Tuple[int, str]] = []
    with tarfile.open(val_tar, "r:*") as tar:
        for m in tar.getmembers():
            if not m.isfile():
                continue
            base = os.path.basename(m.name)
            match = VAL_RE.fullmatch(base)
            if not match:
                continue
            idx = int(match.group(1))
            items.append((idx, m.name))
    items.sort(key=lambda x: x[0])
    if not items:
        raise RuntimeError(f"No ILSVRC2012_val_*.JPEG images found in {val_tar}")
    return items


def _extract_as_imagefolder(
    val_tar: str,
    ordered_members: List[Tuple[int, str]],
    labels: List[int],
    id_to_wnid: Dict[int, str],
    out_dir: str,
    max_per_class: Optional[int],
) -> Tuple[int, Counter]:
    os.makedirs(out_dir, exist_ok=True)
    total = 0
    per_class: Counter = Counter()

    if len(ordered_members) != len(labels):
        raise RuntimeError(
            f"Count mismatch: {len(ordered_members)} images in val tar vs {len(labels)} labels in ground-truth file"
        )

    with tarfile.open(val_tar, "r:*") as tar:
        for (_, member_name), label in zip(ordered_members, labels):
            wnid = id_to_wnid.get(int(label))
            if not wnid:
                raise RuntimeError(f"Missing wnid for label id {label}")

            if max_per_class is not None and per_class[wnid] >= max_per_class:
                continue

            member = tar.getmember(member_name)
            with tar.extractfile(member) as src:
                if src is None:
                    raise RuntimeError(f"Failed to extract {member_name} from {val_tar}")
                class_dir = os.path.join(out_dir, wnid)
                os.makedirs(class_dir, exist_ok=True)
                dst_path = os.path.join(class_dir, os.path.basename(member_name))
                with open(dst_path, "wb") as dst:
                    dst.write(src.read())

            per_class[wnid] += 1
            total += 1

    return total, per_class


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Convert ILSVRC2012_img_val.tar into ImageFolder structure (val_imagefolder/<WNID>/*.JPEG)."
    )
    p.add_argument("--val-tar", required=True, help="Path to ILSVRC2012_img_val.tar")
    p.add_argument("--devkit-tar", required=True, help="Path to ILSVRC2012_devkit_t12.tar.gz")
    p.add_argument("--output-dir", required=True, help="Output directory (e.g., datasets/imagenet/val_imagefolder)")
    p.add_argument(
        "--max-per-class",
        type=int,
        default=None,
        help="Optional cap to create a small subset (e.g., 50 means at most 50 images per class).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    with tempfile.TemporaryDirectory(prefix="ilsvrc_devkit_") as tmp:
        meta_mat = _extract_one(args.devkit_tar, "data/meta.mat", os.path.join(tmp, "meta.mat"))
        gt_txt = _extract_one(
            args.devkit_tar,
            "data/ILSVRC2012_validation_ground_truth.txt",
            os.path.join(tmp, "ILSVRC2012_validation_ground_truth.txt"),
        )
        labels = _load_ground_truth(gt_txt)
        id_to_wnid = _load_id_to_wnid_from_meta(meta_mat)

    ordered_members = _list_val_members(args.val_tar)
    total, per_class = _extract_as_imagefolder(
        args.val_tar,
        ordered_members,
        labels,
        id_to_wnid,
        args.output_dir,
        args.max_per_class,
    )

    print(f"Done. Wrote {total} images into {args.output_dir}")
    print(f"Classes: {len(per_class)}")
    if args.max_per_class is not None:
        print(f"Max per class: {args.max_per_class}")


if __name__ == "__main__":
    main()

