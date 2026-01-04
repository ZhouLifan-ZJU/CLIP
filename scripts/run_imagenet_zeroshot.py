import argparse
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from typing import Dict, Optional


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


def _load_wnid_to_label(meta_mat_path: str) -> Dict[str, str]:
    try:
        from scipy.io import loadmat  # type: ignore
    except Exception as e:
        raise RuntimeError("This script requires scipy. Install it with: pip install scipy") from e

    mat = loadmat(meta_mat_path, squeeze_me=True, struct_as_record=False)
    synsets = mat.get("synsets")
    if synsets is None:
        raise KeyError("meta.mat does not contain 'synsets'")

    wnid_to_label: Dict[str, str] = {}
    for s in synsets:
        ilsvrc_id = getattr(s, "ILSVRC2012_ID", None)
        wnid = getattr(s, "WNID", None)
        words = getattr(s, "words", None)
        if ilsvrc_id is None or wnid is None or words is None:
            continue
        try:
            ilsvrc_id_int = int(ilsvrc_id)
        except Exception:
            continue
        if 1 <= ilsvrc_id_int <= 1000:
            label = str(words).split(",")[0].strip()
            wnid_to_label[str(wnid)] = label

    if len(wnid_to_label) != 1000:
        raise RuntimeError(
            f"Expected 1000 ImageNet-1k classes from meta.mat, got {len(wnid_to_label)}. "
            "Make sure you are using the official ILSVRC2012 devkit."
        )

    return wnid_to_label


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="One-step helper: generate ImageNet WNID->label class map from devkit, then run zeroshot_imagenet.py."
    )
    p.add_argument("--data-root", required=True, help="Path to ImageFolder (class-per-folder, WNID folders).")
    p.add_argument("--devkit-tar", required=True, help="Path to ILSVRC2012_devkit_t12.tar.gz")
    p.add_argument(
        "--class-map-out",
        default=None,
        help="Where to write wnid_to_label.json (default: <data-root>/../wnid_to_label.json).",
    )
    p.add_argument("--model", default="RN50")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--template", default="a photo of a {}.")
    p.add_argument("--save-preds", default=None)
    p.add_argument("--device", default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    data_root = os.path.abspath(args.data_root)
    clip_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    zeroshot_path = os.path.join(clip_dir, "zeroshot_imagenet.py")

    if args.class_map_out:
        class_map_out = os.path.abspath(args.class_map_out)
    else:
        class_map_out = os.path.join(os.path.dirname(data_root), "wnid_to_label.json")

    with tempfile.TemporaryDirectory(prefix="ilsvrc_devkit_") as tmp:
        meta_mat = _extract_one(args.devkit_tar, "data/meta.mat", os.path.join(tmp, "meta.mat"))
        mapping = _load_wnid_to_label(meta_mat)

    os.makedirs(os.path.dirname(class_map_out) or ".", exist_ok=True)
    with open(class_map_out, "w", encoding="utf-8") as f:
        json.dump(mapping, f, ensure_ascii=False, indent=2)

    cmd = [
        sys.executable,
        zeroshot_path,
        "--data-root",
        data_root,
        "--class-map",
        class_map_out,
        "--model",
        args.model,
        "--batch-size",
        str(args.batch_size),
        "--num-workers",
        str(args.num_workers),
        "--template",
        args.template,
    ]
    if args.save_preds:
        cmd += ["--save-preds", args.save_preds]
    if args.device:
        cmd += ["--device", args.device]

    print(f"Wrote class map: {class_map_out}")
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()

