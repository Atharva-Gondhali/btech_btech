# regenerate_embeddings_normalized.py
import os
from pathlib import Path
from collections import Counter

import h5py
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# =====================
# HARDCODED CONFIG
# =====================
CSV = Path("metadata_preprocessed_multiscale.csv")
DATA_ROOT = Path("data_multiscale")
MODEL_CKPT = Path("swin_finetuned_model.pth")
OUT_H5 = Path("swin_embeddings_normalized.h5")

BATCH_SIZE = 128
NUM_WORKERS = 16
PREFETCH_FACTOR = 2
PERSISTENT_WORKERS = True

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OVERWRITE = True  # delete OUT_H5 if it exists

# =====================
# HELPERS
# =====================
def norm_split(x: str) -> str:
    return str(x).strip().lower()

def norm_scale(x: str) -> str:
    s = str(x).strip().lower()
    if s in {"10x", "10X"}: return "10x"
    if s in {"20x", "20X"}: return "20x"
    if "10" in s: return "10x"
    if "20" in s: return "20x"
    return s

def as_str(x) -> str:
    return str(x).strip()

def resolve_fp(data_root: Path, meta_csv_path: Path, p: str) -> Path:
    p_norm = p.replace("\\", "/").lstrip("/").lstrip("./")
    cand = (data_root / p_norm)
    if cand.exists(): return cand
    alt = (meta_csv_path.parent / p_norm).resolve()
    if alt.exists(): return alt
    parts = p_norm.split("/")
    if len(parts) > 1:
        alt2 = data_root / "/".join(parts[1:])
        if alt2.exists(): return alt2
    return cand

# =====================
# DATASET
# =====================
class PatchDataset(Dataset):
    def __init__(self, df, transform, data_root, csv_path):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.data_root = data_root
        self.csv_path = csv_path

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        fp = resolve_fp(self.data_root, self.csv_path, row.filepath)
        if not fp.exists():
            return None
        try:
            img = Image.open(fp).convert("RGB")
        except Exception:
            return None
        return (
            self.transform(img),
            str(row.patient_id),
            norm_split(row.split),
            norm_scale(row.scale),
            Path(row.filepath).stem,
        )

# =====================
# MAIN
# =====================
def main():
    if OUT_H5.exists() and OVERWRITE:
        OUT_H5.unlink()

    # --- Load CSV
    df = pd.read_csv(CSV)
    for col in ["patient_id", "split", "scale", "filepath"]:
        if col not in df.columns:
            raise ValueError(f"CSV must contain column: {col}")

    # --- Build feature extractor
    model = timm.create_model(
        "swin_tiny_patch4_window7_224",
        pretrained=False,
        num_classes=0,
        global_pool="avg",
    )
    state = torch.load(MODEL_CKPT, map_location="cpu")
    if any(k.startswith("backbone.") for k in state.keys()):
        state = {k.replace("backbone.", "", 1): v for k, v in state.items() if k.startswith("backbone.")}
    missing, unexpected = model.load_state_dict(state, strict=False)
    print("Loaded checkpoint. missing:", missing, "unexpected:", unexpected)

    model.eval().to(DEVICE)
    print(f"Using device: {DEVICE}")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    dataset = PatchDataset(df, transform, DATA_ROOT, CSV)
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        prefetch_factor=PREFETCH_FACTOR if NUM_WORKERS > 0 else None,
        persistent_workers=PERSISTENT_WORKERS if NUM_WORKERS > 0 else False,
        collate_fn=lambda batch: [b for b in batch if b is not None],  # drop missing
    )

    wrote = skipped_missing = skipped_exists = 0
    per_split = Counter()
    per_scale = Counter()

    with h5py.File(OUT_H5, "a") as hf, torch.no_grad():
        for batch in tqdm(loader, desc="Extracting embeddings"):
            if len(batch) == 0:
                continue
            imgs, pids, splits, scales, stems = zip(*batch)
            imgs = torch.stack(imgs).to(DEVICE, non_blocking=True)

            feats = model(imgs).detach().cpu().float().numpy()
            for i in range(len(feats)):
                key = f"{pids[i]}/{splits[i]}/{scales[i]}/{stems[i]}"
                if key in hf:
                    skipped_exists += 1
                    continue
                hf.create_dataset(key, data=feats[i], compression="gzip", compression_opts=9)
                wrote += 1
                per_split[splits[i]] += 1
                per_scale[scales[i]] += 1

    print("\nSummary")
    print("------")
    print(f"Wrote datasets: {wrote}")
    print(f"Skipped missing: {skipped_missing}, skipped exists: {skipped_exists}")
    print("Per-split counts:", dict(per_split))
    print("Per-scale counts:", dict(per_scale))
    print(f"Embeddings saved to: {OUT_H5}")


if __name__ == "__main__":
    main()
