from pathlib import Path
from collections import Counter

import h5py
import numpy as np
import pandas as pd
import timm
import torch
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# =====================
# CONFIG
# =====================
CSV = Path("metadata_preprocessed_multiscale.csv")
DATA_ROOT = Path("data_multiscale")
MODEL_CKPT = Path("swin_finetuned_model.pth")
OUT_H5 = Path("swin_embeddings_proper.h5")

BATCH_SIZE = 64
NUM_WORKERS = 8
PREFETCH_FACTOR = 2
PERSISTENT_WORKERS = True

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OVERWRITE = True          # if True, delete OUT_H5 if it exists
L2_NORMALIZE = True       # set False to keep raw pooled features
SEED = 42

# =====================
# SEEDING & CUDNN
# =====================
def set_seed(seed: int = 42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True  # helps when input size is fixed

set_seed(SEED)

# =====================
# HELPERS
# =====================
def norm_split(x: str) -> str:
    return str(x).strip().lower()

def norm_scale(x: str) -> str:
    s = str(x).strip().lower()
    if s in {"10x", "10X"}: 
        return "10x"
    if s in {"20x", "20X"}: 
        return "20x"
    if "10" in s: 
        return "10x"
    if "20" in s: 
        return "20x"
    return s

def as_str(x) -> str:
    # ensure patient_id stays string (avoid float/NaN surprises)
    return str(x).strip()

def resolve_fp(data_root: Path, meta_csv_path: Path, p: str) -> Path:
    # Robust path resolver (handles leading ./, \, and nested roots)
    p_norm = str(p).replace("\\", "/").lstrip("/").lstrip("./")
    cand = (data_root / p_norm)
    if cand.exists(): 
        return cand
    alt = (meta_csv_path.parent / p_norm).resolve()
    if alt.exists(): 
        return alt
    parts = p_norm.split("/")
    if len(parts) > 1:
        alt2 = data_root / "/".join(parts[1:])
        if alt2.exists(): 
            return alt2
    return cand  # may not exist; caller checks

def load_swin_feature_extractor(ckpt_path: Path, device: torch.device):
    """
    Build a Swin-T model that outputs pooled features (B, D) and
    load your fine-tuned backbone weights. Safely handle checkpoints
    saved as either:
      - Whole model with 'backbone.' prefix (from your CombinedModel), or
      - Direct timm backbone state dict (no prefix).
    """
    # num_classes=0 + global_pool="avg" → forward returns (B, D)
    model = timm.create_model(
        "swin_tiny_patch4_window7_224",
        pretrained=False,
        num_classes=0,
        global_pool="avg",
    )

    state = torch.load(ckpt_path, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]

    # Strip 'backbone.' if present, and ignore aggregator.* keys
    cleaned = {}
    for k, v in state.items():
        if k.startswith("backbone."):
            cleaned[k.replace("backbone.", "", 1)] = v
        elif k.startswith("aggregator.") or k.startswith("head.") or k.startswith("fc."):
            # skip classification heads
            continue
        else:
            # might already be timm-style keys
            cleaned[k] = v

    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    print("Checkpoint loaded.")
    if missing:
        print("  Missing keys:", missing)
    if unexpected:
        print("  Unexpected keys:", unexpected)

    model.eval().to(device)
    # channels_last can speed up inference on recent GPUs
    model = model.to(memory_format=torch.channels_last)
    return model

# =====================
# DATASET
# =====================
class PatchDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform, data_root: Path, csv_path: Path):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.data_root = data_root
        self.csv_path = csv_path

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        pid = as_str(row["patient_id"])
        split = norm_split(row["split"])
        scale = norm_scale(row["scale"])
        rel = as_str(row["filepath"])
        fp = resolve_fp(self.data_root, self.csv_path, rel)

        if not fp.exists():
            return None

        try:
            img = Image.open(fp).convert("RGB")
        except Exception:
            return None

        x = self.transform(img)
        stem = Path(rel).stem  # filename without extension
        return x, pid, split, scale, stem

# =====================
# MAIN
# =====================
def main():
    # Validate CSV
    if not CSV.exists():
        raise FileNotFoundError(f"CSV not found: {CSV}")
    df = pd.read_csv(CSV)

    required_cols = ["patient_id", "split", "scale", "filepath"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"CSV must contain column: {col}")

    # Build feature extractor
    if not MODEL_CKPT.exists():
        raise FileNotFoundError(f"Checkpoint not found: {MODEL_CKPT}")
    model = load_swin_feature_extractor(MODEL_CKPT, DEVICE)
    print(f"Using device: {DEVICE}")

    # Transforms must match training (ImageNet stats)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    # DataLoader
    dataset = PatchDataset(df, transform, DATA_ROOT, CSV)
    def _collate(batch):
        # drop Nones (missing/corrupt images)
        batch = [b for b in batch if b is not None]
        if not batch:
            return None
        xs, pids, splits, scales, stems = zip(*batch)
        return torch.stack(xs), pids, splits, scales, stems

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        prefetch_factor=PREFETCH_FACTOR if NUM_WORKERS > 0 else None,
        persistent_workers=PERSISTENT_WORKERS if NUM_WORKERS > 0 else False,
        collate_fn=_collate,
    )

    # Prepare output
    if OUT_H5.exists() and OVERWRITE:
        OUT_H5.unlink()

    wrote = skipped_exists = 0
    per_split = Counter()
    per_scale = Counter()

    # Inference loop
    with h5py.File(OUT_H5, "a") as hf, torch.no_grad():
        for batch in tqdm(loader, desc="Extracting embeddings"):
            if batch is None:
                continue

            imgs, pids, splits, scales, stems = batch
            imgs = imgs.to(DEVICE, non_blocking=True).to(memory_format=torch.channels_last)

            feats = model(imgs)           # (B, D) pooled features
            feats = feats.float()

            if L2_NORMALIZE:
                # Safe L2 normalization
                norms = torch.linalg.norm(feats, dim=1, keepdim=True).clamp_min(1e-12)
                feats = feats / norms

            feats_np = feats.detach().cpu().numpy()  # float32

            # Write each vector under: patient_id/split/scale/stem
            for i in range(feats_np.shape[0]):
                key = f"{pids[i]}/{splits[i]}/{scales[i]}/{stems[i]}"
                if key in hf:
                    skipped_exists += 1
                    continue
                hf.create_dataset(key, data=feats_np[i], compression="gzip", compression_opts=9)
                wrote += 1
                per_split[splits[i]] += 1
                per_scale[scales[i]] += 1

    # Summary
    print("\nSummary")
    print("------")
    print(f"Wrote embeddings: {wrote}")
    print(f"Skipped existing keys: {skipped_exists}")
    print("Per-split counts:", dict(per_split))
    print("Per-scale counts:", dict(per_scale))
    print(f"Embeddings saved to: {OUT_H5}")

if __name__ == "__main__":
    main()
