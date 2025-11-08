# regen_embeddings_canonical.py
import os
from pathlib import Path
from collections import Counter
import h5py
import numpy as np
import pandas as pd
import timm
import torch
import torchvision.transforms as transforms
from PIL import Image, ImageFile
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

ImageFile.LOAD_TRUNCATED_IMAGES = True

# CONFIG - edit paths if needed
CSV = Path("metadata_preprocessed_multiscale.csv")
DATA_ROOT = Path("Data_Preprocessed_Multi")
MODEL_CKPT = Path("swin_finetuned_model.pth")
OUT_H5 = Path("swin_embeddings_corrected.h5")

BATCH_SIZE = 128
NUM_WORKERS = 6
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OVERWRITE = True

EMBEDDING_DIM = 768  # ensure this matches your swin variant
def safe_collate(batch):
    return [x for x in batch if x is not None]
# Helpers
def norm_split(x: str) -> str:
    return str(x).strip().lower()

def norm_scale(x: str) -> str:
    s = str(x).strip().lower()
    if "10" in s: return "10x"
    if "20" in s: return "20x"
    return s

def resolve_fp(data_root: Path, meta_csv_path: Path, p: str) -> Path:
    p_norm = str(p).replace("\\", "/").lstrip("/").lstrip("./")
    cand = (data_root / p_norm)
    if cand.exists(): return cand
    alt = (meta_csv_path.parent / p_norm).resolve()
    if alt.exists(): return alt
    parts = p_norm.split("/")
    if len(parts) > 1:
        alt2 = data_root.joinpath(*parts[1:])
        if alt2.exists(): return alt2
    return cand

# Dataset for raw patch images (reads CSV rows)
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
        img_t = self.transform(img)
        # return tensor, metadata needed for key
        return img_t, str(row.patient_id).strip(), norm_split(row.split), norm_scale(row.scale), Path(row.filepath).stem

def make_model():
    # Create backbone that returns pooled features (num_classes=0 with global_pool='avg')
    model = timm.create_model("swin_tiny_patch4_window7_224", pretrained=False, num_classes=0, global_pool="avg")
    # Load checkpoint robustly (strip prefixes if present)
    state = torch.load(MODEL_CKPT, map_location="cpu")
    if isinstance(state, dict) and any(k.startswith("backbone.") for k in state.keys()):
        state = {k.replace("backbone.", "", 1): v for k, v in state.items() if k.startswith("backbone.")}
    # If checkpoint is full model state_dict with 'model.' prefixes, try stripping common prefixes
    if isinstance(state, dict) and not set(model.state_dict().keys()).issubset(set(state.keys())):
        # attempt to strip a single top-level prefix (e.g., "module." or "model.")
        stripped = {}
        for k, v in state.items():
            k2 = k
            if k.startswith("module."):
                k2 = k[len("module."):]
            if k2 in model.state_dict():
                stripped[k2] = v
        if stripped:
            state = stripped
    missing, unexpected = model.load_state_dict(state, strict=False)
    print("Loaded checkpoint. missing_keys:", missing, "unexpected_keys:", unexpected)
    model.eval().to(DEVICE)
    return model

def main():
    if OUT_H5.exists() and OVERWRITE:
        OUT_H5.unlink()

    df = pd.read_csv(CSV)
    for col in ["patient_id", "split", "scale", "filepath"]:
        if col not in df.columns:
            raise ValueError(f"CSV must contain column: {col}")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    ds = PatchDataset(df, transform, DATA_ROOT, CSV)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
                    pin_memory=True, collate_fn=safe_collate)


    model = make_model()

    wrote = 0
    skipped_missing = 0
    per_split = Counter()
    per_scale = Counter()   

    with h5py.File(OUT_H5, "a") as hf, torch.no_grad():
        for batch in tqdm(loader, desc="Extracting embeddings"):
            if len(batch) == 0:
                continue
            imgs, pids, splits, scales, stems = zip(*batch)
            imgs = torch.stack(imgs).to(DEVICE, non_blocking=True)

            feats = model(imgs)  # should be (B, D) due to global_pool='avg'
            feats = feats.detach().cpu().numpy()
            # L2 normalize per-sample for stability
            norms = np.linalg.norm(feats, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            feats = feats / norms

            for i in range(len(feats)):
                pid = str(pids[i]).strip()
                spl = str(splits[i]).strip().lower()
                sc = str(scales[i]).strip().lower()
                stem = stems[i]
                key = f"{pid}/{norm_split(spl)}/{norm_scale(sc)}/{stem}"
                # write dataset if not present
                if key in hf:
                    skipped_missing += 1
                    continue
                hf.create_dataset(key, data=feats[i], compression="gzip", compression_opts=6)
                wrote += 1
                per_split[spl] += 1
                per_scale[sc] += 1

    print("\nSummary")
    print("------")
    print(f"Wrote embeddings: {wrote}")
    print(f"Skipped existing: {skipped_missing}")
    print("Per-split counts:", dict(per_split))
    print("Per-scale counts:", dict(per_scale))
    print(f"Saved embeddings to: {OUT_H5}")

if __name__ == "__main__":
    main()
