# swin_train_minimal.py
import random
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# =====================
# CONFIG
# =====================
DATA_ROOT = Path("data_multiscale")                 # contains image patches
METADATA_CSV = Path("metadata_preprocessed_multiscale.csv")

TRAINED_MODEL_PATH = Path("swin_finetuned_model.pth")

EMBEDDING_DIM = 768
BATCH_SIZE = 32
NUM_EPOCHS = 20
LEARNING_RATE_SWIN = 1e-5
LEARNING_RATE_AGG = 1e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PATIENCE = 3
MAX_PATCHES_PER_PATIENT = 64          # cap per-scale patches per patient
SEED = 42

# DataLoader perf knobs
NUM_WORKERS = 8
PREFETCH_FACTOR = 2
PERSISTENT_WORKERS = True
PIN_MEMORY = True

# =====================
# REPRO & PERF
# =====================
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.benchmark = True  # faster with fixed input sizes

# =====================
# PATH RESOLVER
# =====================
def resolve_fp(p: str) -> Path:
    """
    Robust path resolver for CSV filepaths.
    Tries DATA_ROOT/<p>, CSV_dir/<p>, and DATA_ROOT/<p without first segment>.
    """
    p_norm = str(p).replace("\\", "/").lstrip("/").lstrip("./")
    cand = (DATA_ROOT / p_norm)
    if cand.exists():
        return cand

    meta_dir = METADATA_CSV.parent
    alt = (meta_dir / p_norm).resolve()
    if alt.exists():
        return alt

    parts = p_norm.split("/")
    if len(parts) > 1:
        alt2 = DATA_ROOT / "/".join(parts[1:])
        if alt2.exists():
            return alt2

    return cand  # caller may check .exists()

# =====================
# DATASET
# =====================
class PatientImageDataset(Dataset):
    """
    Returns per-patient: (images_10x (N,3,224,224), images_20x (M,3,224,224), label(0/1)).
    Label mapping: MSS -> 1, else -> 0 (adjust if needed).
    """
    def __init__(self, metadata_csv: Path, split="train", transform=None):
        self.split = split
        self.transform = transform
        self.metadata = pd.read_csv(metadata_csv)

        if "split" not in self.metadata.columns or "patient_id" not in self.metadata.columns:
            raise ValueError("CSV must contain 'split' and 'patient_id' columns")

        self.metadata = self.metadata[self.metadata["split"] == self.split]
        self.patient_groups = self.metadata.groupby("patient_id")
        self.patient_ids = sorted(self.patient_groups.groups.keys())

        # Optional quick check on a few files
        if len(self.metadata) > 0:
            sample_rows = self.metadata.sample(n=min(5, len(self.metadata)), random_state=SEED)
            missing = [
                r["filepath"]
                for _, r in sample_rows.iterrows()
                if not resolve_fp(r["filepath"]).exists()
            ]
            if missing:
                print("Warning: sample files not found. First few:", missing[:3])

        self.patches_by_patient = {pid: self.patient_groups.get_group(pid) for pid in self.patient_ids}

    def __len__(self):
        return len(self.patient_ids)

    def __getitem__(self, idx):
        patient_id = self.patient_ids[idx]
        patient_data = self.patches_by_patient[patient_id]

        # Label mapping
        label_str = str(patient_data["label"].iloc[0])
        label = 1 if label_str == "MSS" else 0

        # Sample per-scale patches
        p10 = patient_data[patient_data["scale"] == "10x"]
        if len(p10) > MAX_PATCHES_PER_PATIENT:
            p10 = p10.sample(n=MAX_PATCHES_PER_PATIENT, replace=False, random_state=SEED)

        p20 = patient_data[patient_data["scale"] == "20x"]
        if len(p20) > MAX_PATCHES_PER_PATIENT:
            p20 = p20.sample(n=MAX_PATCHES_PER_PATIENT, replace=False, random_state=SEED)

        # Load & transform images
        imgs10 = []
        for _, row in p10.iterrows():
            fp = resolve_fp(row["filepath"])
            if not fp.exists():
                raise FileNotFoundError(f"Missing file: {fp} (from CSV: {row['filepath']})")
            img = Image.open(fp).convert("RGB")
            img = self.transform(img) if self.transform else img
            imgs10.append(img)

        imgs20 = []
        for _, row in p20.iterrows():
            fp = resolve_fp(row["filepath"])
            if not fp.exists():
                raise FileNotFoundError(f"Missing file: {fp} (from CSV: {row['filepath']})")
            img = Image.open(fp).convert("RGB")
            img = self.transform(img) if self.transform else img
            imgs20.append(img)

        t10 = torch.stack(imgs10) if imgs10 else torch.empty(0, 3, 224, 224)
        t20 = torch.stack(imgs20) if imgs20 else torch.empty(0, 3, 224, 224)

        return t10, t20, torch.tensor(label, dtype=torch.long)

# =====================
# COLLATE — variable-length batching
# =====================
def collate_varlen(batch):
    """
    Batch of length B, where each item is (t10 (N_i,3,224,224), t20 (M_i,3,224,224), label).
    Return concatenated patches (sum_N x 3 x 224 x 224), per-patient sizes, and labels (B,).
    """
    t10_list, t20_list, labels = zip(*batch)
    sizes10 = [x.size(0) for x in t10_list]
    sizes20 = [x.size(0) for x in t20_list]

    cat10 = torch.cat(t10_list, dim=0) if sum(sizes10) > 0 else torch.empty(0, 3, 224, 224)
    cat20 = torch.cat(t20_list, dim=0) if sum(sizes20) > 0 else torch.empty(0, 3, 224, 224)
    labels = torch.stack(labels).view(-1)
    return cat10, cat20, sizes10, sizes20, labels

# =====================
# MODEL
# =====================
class CombinedModel(nn.Module):
    def __init__(self, embedding_dim: int):
        super().__init__()
        # Swin-T backbone; timm will return (B, D) since we'll pool manually
        self.backbone = timm.create_model("swin_tiny_patch4_window7_224", pretrained=True)
        # Remove classification head; keep features
        if hasattr(self.backbone, "head"):
            self.backbone.head = nn.Identity()
        elif hasattr(self.backbone, "head_drop"):
            self.backbone.head_drop = nn.Identity()

        self.aggregator = nn.Sequential(
            nn.Linear(embedding_dim * 2, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 2),
        )

    @staticmethod
    def _pool_backbone_out(y: torch.Tensor) -> torch.Tensor:
        """
        Convert backbone output to (B, D) by averaging spatial/token dims.
        Supports shapes: (B,D), (B,L,D), (B,D,L), (B,D,H,W), (B,H,W,D).
        """
        if y.dim() == 2:
            return y
        if y.dim() == 3:
            if y.shape[-1] == EMBEDDING_DIM:   # (B, L, D)
                return y.mean(dim=1)
            if y.shape[1] == EMBEDDING_DIM:    # (B, D, L)
                return y.mean(dim=2)
            return y.mean(dim=tuple(range(1, y.dim())))
        if y.dim() == 4:
            if y.shape[1] == EMBEDDING_DIM:    # (B, D, H, W)
                return y.mean(dim=(2, 3))
            if y.shape[-1] == EMBEDDING_DIM:   # (B, H, W, D)
                return y.mean(dim=(1, 2))
            return y.mean(dim=tuple(range(1, y.dim()))).view(y.size(0), -1)
        return y.mean(dim=tuple(range(1, y.dim()))).view(y.size(0), -1)

    def encode_patches(self, patches: torch.Tensor) -> torch.Tensor:
        """
        patches: (K, 3, 224, 224) possibly empty. Returns (K, D).
        """
        if patches.numel() == 0:
            return torch.empty(0, EMBEDDING_DIM, device=patches.device)
        y = self.backbone(patches)
        y = self._pool_backbone_out(y)   # (K, D)
        return y

    @staticmethod
    def _mean_per_patient(E: torch.Tensor, sizes: List[int], D: int, device: torch.device) -> torch.Tensor:
        """
        E: (sum_N, D) embeddings for concatenated patches (one scale).
        sizes: list of N_i per patient. Returns (B, D) mean embedding per patient.
        """
        B = len(sizes)
        if E.numel() == 0:
            return torch.zeros(B, D, device=device)
        splits = torch.split(E, sizes, dim=0)
        out = []
        for s in splits:
            if s.numel() == 0:
                out.append(torch.zeros(1, D, device=device))
            else:
                out.append(s.mean(dim=0, keepdim=True))
        return torch.cat(out, dim=0)  # (B, D)

    def aggregate_batch(self, cat10, cat20, sizes10, sizes20) -> torch.Tensor:
        """
        cat10: (sum_N10,3,224,224), cat20: (sum_N20,3,224,224)
        sizes10/sizes20: lists of per-patient patch counts
        Returns logits: (B, 2)
        """
        dev = cat10.device if cat10.numel() > 0 else (cat20.device if cat20.numel() > 0 else next(self.parameters()).device)
        e10 = self.encode_patches(cat10)  # (sum_N10, D)
        e20 = self.encode_patches(cat20)  # (sum_N20, D)

        a10 = self._mean_per_patient(e10, sizes10, EMBEDDING_DIM, dev)  # (B, D)
        a20 = self._mean_per_patient(e20, sizes20, EMBEDDING_DIM, dev)  # (B, D)

        combined = torch.cat([a10, a20], dim=1)  # (B, 2D)
        logits = self.aggregator(combined)       # (B, 2)
        return logits

# =====================
# TRAIN / EVAL
# =====================
def train_and_save_combined_model():
    print(f"Using device: {DEVICE}")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    model = CombinedModel(embedding_dim=EMBEDDING_DIM).to(DEVICE)
    model = model.to(memory_format=torch.channels_last)

    # Freeze all backbone params first; unfreeze last stage for light finetuning
    for p in model.backbone.parameters():
        p.requires_grad = False
    if hasattr(model.backbone, "layers"):
        for p in model.backbone.layers[-1].parameters():
            p.requires_grad = True
    elif hasattr(model.backbone, "stages"):
        for p in model.backbone.stages[-1].parameters():
            p.requires_grad = True

    optimizer = optim.Adam(
        [
            {"params": [p for p in model.backbone.parameters() if p.requires_grad], "lr": LEARNING_RATE_SWIN},
            {"params": model.aggregator.parameters(), "lr": LEARNING_RATE_AGG},
        ]
    )
    criterion = nn.CrossEntropyLoss()
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=PATIENCE)
    scaler = torch.amp.GradScaler(enabled=(DEVICE.type == "cuda"))

    # Datasets & loaders
    train_dataset = PatientImageDataset(METADATA_CSV, split="train", transform=transform)
    val_dataset   = PatientImageDataset(METADATA_CSV, split="test",  transform=transform)

    loader_args = dict(
        pin_memory=PIN_MEMORY,
        num_workers=NUM_WORKERS,
        collate_fn=collate_varlen,
        batch_size=BATCH_SIZE,
    )
    if NUM_WORKERS > 0:
        loader_args.update(prefetch_factor=PREFETCH_FACTOR, persistent_workers=PERSISTENT_WORKERS)

    train_loader = DataLoader(train_dataset, shuffle=True, **loader_args)
    val_loader   = DataLoader(val_dataset,   shuffle=False, **loader_args)

    best_val_acc = 0.0
    patience_counter = 0

    for epoch in range(NUM_EPOCHS):
        # ---- Train ----
        model.train()
        train_loss = 0.0
        train_corrects = 0
        total_train = 0

        for cat10, cat20, sizes10, sizes20, labels in tqdm(
            train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS} (Training)"
        ):
            if cat10.numel() == 0 and cat20.numel() == 0:
                continue

            labels = labels.to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=DEVICE.type, enabled=(DEVICE.type == "cuda")):
                logits = model.aggregate_batch(
                    cat10.to(DEVICE, non_blocking=True).to(memory_format=torch.channels_last),
                    cat20.to(DEVICE, non_blocking=True).to(memory_format=torch.channels_last),
                    sizes10, sizes20,
                )
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item()
            preds = logits.argmax(dim=1)
            train_corrects += (preds == labels).sum().item()
            total_train += labels.numel()

        if total_train == 0:
            print("No training samples processed this epoch.")
            break

        epoch_loss = train_loss / max(1, len(train_loader))
        epoch_acc = train_corrects / max(1, total_train)
        print(f"Epoch {epoch+1} - Train Loss: {epoch_loss:.4f}, Train Acc: {epoch_acc:.4f}")

        # ---- Validation ----
        model.eval()
        val_loss = 0.0
        val_corrects = 0
        total_val = 0

        with torch.no_grad():
            for cat10, cat20, sizes10, sizes20, labels in tqdm(
                val_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS} (Validation)"
            ):
                if cat10.numel() == 0 and cat20.numel() == 0:
                    continue

                labels = labels.to(DEVICE, non_blocking=True)

                with torch.amp.autocast(device_type=DEVICE.type, enabled=(DEVICE.type == "cuda")):
                    logits = model.aggregate_batch(
                        cat10.to(DEVICE, non_blocking=True).to(memory_format=torch.channels_last),
                        cat20.to(DEVICE, non_blocking=True).to(memory_format=torch.channels_last),
                        sizes10, sizes20,
                    )
                    loss = criterion(logits, labels)

                val_loss += loss.item()
                preds = logits.argmax(dim=1)
                val_corrects += (preds == labels).sum().item()
                total_val += labels.numel()

        if total_val == 0:
            print("No validation samples processed this epoch.")
            break

        val_epoch_loss = val_loss / max(1, len(val_loader))
        val_epoch_acc  = val_corrects / max(1, total_val)
        print(f"Epoch {epoch+1} - Val Loss: {val_epoch_loss:.4f}, Val Acc: {val_epoch_acc:.4f}")

        scheduler.step(val_epoch_loss)

        if val_epoch_acc > best_val_acc:
            best_val_acc = val_epoch_acc
            patience_counter = 0
            torch.save(model.state_dict(), TRAINED_MODEL_PATH)
            print("New best model saved")
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print("Early stopping triggered")
                break

    print(f"Training complete. Best Val Acc: {best_val_acc:.4f}")

# =====================
# MAIN
# =====================
if __name__ == "__main__":
    # Basic preflight
    problems = []
    if not DATA_ROOT.exists():
        problems.append(f"DATA_ROOT not found: {DATA_ROOT.resolve()}")
    if not METADATA_CSV.exists():
        problems.append(f"METADATA_CSV not found: {METADATA_CSV.resolve()}")
    if problems:
        raise FileNotFoundError("Setup problems:\n- " + "\n- ".join(problems))

    train_and_save_combined_model()
