# train_mil_from_normalized_embeddings.py
import math
import random
from pathlib import Path
from collections import defaultdict, Counter

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# =====================
# HARDCODED CONFIG
# =====================
EMBEDDINGS_H5_FILE = Path("swin_embeddings_normalized.h5")
METADATA_CSV       = Path("metadata_preprocessed_multiscale.csv")
MODEL_SAVE_PATH    = Path("mil_transformer_from_embeddings.pth")

# Training knobs (updated)
BATCH_SIZE   = 16
NUM_EPOCHS   = 10          
LR           = 1e-4
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PATIENCE     = 3          
MAX_PATCHES  = 1000        

# Transformer params (updated dropout)
EMBEDDING_DIM = 768
NUM_HEADS     = 8
NUM_LAYERS    = 4
DROPOUT       = 0.3        # was 0.1

# DataLoader perf knobs
NUM_WORKERS         = 8
PIN_MEMORY          = True
PREFETCH_FACTOR     = 2
PERSISTENT_WORKERS  = True

SEED = 42
random.seed(SEED); np.random.seed(SEED)
torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.benchmark = True

# =====================
# Helpers
# =====================
def norm_split(x: str) -> str:
    return str(x).strip().lower()

def norm_scale(x: str) -> str:
    s = str(x).strip().lower()
    return "10x" if "10" in s else ("20x" if "20" in s else s)

def stem_from_path(p: str) -> str:
    return Path(p).stem

def normalized_key(pid: str, split: str, scale: str, stem: str) -> str:
    return f"{pid}/{norm_split(split)}/{norm_scale(scale)}/{stem}"

# =====================
# Dataset (patient-level bags from normalized H5)
# =====================
class PatientMILDataset(Dataset):
    """
    Returns per-patient: (embeddings[N,D], scale_ids[N], label)
    label: MSS->1, else->0 (adjust if you need the opposite)
    """
    def __init__(self, h5_path, csv_path, split="train", max_patches=MAX_PATCHES):
        self.h5_path     = Path(h5_path)
        self.csv_path    = Path(csv_path)
        self.split       = norm_split(split)
        self.max_patches = max_patches

        df = pd.read_csv(self.csv_path)
        for col in ["patient_id", "split", "scale", "filepath", "label"]:
            if col not in df.columns:
                raise ValueError(f"CSV must contain column: {col}")

        df["split"] = df["split"].map(norm_split)
        df["scale"] = df["scale"].map(norm_scale)
        df = df[df["split"] == self.split].copy()
        df["stem"]  = df["filepath"].apply(stem_from_path)

        # group rows per patient
        self.rows_by_pid = defaultdict(list)
        for _, r in df.iterrows():
            sc_id = 0 if r["scale"] == "10x" else 1
            self.rows_by_pid[str(r["patient_id"]).strip()].append(
                (sc_id, r["stem"], r["scale"], r["split"], r["label"])
            )

        # label per patient (assumes consistent per patient)
        self.label_by_pid = {}
        for pid, rows in self.rows_by_pid.items():
            lbl = str(rows[0][4]).strip().lower()
            self.label_by_pid[pid] = 1 if lbl == "mss" else 0

        # coverage precheck: keep patients that have at least one key in H5
        all_patients = sorted(self.rows_by_pid.keys())
        covered = []
        with h5py.File(self.h5_path, "r") as hf:
            for pid in all_patients:
                for sc_id, stem, scale, spl, _lbl in self.rows_by_pid[pid]:
                    if normalized_key(pid, spl, scale, stem) in hf:
                        covered.append(pid)
                        break

        self.patient_ids = covered
        self.label_hist = Counter(self.label_by_pid[pid] for pid in self.patient_ids)

        print(f"[{self.split}] patients total in CSV: {df['patient_id'].nunique()}")
        print(f"[{self.split}] patients with ≥1 embedding in H5: {len(self.patient_ids)} "
              f"({len(self.patient_ids)/max(1,df['patient_id'].nunique()):.1%})")
        print(f"[{self.split}] class counts: {dict(self.label_hist)}")

    def __len__(self):
        return len(self.patient_ids)

    def __getitem__(self, idx):
        pid = self.patient_ids[idx]
        bag = list(self.rows_by_pid[pid])
        random.shuffle(bag)

        embs, scs = [], []
        count = 0
        with h5py.File(self.h5_path, "r") as hf:
            for sc_id, stem, scale, spl, _lbl in bag:
                if count >= self.max_patches:
                    break
                k = normalized_key(pid, spl, scale, stem)
                if k not in hf:
                    continue
                v = hf[k][()]  # (D,)
                if v.ndim != 1 or v.shape[0] != EMBEDDING_DIM:
                    continue
                embs.append(v)
                scs.append(sc_id)
                count += 1

        if len(embs) == 0:
            # If for some reason this patient bag ended up empty at runtime, resample a neighbor
            return self.__getitem__((idx + 1) % len(self.patient_ids))

        emb = torch.tensor(np.asarray(embs), dtype=torch.float32)  # (N,D)
        sc  = torch.tensor(np.asarray(scs),  dtype=torch.long)     # (N,)
        label = torch.tensor(self.label_by_pid[pid], dtype=torch.long)
        return emb, sc, label

# =====================
# Collate: pad variable-length sequences
# =====================
def collate_pad(batch):
    embs, scs, labels = zip(*batch)
    B = len(embs)
    D = embs[0].size(-1)
    lens = [e.size(0) for e in embs]
    L = max(lens)

    emb_pad = torch.zeros(B, L, D, dtype=torch.float32)
    sc_pad  = torch.zeros(B, L, dtype=torch.long)
    pad_mask = torch.ones(B, L, dtype=torch.bool)

    for i, (e, s) in enumerate(zip(embs, scs)):
        n = e.size(0)
        emb_pad[i, :n] = e
        sc_pad[i, :n]  = s
        pad_mask[i, :n] = False

    labels = torch.stack(labels).view(-1)
    return emb_pad, sc_pad, pad_mask, labels, lens

# =====================
# Positional encoding
# =====================
def sinusoidal_positional_encoding(L: int, D: int, device):
    pe = torch.zeros(L, D, device=device)
    position = torch.arange(0, L, dtype=torch.float32, device=device).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, D, 2, device=device).float() * (-math.log(10000.0) / D))
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe

# =====================
# Model: Transformer MIL (CLS pooling) with higher dropout
# =====================
class MultiScaleTransformerMIL(nn.Module):
    def __init__(self, embedding_dim, num_heads, num_layers, dropout):
        super().__init__()
        self.embedding_dim = embedding_dim

        self.scale_embeddings = nn.Embedding(2, embedding_dim)  # 10x/20x
        enc = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dropout=dropout,           # increased dropout
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc, num_layers=num_layers)

        self.cls_token  = nn.Parameter(torch.randn(1, 1, embedding_dim))
        self.input_norm = nn.LayerNorm(embedding_dim)
        self.proj       = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),       # increased dropout
            nn.Linear(256, 2),
        )

    def forward(self, emb_pad, sc_pad, pad_mask):
        B, L, D = emb_pad.shape
        x = emb_pad + self.scale_embeddings(sc_pad)
        pe = sinusoidal_positional_encoding(L, D, emb_pad.device)
        x = self.input_norm(x + pe.unsqueeze(0))
        x = self.proj(x)

        cls = self.cls_token.expand(B, 1, D)
        x = torch.cat([cls, x], dim=1)

        if pad_mask is not None:
            cls_mask = torch.zeros(B, 1, dtype=torch.bool, device=pad_mask.device)
            pad_mask_ext = torch.cat([cls_mask, pad_mask], dim=1)
        else:
            pad_mask_ext = None

        z = self.encoder(x, src_key_padding_mask=pad_mask_ext)
        cls_out = z[:, 0, :]
        return self.classifier(cls_out)

# =====================
# Loader helper
# =====================
def make_loader(dataset, shuffle):
    kwargs = dict(
        dataset=dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        collate_fn=collate_pad,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
    )
    if NUM_WORKERS > 0:
        kwargs.update(prefetch_factor=PREFETCH_FACTOR, persistent_workers=PERSISTENT_WORKERS)
    return DataLoader(**kwargs)

# =====================
# Train / Eval
# =====================
def train():
    print(f"Using device: {DEVICE}")

    train_ds = PatientMILDataset(EMBEDDINGS_H5_FILE, METADATA_CSV, split="train", max_patches=MAX_PATCHES)
    val_ds   = PatientMILDataset(EMBEDDINGS_H5_FILE, METADATA_CSV, split="test",  max_patches=MAX_PATCHES)
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise RuntimeError("No patients with resolvable embeddings found. Verify H5 layout and CSV consistency.")

    # class weights if imbalanced
    counts = train_ds.label_hist
    if 0 in counts and 1 in counts and min(counts.values()) > 0:
        total = counts[0] + counts[1]
        w0 = total / (2.0 * counts[0]); w1 = total / (2.0 * counts[1])
        class_weights = torch.tensor([w0, w1], device=DEVICE, dtype=torch.float32)
        print(f"Using class weights: {w0:.3f}, {w1:.3f}")
    else:
        class_weights = None

    train_loader = make_loader(train_ds, shuffle=True)
    val_loader   = make_loader(val_ds,   shuffle=False)

    model = MultiScaleTransformerMIL(
        embedding_dim=EMBEDDING_DIM,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
    ).to(DEVICE)

    # Regularized loss and optimizer
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

    # Plateau scheduler on val loss
    scheduler = ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-6
    )


    scaler = torch.amp.GradScaler(enabled=(DEVICE.type == "cuda"))

    best_val_loss = float("inf")
    patience_ctr = 0

    for epoch in range(NUM_EPOCHS):
        # ---- Train ----
        model.train()
        tr_loss, tr_correct, tr_total = 0.0, 0, 0
        for emb_pad, sc_pad, pad_mask, labels, _lens in tqdm(
            train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS} (Training)"
        ):
            emb_pad = emb_pad.to(DEVICE, non_blocking=True)
            sc_pad  = sc_pad.to(DEVICE, non_blocking=True)
            pad_mask= pad_mask.to(DEVICE, non_blocking=True)
            labels  = labels.to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=DEVICE.type, enabled=(DEVICE.type == "cuda")):
                logits = model(emb_pad, sc_pad, pad_mask)
                loss = criterion(logits, labels)

            # grad clipping with AMP
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            tr_loss   += loss.item()
            tr_correct+= (logits.argmax(dim=1) == labels).sum().item()
            tr_total  += labels.numel()

        epoch_loss = tr_loss / max(len(train_loader), 1)
        epoch_acc  = tr_correct / max(tr_total, 1)
        print(f"Epoch {epoch+1} - Train Loss: {epoch_loss:.4f}, Train Acc: {epoch_acc:.4f}")

        # ---- Val ----
        model.eval()
        va_loss, va_correct, va_total = 0.0, 0, 0
        with torch.no_grad():
            for emb_pad, sc_pad, pad_mask, labels, _lens in tqdm(
                val_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS} (Validation)"
            ):
                emb_pad = emb_pad.to(DEVICE, non_blocking=True)
                sc_pad  = sc_pad.to(DEVICE, non_blocking=True)
                pad_mask= pad_mask.to(DEVICE, non_blocking=True)
                labels  = labels.to(DEVICE, non_blocking=True)

                with torch.amp.autocast(device_type=DEVICE.type, enabled=(DEVICE.type == "cuda")):
                    logits = model(emb_pad, sc_pad, pad_mask)
                    loss = criterion(logits, labels)

                va_loss   += loss.item()
                va_correct+= (logits.argmax(dim=1) == labels).sum().item()
                va_total  += labels.numel()

        val_epoch_loss = va_loss / max(len(val_loader), 1)
        val_epoch_acc  = va_correct / max(va_total, 1)
        print(f"Epoch {epoch+1} - Val  Loss: {val_epoch_loss:.4f}, Val  Acc: {val_epoch_acc:.4f}")

        # Step LR scheduler on validation loss
        scheduler.step(val_epoch_loss)

        # Early stopping on val loss
        if val_epoch_loss < best_val_loss:
            best_val_loss = val_epoch_loss
            patience_ctr = 0
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print("New best model saved")
        else:
            patience_ctr += 1
            if patience_ctr >= PATIENCE:
                print("Early stopping triggered")
                break

    print(f"Training complete. Best Val Loss: {best_val_loss:.4f}")

# =====================
# Main
# =====================
if __name__ == "__main__":
    print(f"Using device: {DEVICE}")
    train()
