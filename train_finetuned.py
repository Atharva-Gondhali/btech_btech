# train_mil_from_normalized_embeddings_attn_tuned.py
import json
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
from torch.optim.lr_scheduler import OneCycleLR
from torch.optim.swa_utils import AveragedModel, SWALR, update_bn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    accuracy_score, balanced_accuracy_score, f1_score
)
from tqdm import tqdm

# =====================
# CONFIG
# =====================
EMBEDDINGS_H5_FILE = Path("swin_embeddings_normalized.h5")
METADATA_CSV       = Path("metadata_preprocessed_multiscale.csv")
MODEL_SAVE_PATH    = Path("mil_transformer_from_embeddings_attn_tuned.pth")
THRESHOLD_JSON     = Path("mil_transformer_best_threshold.json")

# Training knobs
BATCH_SIZE        = 512
NUM_EPOCHS        = 25
BASE_LR           = 1e-4          # base/reference LR (OneCycle uses a max_lr below)
MAX_LR            = 2e-4          # OneCycle max LR (reduced from 3e-4)
WEIGHT_DECAY      = 1e-4
DEVICE            = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PATIENCE          = 4             # early stop on val loss
MAX_PATCHES       = 384           # per patient per epoch (balanced across scales)
GRAD_CLIP_NORM    = 1.0
USE_TOKEN_DROPOUT = True
TOKEN_DROP_PROB   = 0.30

# SWA
USE_SWA           = True
SWA_PCT_START     = 0.7           # start SWA at 70% of training
SWA_LR            = 1e-4

# Transformer params
EMBEDDING_DIM = 768
NUM_HEADS     = 8
NUM_LAYERS    = 4
DROPOUT       = 0.1               # moderate dropout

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
# Dataset (patient-level bags from normalized H5), with per-scale quotas
# =====================
class PatientMILDataset(Dataset):
    """
    Returns per-patient: (embeddings[N,D], scale_ids[N], label)
    label mapping: MSS -> 1, anything else -> 0 (change if needed)
    """
    def __init__(self, h5_path, csv_path, split="train", max_patches=MAX_PATCHES):
        self.h5_path     = Path(h5_path)
        self.csv_path    = Path(csv_path)
        self.split       = norm_split(split)
        self.max_patches = int(max_patches)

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

    def _balanced_take(self, bag):
        """Balanced per-scale sampling up to max_patches."""
        if self.max_patches <= 0:
            take = bag
        else:
            bag_10 = [x for x in bag if x[0] == 0]
            bag_20 = [x for x in bag if x[0] == 1]
            quota_10 = self.max_patches // 2
            quota_20 = self.max_patches - quota_10
            random.shuffle(bag_10)
            random.shuffle(bag_20)
            take = bag_10[:quota_10] + bag_20[:quota_20]
            random.shuffle(take)
        return take

    def __getitem__(self, idx):
        pid = self.patient_ids[idx]
        bag = list(self.rows_by_pid[pid])
        random.shuffle(bag)
        bag = self._balanced_take(bag)
    
        embs, scs = [], []
        # ensure we have a lightweight fallback logging counter on the instance
        if not hasattr(self, "_fallback_log_counter"):
            self._fallback_log_counter = 0
            self._fallback_used = 0
    
        with h5py.File(self.h5_path, "r") as hf:
            for sc_id, stem, scale, spl, _lbl in bag:
                # canonical key first, then several fallbacks (including plain stem)
                candidates = [
                    f"{pid}/{norm_split(spl)}/{norm_scale(scale)}/{stem}",
                    f"{pid}/{norm_scale(scale)}/{stem}",
                    f"{norm_split(spl)}/{norm_scale(scale)}/{stem}",
                    stem  # current H5 uses plain stems
                ]
    
                found_key = None
                for cand in candidates:
                    if cand in hf:
                        found_key = cand
                        break
                    
                if found_key is None:
                    continue
                
                # count fallback usage (only count when not the canonical first candidate)
                if found_key != candidates[0]:
                    self._fallback_used += 1
    
                v = hf[found_key][()]  # expect (D,)
                if v.ndim != 1 or v.shape[0] != EMBEDDING_DIM:
                    continue
                embs.append(v)
                scs.append(sc_id)
    
        # occasional lightweight logging so stdout isn't flooded
        self._fallback_log_counter += 1
        if self._fallback_log_counter % 1000 == 0:
            print(f"[PatientMILDataset] fallback hits so far: {self._fallback_used} (checked {self._fallback_log_counter} patients)")
    
        if len(embs) == 0:  # rare: resample neighbor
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
# Attention MIL Pooling (gated attention)
# =====================
class AttentionMILPool(nn.Module):
    def __init__(self, d_model, d_att=256, dropout=0.0):
        super().__init__()
        self.att_a = nn.Linear(d_model, d_att)
        self.att_b = nn.Linear(d_model, d_att)
        self.att_c = nn.Linear(d_att, 1, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # x: (B,L,D), mask: (B,L) True=PAD
        h = torch.tanh(self.att_a(x)) * torch.sigmoid(self.att_b(x))
        h = self.dropout(h)
        a = self.att_c(h).squeeze(-1)  # (B,L)
        if mask is not None:
            a = a.masked_fill(mask, float("-inf"))
        w = torch.softmax(a, dim=1)    # (B,L)
        z = torch.bmm(w.unsqueeze(1), x).squeeze(1)  # (B,D)
        return z, w

# =====================
# Model: Transformer + Attention MIL pooling
# =====================
class MultiScaleTransformerMIL(nn.Module):
    def __init__(self, embedding_dim, num_heads, num_layers, dropout, token_drop_p=0.0):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.token_drop_p = float(token_drop_p)

        self.scale_embeddings = nn.Embedding(2, embedding_dim)  # 10x/20x
        enc = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc, num_layers=num_layers)

        self.input_norm = nn.LayerNorm(embedding_dim)
        self.proj       = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.pool = AttentionMILPool(embedding_dim, d_att=256, dropout=dropout*0.5)

        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1),  # binary logit
        )

    def _apply_token_dropout(self, x, mask):
        # x: (B,L,D); mask: True=PAD
        if (not self.training) or self.token_drop_p <= 0.0:
            return x, mask
        keep = torch.rand_like(mask, dtype=torch.float32) > self.token_drop_p
        keep = keep | mask  # never drop padded
        # ensure at least one kept per bag (pick first non-pad)
        first_real = (~mask).float().argmax(dim=1)
        keep[torch.arange(x.size(0), device=x.device), first_real] = True
        new_mask = mask | (~keep)
        x = x.masked_fill((~keep).unsqueeze(-1), 0.0)
        return x, new_mask

    def forward(self, emb_pad, sc_pad, pad_mask):
        B, L, D = emb_pad.shape
        x = emb_pad + self.scale_embeddings(sc_pad)
        pe = sinusoidal_positional_encoding(L, D, emb_pad.device)
        x = self.input_norm(x + pe.unsqueeze(0))
        x = self.proj(x)

        # stochastic token dropout
        x, eff_mask = self._apply_token_dropout(x, pad_mask)

        z = self.encoder(x, src_key_padding_mask=eff_mask)  # (B,L,D)
        z, _w = self.pool(z, mask=eff_mask)                 # (B,D)
        logit = self.classifier(z).squeeze(-1)              # (B,)
        return logit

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
# Metrics helpers
# =====================
def compute_classification_metrics(y_true, prob, thr=0.5):
    pred = (prob >= thr).astype(int)
    acc  = accuracy_score(y_true, pred)
    bacc = balanced_accuracy_score(y_true, pred)
    f1   = f1_score(y_true, pred, zero_division=0)
    try:
        auc = roc_auc_score(y_true, prob)
    except ValueError:
        auc = float("nan")
    try:
        ap  = average_precision_score(y_true, prob)
    except ValueError:
        ap = float("nan")
    return {"acc": acc, "bacc": bacc, "f1": f1, "auc": auc, "ap": ap}

def search_best_threshold(y_true, prob, metric="acc"):
    # grid search between 0.05 and 0.95
    thrs = np.linspace(0.05, 0.95, 181)
    best_thr, best_val = 0.5, -1.0
    for t in thrs:
        m = compute_classification_metrics(y_true, prob, thr=t)[metric]
        if m > best_val:
            best_val, best_thr = m, t
    return float(best_thr), float(best_val)

# =====================
# Train / Eval
# =====================
def train():
    print(f"Using device: {DEVICE}")

    train_ds = PatientMILDataset(EMBEDDINGS_H5_FILE, METADATA_CSV, split="train", max_patches=MAX_PATCHES)
    val_ds   = PatientMILDataset(EMBEDDINGS_H5_FILE, METADATA_CSV, split="test",  max_patches=MAX_PATCHES)
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise RuntimeError("No patients with resolvable embeddings found. Verify H5 layout and CSV consistency.")

    # pos_weight for BCE (positive class = 1 = MSS by current mapping)
    counts = train_ds.label_hist
    pos_weight = None
    if 0 in counts and 1 in counts and min(counts.values()) > 0:
        # pos_weight = #neg / #pos
        pos_weight = torch.tensor([(counts[0] / counts[1])], device=DEVICE, dtype=torch.float32)
        print(f"Using pos_weight for BCE: {pos_weight.item():.3f}")

    train_loader = make_loader(train_ds, shuffle=True)
    val_loader   = make_loader(val_ds,   shuffle=False)

    model = MultiScaleTransformerMIL(
        embedding_dim=EMBEDDING_DIM,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
        token_drop_p=(TOKEN_DROP_PROB if USE_TOKEN_DROPOUT else 0.0),
    ).to(DEVICE)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.AdamW(model.parameters(), lr=BASE_LR, weight_decay=WEIGHT_DECAY)

    steps_per_epoch = max(1, len(train_loader))
    scheduler = OneCycleLR(
        optimizer,
        max_lr=MAX_LR,
        epochs=NUM_EPOCHS,
        steps_per_epoch=steps_per_epoch,
        pct_start=0.1,
        div_factor=10.0,
        final_div_factor=100.0,
        anneal_strategy="cos",
    )

    use_amp = (DEVICE.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    # SWA setup
    swa_start_epoch = int(NUM_EPOCHS * SWA_PCT_START)
    swa_model = AveragedModel(model).to(DEVICE) if USE_SWA else None
    swa_scheduler = SWALR(optimizer, swa_lr=SWA_LR) if USE_SWA else None

    best_val_loss = float("inf")
    best_val_thr = 0.5
    patience_ctr = 0

    for epoch in range(NUM_EPOCHS):
        # ---- Train ----
        model.train()
        tr_loss = 0.0
        all_tr_probs, all_tr_labels = [], []

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS} (Training)")
        for emb_pad, sc_pad, pad_mask, labels, _lens in pbar:
            emb_pad = emb_pad.to(DEVICE, non_blocking=True)
            sc_pad  = sc_pad.to(DEVICE, non_blocking=True)
            pad_mask= pad_mask.to(DEVICE, non_blocking=True)
            labels  = labels.to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(emb_pad, sc_pad, pad_mask)
                loss = criterion(logits, labels.float())

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            if GRAD_CLIP_NORM is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP_NORM)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            tr_loss += loss.item()
            with torch.no_grad():
                probs = torch.sigmoid(logits).detach().cpu().numpy()
                all_tr_probs.append(probs)
                all_tr_labels.append(labels.detach().cpu().numpy())

            pbar.set_postfix(loss=f"{loss.item():.4f}")

        epoch_loss = tr_loss / max(len(train_loader), 1)
        all_tr_probs = np.concatenate(all_tr_probs)
        all_tr_labels = np.concatenate(all_tr_labels)
        tr_thr, tr_thr_acc = search_best_threshold(all_tr_labels, all_tr_probs, metric="acc")
        tr_metrics = compute_classification_metrics(all_tr_labels, all_tr_probs, thr=tr_thr)
        print(
            f"Epoch {epoch+1} - Train Loss: {epoch_loss:.4f}, "
            f"Acc@bestT: {tr_metrics['acc']:.4f}, BAcc: {tr_metrics['bacc']:.4f}, "
            f"F1: {tr_metrics['f1']:.4f}, AUC: {tr_metrics['auc']:.4f}, AP: {tr_metrics['ap']:.4f}, "
            f"bestT: {tr_thr:.2f}"
        )

        # ---- Val (current model) ----
        model.eval()
        va_loss = 0.0
        all_va_probs, all_va_labels = [], []

        with torch.no_grad():
            pbar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS} (Validation)")
            for emb_pad, sc_pad, pad_mask, labels, _lens in pbar:
                emb_pad = emb_pad.to(DEVICE, non_blocking=True)
                sc_pad  = sc_pad.to(DEVICE, non_blocking=True)
                pad_mask= pad_mask.to(DEVICE, non_blocking=True)
                labels  = labels.to(DEVICE, non_blocking=True)

                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(emb_pad, sc_pad, pad_mask)
                    loss = criterion(logits, labels.float())

                va_loss += loss.item()
                probs = torch.sigmoid(logits).detach().cpu().numpy()
                all_va_probs.append(probs)
                all_va_labels.append(labels.detach().cpu().numpy())

        val_epoch_loss = va_loss / max(len(val_loader), 1)
        all_va_probs = np.concatenate(all_va_probs)
        all_va_labels = np.concatenate(all_va_labels)

        # threshold search on validation
        va_thr, va_thr_acc = search_best_threshold(all_va_labels, all_va_probs, metric="acc")
        val_metrics = compute_classification_metrics(all_va_labels, all_va_probs, thr=va_thr)

        print(
            f"Epoch {epoch+1} - Val  Loss: {val_epoch_loss:.4f}, "
            f"Acc@bestT: {val_metrics['acc']:.4f}, BAcc: {val_metrics['bacc']:.4f}, "
            f"F1: {val_metrics['f1']:.4f}, AUC: {val_metrics['auc']:.4f}, AP: {val_metrics['ap']:.4f}, "
            f"bestT: {va_thr:.2f}"
        )

        # SWA updates after swa_start_epoch
        if USE_SWA and epoch >= swa_start_epoch:
            swa_model.update_parameters(model)
            swa_scheduler.step()

        # Early stopping on val loss (current model)
        improved = val_epoch_loss < best_val_loss - 1e-6
        if improved:
            best_val_loss = val_epoch_loss
            best_val_thr = va_thr
            patience_ctr = 0
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            with open(THRESHOLD_JSON, "w") as f:
                json.dump({"best_threshold": best_val_thr}, f, indent=2)
            print(f"New best model saved. Threshold {best_val_thr:.2f} saved to {THRESHOLD_JSON}.")
        else:
            patience_ctr += 1
            if patience_ctr >= PATIENCE:
                print("Early stopping triggered.")
                break

    # ----- Optional: finalize and evaluate SWA model -----
    if USE_SWA and swa_model is not None:
        print("Applying SWA BatchNorm updates...")
        update_bn(train_loader, swa_model)
        swa_model.eval()

        va_loss = 0.0
        all_va_probs, all_va_labels = [], []
        with torch.no_grad():
            pbar = tqdm(val_loader, desc=f"SWA Evaluation")
            for emb_pad, sc_pad, pad_mask, labels, _lens in pbar:
                emb_pad = emb_pad.to(DEVICE, non_blocking=True)
                sc_pad  = sc_pad.to(DEVICE, non_blocking=True)
                pad_mask= pad_mask.to(DEVICE, non_blocking=True)
                labels  = labels.to(DEVICE, non_blocking=True)

                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = swa_model(emb_pad, sc_pad, pad_mask)
                    loss = criterion(logits, labels.float())

                va_loss += loss.item()
                probs = torch.sigmoid(logits).detach().cpu().numpy()
                all_va_probs.append(probs)
                all_va_labels.append(labels.detach().cpu().numpy())

        swa_val_loss = va_loss / max(len(val_loader), 1)
        all_va_probs = np.concatenate(all_va_probs)
        all_va_labels = np.concatenate(all_va_labels)
        swa_thr, _ = search_best_threshold(all_va_labels, all_va_probs, metric="acc")
        swa_metrics = compute_classification_metrics(all_va_labels, all_va_probs, thr=swa_thr)

        print(
            f"SWA - Val Loss: {swa_val_loss:.4f}, "
            f"Acc@bestT: {swa_metrics['acc']:.4f}, BAcc: {swa_metrics['bacc']:.4f}, "
            f"F1: {swa_metrics['f1']:.4f}, AUC: {swa_metrics['auc']:.4f}, AP: {swa_metrics['ap']:.4f}, "
            f"bestT: {swa_thr:.2f}"
        )

        # If SWA better on val loss, save it and threshold
        if swa_val_loss < best_val_loss - 1e-6:
            torch.save(swa_model.state_dict(), MODEL_SAVE_PATH)
            with open(THRESHOLD_JSON, "w") as f:
                json.dump({"best_threshold": float(swa_thr)}, f, indent=2)
            print(f"SWA model improved val loss. Saved with threshold {swa_thr:.2f}.")

    print(f"Training complete. Best Val Loss: {best_val_loss:.4f}. "
          f"Best threshold saved at: {THRESHOLD_JSON}")

# =====================
# Main
# =====================
if __name__ == "__main__":
    print(f"Using device: {DEVICE}")
    train()
