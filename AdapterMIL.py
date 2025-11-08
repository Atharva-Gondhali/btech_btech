#!/usr/bin/env python3
"""
AdapterAttentionMIL training script

- Trains a small adapter/projection on top of precomputed per-patch embeddings (.npy per patient)
- Uses attention pooling over projected patch features and a linear classifier
- Trains adapter + attention + classifier only (embeddings are precomputed and loaded)
- Includes AMP support, checkpointing (best by val loss), and evaluation printing

Save as adapter_train.py and run from project root where metadata_preprocessed_multiscale.csv
and embeddings_npy/ exist: python adapter_train.py
"""

import os
import math
import random
import argparse
import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_auc_score, average_precision_score

# ---------------- Config (edit as needed) ----------------
METADATA_CSV = "metadata_preprocessed_multiscale.csv"
NPY_DIR = "embeddings_npy"

INPUT_DIM = 1536
PROJ_DIM = 512
ATTN_HIDDEN = 256
N_CLASSES = 2

BATCH_SIZE = 256
VAL_BATCH_SIZE = 512
EPOCHS = 20
LR = 2e-4
WEIGHT_DECAY = 1e-5
DROPOUT = 0.2
LABEL_SMOOTHING = 0.0

NUM_WORKERS = 6
PIN_MEMORY = True
PERSISTENT_WORKERS = True
SEED = 42

CHECKPOINT_PATH = "adapter_best.pt"
EARLY_STOPPING_PATIENCE = 5

USE_AMP = True
GRAD_CLIP_NORM = 1.0
# --------------------------------------------------------

# ---------------- Dataset ----------------
class EmbeddingMILDataset(Dataset):
    def __init__(self, metadata_csv, npy_dir, split="train"):
        self.df_all = pd.read_csv(metadata_csv)
        self.df = self.df_all[self.df_all["split"] == split].reset_index(drop=True)
        self.npy_dir = os.path.abspath(npy_dir)

        all_labels = sorted(self.df_all["label"].unique())
        self.label_map = {lab: i for i, lab in enumerate(all_labels)}
        self.inverse_label_map = {v: k for k, v in self.label_map.items()}

        self.samples = []
        for _, row in self.df.iterrows():
            pid = row["patient_id"]
            safe_name = "".join(c if c.isalnum() or c in "-_." else "_" for c in str(pid)).rstrip("._-")
            path = os.path.join(self.npy_dir, safe_name + ".npy")
            if not os.path.exists(path):
                continue
            self.samples.append((pid, path, row["label"]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        pid, path, label = self.samples[idx]
        arr = np.load(path)
        if arr.ndim == 1:
            arr = arr[None, :]
        arr = np.asarray(arr, dtype=np.float32)
        emb = torch.from_numpy(arr)  # [T, D]
        label_int = self.label_map[label]
        return emb, torch.tensor(label_int, dtype=torch.long), pid

def collate_fn_pad(batch):
    embeddings, labels, pids = zip(*batch)
    padded = pad_sequence(embeddings, batch_first=True)  # [B, T, D]
    padded = padded.float()
    lengths = torch.tensor([e.shape[0] for e in embeddings], dtype=torch.long)
    labels = torch.stack(labels).long()
    return padded, labels, lengths, list(pids)

# ---------------- Adapter MIL model ----------------
class AdapterAttentionMIL(nn.Module):
    def __init__(self, emb_dim=1536, proj_dim=512, attn_hidden=256, n_classes=2, dropout=0.2):
        super().__init__()
        self.adapter = nn.Sequential(
            nn.Linear(emb_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(proj_dim, proj_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
        )
        self.attn_fc = nn.Sequential(
            nn.Linear(proj_dim, attn_hidden),
            nn.Tanh(),
            nn.Linear(attn_hidden, 1)
        )
        self.classifier = nn.Linear(proj_dim, n_classes)

    def forward(self, x, lengths):
        # x: [B, T, D]
        H = self.adapter(x)  # [B, T, proj_dim]
        attn_logits = self.attn_fc(H).squeeze(-1)  # [B, T]

        T = x.size(1)
        device = lengths.device
        mask = torch.arange(T, device=device)[None, :] >= lengths[:, None]  # [B, T]
        attn_logits_fp32 = attn_logits.to(torch.float32)
        attn_logits_fp32 = attn_logits_fp32.masked_fill(mask, float("-1e9"))
        attn = torch.softmax(attn_logits_fp32, dim=1).to(attn_logits.dtype)  # [B, T]
        M = torch.sum(H * attn.unsqueeze(-1), dim=1)  # [B, proj_dim]
        return self.classifier(M)  # [B, n_classes]

# ---------------- Training / Eval helpers ----------------
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total = 0
    correct = 0
    all_preds = []
    all_probs = []
    all_targets = []
    with torch.no_grad():
        for x, y, lengths, _ in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            lengths = lengths.to(device, non_blocking=True)

            logits = model(x, lengths)
            loss = criterion(logits, y)
            bs = y.size(0)
            total_loss += loss.item() * bs
            total += bs
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)
            correct += (preds == y).sum().item()
            all_preds.append(preds.cpu().numpy())
            all_probs.append(probs.cpu().numpy())
            all_targets.append(y.cpu().numpy())

    all_preds = np.concatenate(all_preds, axis=0)
    all_probs = np.concatenate(all_probs, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    val_loss = total_loss / max(1, total)
    val_acc = correct / max(1, total)
    cm = confusion_matrix(all_targets, all_preds)
    prec, recall, f1, _ = precision_recall_fscore_support(all_targets, all_preds, average=None, zero_division=0)
    rocs = {}
    pr_aucs = {}
    try:
        if N_CLASSES == 2:
            rocs["roc_auc"] = roc_auc_score(all_targets, all_probs[:, 1])
            pr_aucs["avg_precision"] = average_precision_score(all_targets, all_probs[:, 1])
        else:
            for k in range(N_CLASSES):
                rocs[f"roc_auc_{k}"] = roc_auc_score((all_targets == k).astype(int), all_probs[:, k])
                pr_aucs[f"pr_{k}"] = average_precision_score((all_targets == k).astype(int), all_probs[:, k])
    except Exception:
        pass
    return val_loss, val_acc, cm, prec, recall, f1, rocs, pr_aucs

# ---------------- Main ----------------
def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    train_ds = EmbeddingMILDataset(METADATA_CSV, NPY_DIR, split="train")
    val_split_name = "val" if "val" in train_ds.df_all["split"].unique() else ("test" if "test" in train_ds.df_all["split"].unique() else "val")
    val_ds = EmbeddingMILDataset(METADATA_CSV, NPY_DIR, split=val_split_name)
    print("Label mapping:", train_ds.label_map)
    print(f"Using validation split: {val_split_name}  sizes train={len(train_ds)} val={len(val_ds)}")

    persistent = PERSISTENT_WORKERS and NUM_WORKERS > 0
    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn_pad,
        pin_memory=PIN_MEMORY,
        persistent_workers=persistent,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=VAL_BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn_pad,
        pin_memory=PIN_MEMORY,
        persistent_workers=persistent,
    )

    model = AdapterAttentionMIL(emb_dim=INPUT_DIM, proj_dim=PROJ_DIM, attn_hidden=ATTN_HIDDEN, n_classes=N_CLASSES, dropout=DROPOUT).to(device)

    # train only adapter parameters (all params are in model; adjust if freezing)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING) if LABEL_SMOOTHING > 0.0 else nn.CrossEntropyLoss()
    scaler = torch.cuda.amp.GradScaler() if (USE_AMP and device.type == "cuda") else None

    best_val = float("inf")
    wait = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        total = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS} Train", leave=False)
        for x, y, lengths, _ in pbar:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            lengths = lengths.to(device, non_blocking=True)

            optimizer.zero_grad()
            if scaler is not None:
                with torch.amp.autocast(device_type=device.type):
                    logits = model(x, lengths)
                    loss = criterion(logits, y)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP_NORM)
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(x, lengths)
                loss = criterion(logits, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP_NORM)
                optimizer.step()

            bs = y.size(0)
            total_loss += loss.item() * bs
            total += bs
            pbar.set_postfix({"loss": f"{total_loss/total:.4f}"})

        train_loss = total_loss / max(1, total)

        val_loss, val_acc, cm, prec, recall, f1, rocs, pr_aucs = evaluate(model, val_loader, criterion, device)

        print(f"Epoch {epoch}: Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")
        print("Confusion matrix:\n", cm)
        labels_sorted = sorted(train_ds.label_map.keys())
        for i, label in enumerate(labels_sorted):
            print(f"Class {label}: precision={prec[i]:.4f} recall={recall[i]:.4f} f1={f1[i]:.4f}")
        print("ROC AUC / PR AUC:", rocs, pr_aucs)

        if val_loss < best_val - 1e-8:
            best_val = val_loss
            wait = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "label_map": train_ds.label_map,
            }, CHECKPOINT_PATH)
            print("Saved best checkpoint:", CHECKPOINT_PATH)
        else:
            wait += 1
            print(f"No improvement (wait={wait}/{EARLY_STOPPING_PATIENCE})")
            if wait >= EARLY_STOPPING_PATIENCE:
                print("Early stopping triggered")
                break

    print("Training finished. Best val loss:", best_val)

if __name__ == "__main__":
    main()
