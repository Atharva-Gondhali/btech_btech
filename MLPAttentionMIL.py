#!/usr/bin/env python3
import os
import math
import heapq
import random
import argparse
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    average_precision_score,
)

# ---------------- Config (tunable) ----------------
METADATA_CSV = "metadata_preprocessed_multiscale.csv"
NPY_DIR = "embeddings_npy"

INPUT_DIM = 1536
HIDDEN_DIM = 256
OUTPUT_DIM = 2

# Training hyperparams (defaults)
BATCH_SIZE = 512         # effective batch for gradient accumulation logic
EPOCHS = 30
LEARNING_RATE = 5e-5     # suggested lower LR
WEIGHT_DECAY = 1e-5
DROPOUT_P = 0.2
LABEL_SMOOTHING = 0.05   # set 0.0 to disable
NUM_WORKERS = 6
SEED = 42
PIN_MEMORY = True
PERSISTENT_WORKERS = True

# Checkpointing / early stopping / top-K
CHECKPOINT_DIR = "checkpoints"
TOP_K = 3
EARLY_STOPPING_PATIENCE = 7

# Scheduler / warmup
USE_COSINE_WARMUP = True
WARMUP_EPOCHS = 2

# AMP / gradient accumulation
USE_AMP = True
GRAD_ACCUM_STEPS = 1  # set >1 to simulate smaller effective batch size

# Diagnostics
LOG_TOP_N_HIGHEST_VAL_LOSS = 20

# --------------------------------------------------

# ---------------- Dataset ----------------
class EmbeddingMILDataset(Dataset):
    def __init__(self, metadata_csv, npy_dir, split="train"):
        self.df = pd.read_csv(metadata_csv)
        self.df = self.df[self.df["split"] == split].reset_index(drop=True)
        self.npy_dir = os.path.abspath(npy_dir)

        # deterministic label mapping
        all_labels = pd.read_csv(metadata_csv)["label"].unique()
        self.label_map = {label: idx for idx, label in enumerate(sorted(all_labels))}
        self.inverse_label_map = {v: k for k, v in self.label_map.items()}

        # map patient_id -> npy path
        self.path_map = {}
        for pid in self.df["patient_id"].unique():
            safe_name = "".join(c if c.isalnum() or c in "-_." else "_" for c in str(pid)).rstrip("._-")
            path = os.path.join(self.npy_dir, safe_name + ".npy")
            if os.path.exists(path):
                self.path_map[pid] = path
            else:
                raise FileNotFoundError(f"Missing .npy for {pid}: {path}")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        pid = row["patient_id"]
        label = row["label"]
        label_int = self.label_map[label]

        path = self.path_map[pid]
        arr = np.load(path, mmap_mode="r")
        arr = np.asarray(arr, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2:
            raise RuntimeError(f"Unexpected array shape for {path}: {arr.shape}")
        arr = arr.copy()
        emb = torch.from_numpy(arr)
        return emb, torch.tensor(label_int, dtype=torch.long), str(pid)


def collate_fn_pad(batch):
    embeddings, labels, pids = zip(*batch)
    padded = pad_sequence(embeddings, batch_first=True)  # [B, T, D]
    padded = padded.float()
    lengths = torch.tensor([e.shape[0] for e in embeddings], dtype=torch.long)
    labels = torch.stack(labels).long()
    return padded, labels, lengths, list(pids)


# ---------------- Model ----------------
class AttentionMIL(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, dropout_p=0.0):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_p),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_p),
        )
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
        self.classifier = nn.Linear(hidden_dim, output_dim)

    def forward(self, x, lengths):
        # x: [B, T, input_dim], lengths: [B]
        if not isinstance(x, torch.Tensor):
            raise RuntimeError(f"Expected x tensor, got {type(x)}")
        if x.dim() != 3:
            raise RuntimeError(f"Expected x.dim()==3 but got x.shape={x.shape}")

        H = self.mlp(x)  # [B, T, H]
        if H.dim() != 3:
            raise RuntimeError(f"After mlp, expected H.dim()==3 but got H.shape={H.shape}")

        attn_logits = self.attention(H).squeeze(-1)  # [B, T]

        T = x.size(1)
        device = lengths.device
        mask = torch.arange(T, device=device)[None, :] >= lengths[:, None]  # [B, T]

        if attn_logits.shape != mask.shape:
            raise RuntimeError(f"attn_logits.shape {attn_logits.shape} != mask.shape {mask.shape}")

        # compute attention in float32 for stability and AMP safety
        attn_logits_fp32 = attn_logits.to(torch.float32)
        attn_logits_fp32 = attn_logits_fp32.masked_fill(mask, float("-1e9"))
        attn = torch.softmax(attn_logits_fp32, dim=1).to(attn_logits.dtype)  # [B, T] cast back

        M = torch.sum(H * attn.unsqueeze(-1), dim=1)  # [B, H]
        return self.classifier(M)  # [B, output_dim]


# ---------------- Temperature scaling (post-hoc calibration) ----------------
class TemperatureScaler(nn.Module):
    def __init__(self):
        super().__init__()
        self.temp = nn.Parameter(torch.ones([]))

    def forward(self, logits):
        return logits / self.temp

    def fit(self, logits, labels, device="cpu", max_iter=200, lr=0.01):
        self.to(device)
        self.temp.data.fill_(1.0)
        logits = torch.tensor(logits, dtype=torch.float32, device=device)
        labels = torch.tensor(labels, dtype=torch.long, device=device)
        optimizer = torch.optim.LBFGS([self.temp], lr=lr, max_iter=max_iter)

        nll = nn.CrossEntropyLoss()

        def _closure():
            optimizer.zero_grad()
            loss = nll(self.forward(logits), labels)
            loss.backward()
            return loss

        optimizer.step(_closure)
        return self.temp.item()


# ---------------- Utility: top-K checkpoint manager ----------------
class TopKCheckpoints:
    def __init__(self, k, dirpath):
        os.makedirs(dirpath, exist_ok=True)
        self.k = k
        self.dirpath = dirpath
        self.heap = []  # min-heap of (val_loss, filename)

    def maybe_add(self, val_loss, state_dict):
        # store checkpoint with unique name
        fname = os.path.join(self.dirpath, f"ckpt_val-{val_loss:.6f}_epoch-{state_dict.get('epoch','x')}.pt")
        torch.save(state_dict, fname)
        heapq.heappush(self.heap, (val_loss, fname))
        if len(self.heap) > self.k:
            worst_loss, worst_fname = heapq.heappop(self.heap)
            try:
                os.remove(worst_fname)
            except Exception:
                pass

    def list_checkpoints(self):
        return sorted(self.heap)


# ---------------- Training and evaluation loops ----------------
def create_scheduler(optimizer, num_epochs, steps_per_epoch):
    if USE_COSINE_WARMUP:
        total_steps = num_epochs * steps_per_epoch
        warmup_steps = max(1, WARMUP_EPOCHS * steps_per_epoch)

        def lr_lambda(step):
            if step < warmup_steps:
                return float(step) / float(max(1, warmup_steps))
            # cosine decay after warmup
            progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
        return scheduler
    else:
        return None


def train_epoch(model, loader, optimizer, criterion, device, scaler, grad_accum_steps):
    model.train()
    total_loss = 0.0
    total_samples = 0
    optimizer.zero_grad()
    for step, (x, y, lengths, _) in enumerate(tqdm(loader, desc="Train", leave=False)):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        lengths = lengths.to(device, non_blocking=True)

        if scaler is not None:
            with torch.amp.autocast(device_type=device.type):
                logits = model(x, lengths)
                loss = criterion(logits, y) / grad_accum_steps
            scaler.scale(loss).backward()
        else:
            logits = model(x, lengths)
            loss = criterion(logits, y) / grad_accum_steps
            loss.backward()

        if (step + 1) % grad_accum_steps == 0:
            if scaler is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            optimizer.zero_grad()

        bs = y.size(0)
        total_loss += loss.item() * grad_accum_steps * bs  # undo division
        total_samples += bs

    return total_loss / max(1, total_samples)


def evaluate(model, loader, criterion, device, log_top_n=0):
    model.eval()
    if len(loader.dataset) == 0:
        raise RuntimeError("Validation dataset empty; check splits and .npy files")

    total_loss = 0.0
    total_samples = 0
    correct = 0
    all_preds = []
    all_probs = []
    all_targets = []
    top_losses = []  # list of (loss, pid, prob, target) for highest losses

    with torch.no_grad():
        for x, y, lengths, pids in tqdm(loader, desc="Eval", leave=False):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            lengths = lengths.to(device, non_blocking=True)

            logits = model(x, lengths)
            loss = criterion(logits, y)

            bs = y.size(0)
            total_loss += loss.item() * bs
            total_samples += bs

            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)

            correct += (preds == y).sum().item()
            all_preds.append(preds.cpu().numpy())
            all_probs.append(probs.cpu().numpy())
            all_targets.append(y.cpu().numpy())

            if log_top_n > 0:
                # per-sample losses (cross-entropy)
                per_sample_losses = nn.functional.cross_entropy(logits, y, reduction="none")
                per_sample_losses = per_sample_losses.detach().cpu().numpy()
                probs_np = probs.detach().cpu().numpy()
                y_np = y.detach().cpu().numpy()
                for i in range(bs):
                    heapq.heappush(top_losses, (per_sample_losses[i], pids[i], probs_np[i].tolist(), int(y_np[i])))
                    if len(top_losses) > log_top_n:
                        heapq.heappop(top_losses)

    all_preds = np.concatenate(all_preds, axis=0)
    all_probs = np.concatenate(all_probs, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)

    val_loss = total_loss / total_samples
    val_acc = correct / total_samples
    cm = confusion_matrix(all_targets, all_preds)
    prec, recall, f1, _ = precision_recall_fscore_support(all_targets, all_preds, average=None, zero_division=0)

    # compute ROC AUC and PR AUC for each class-vs-rest (if >2 classes adjust accordingly)
    rocs = {}
    pr_aucs = {}
    try:
        if OUTPUT_DIM == 2:
            # binary: use probability for class 1
            rocs["roc_auc"] = roc_auc_score(all_targets, all_probs[:, 1])
            pr_aucs["avg_precision"] = average_precision_score(all_targets, all_probs[:, 1])
        else:
            # multiclass: compute per-class and macro
            for k in range(OUTPUT_DIM):
                rocs[f"roc_auc_class_{k}"] = roc_auc_score((all_targets == k).astype(int), all_probs[:, k])
                pr_aucs[f"pr_auc_class_{k}"] = average_precision_score((all_targets == k).astype(int), all_probs[:, k])
    except Exception:
        # if metric fails (e.g., single-class present), ignore
        pass

    top_losses_sorted = sorted(top_losses, reverse=True)
    return val_loss, val_acc, cm, prec, recall, f1, rocs, pr_aucs, top_losses_sorted


# ---------------- Temperature-scaling helper ----------------
def run_temperature_scaling(model, loader, device):
    model.eval()
    logits_list = []
    labels_list = []
    with torch.no_grad():
        for x, y, lengths, _ in tqdm(loader, desc="TempScale collect", leave=False):
            x = x.to(device, non_blocking=True)
            lengths = lengths.to(device, non_blocking=True)
            logits = model(x, lengths)
            logits_list.append(logits.cpu().numpy())
            labels_list.append(y.numpy())
    logits = np.concatenate(logits_list, axis=0)
    labels = np.concatenate(labels_list, axis=0)
    scaler = TemperatureScaler()
    scaler.fit(logits, labels, device=device)
    return scaler


# ---------------- Main ----------------
def main():
    # reproducibility
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # build datasets; fallback to test if val not present
    df = pd.read_csv(METADATA_CSV)
    val_split_name = "val" if "val" in df["split"].unique() else ("test" if "test" in df["split"].unique() else "val")
    train_ds = EmbeddingMILDataset(METADATA_CSV, NPY_DIR, split="train")
    val_ds = EmbeddingMILDataset(METADATA_CSV, NPY_DIR, split=val_split_name)
    print("Label mapping:", train_ds.label_map)
    print(f"Using validation split: {val_split_name}  sizes train={len(train_ds)} val={len(val_ds)}")

    # loaders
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
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn_pad,
        pin_memory=PIN_MEMORY,
        persistent_workers=persistent,
    )

    # model + optimizer + criterion
    model = AttentionMIL(INPUT_DIM, HIDDEN_DIM, OUTPUT_DIM, dropout_p=DROPOUT_P).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    steps_per_epoch = math.ceil(len(train_loader))
    scheduler = create_scheduler(optimizer, EPOCHS, steps_per_epoch)
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING) if LABEL_SMOOTHING > 0.0 else nn.CrossEntropyLoss()
    if USE_AMP and device.type == "cuda":
        scaler = torch.cuda.amp.GradScaler()
    else:
        scaler = None

    # checkpoint manager
    ckpt_mgr = TopKCheckpoints(TOP_K, CHECKPOINT_DIR)

    # quick sanity
    xb, yb, lb, _ = next(iter(train_loader))
    print("Sanity batch shapes:", xb.shape, yb.shape, lb.shape)

    best_val_loss = float("inf")
    wait = 0

    for epoch in range(1, EPOCHS + 1):
        print(f"\nEpoch {epoch}/{EPOCHS}")

        train_loss = train_epoch(model, train_loader, optimizer, criterion, device, scaler, GRAD_ACCUM_STEPS)

        # step scheduler if lambda-based (cosine warmup)
        if scheduler is not None:
            # LambdaLR expects step() per optimizer.step; we call it once per epoch for simplicity,
            # This will move LR according to epoch*steps_per_epoch; for finer control you may call step each batch.
            scheduler.step(epoch * steps_per_epoch)

        val_loss, val_acc, cm, prec, recall, f1, rocs, pr_aucs, top_losses = evaluate(
            model, val_loader, criterion, device, log_top_n=LOG_TOP_N_HIGHEST_VAL_LOSS
        )

        print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")
        print("Confusion matrix:\n", cm)
        labels_sorted = sorted(train_ds.label_map.keys())
        for i, label in enumerate(labels_sorted):
            print(f"Class {label}: precision={prec[i]:.4f} recall={recall[i]:.4f} f1={f1[i]:.4f}")
        print("ROC AUC / PR AUC:", rocs, pr_aucs)

        # save checkpoint into top-K manager
        state = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_loss": val_loss,
            "label_map": train_ds.label_map,
        }
        ckpt_mgr.maybe_add(val_loss, state)

        # early stopping
        if val_loss < best_val_loss - 1e-8:
            best_val_loss = val_loss
            wait = 0
        else:
            wait += 1
            print(f"No improvement (wait={wait}/{EARLY_STOPPING_PATIENCE})")
            if wait >= EARLY_STOPPING_PATIENCE:
                print("Early stopping triggered")
                break

    print("Training finished. Best val loss:", best_val_loss)
    print("Saved checkpoints:", ckpt_mgr.list_checkpoints())

    # ---------------- Temperature scaling on saved best checkpoint ----------------
    # load best checkpoint (lowest val_loss)
    if len(ckpt_mgr.heap) == 0:
        print("No checkpoints saved, skipping temperature scaling and final eval.")
        return

    best_loss, best_fname = min(ckpt_mgr.heap)
    print("Loading best checkpoint:", best_fname)
    chk = torch.load(best_fname, map_location=device)
    model.load_state_dict(chk["model_state_dict"])
    model.to(device)
    model.eval()

    # Fit temperature on validation set
    print("Fitting temperature scaling on validation set...")
    temp_scaler = run_temperature_scaling(model, val_loader, device)
    print("Learned temperature:", float(temp_scaler.temp.item()))

    # Final evaluation on validation set with calibrated logits
    all_probs = []
    all_targets = []
    with torch.no_grad():
        for x, y, lengths, _ in tqdm(val_loader, desc="Final Eval", leave=False):
            x = x.to(device, non_blocking=True)
            lengths = lengths.to(device, non_blocking=True)
            logits = model(x, lengths)
            logits = temp_scaler(logits)
            probs = torch.softmax(logits, dim=1)
            all_probs.append(probs.cpu().numpy())
            all_targets.append(y.numpy())

    all_probs = np.concatenate(all_probs, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    final_preds = np.argmax(all_probs, axis=1)
    final_acc = (final_preds == all_targets).mean()
    print(f"Final calibrated Acc: {final_acc:.4f}")
    if OUTPUT_DIM == 2:
        try:
            roc_auc = roc_auc_score(all_targets, all_probs[:, 1])
            pr_auc = average_precision_score(all_targets, all_probs[:, 1])
            print(f"Final calibrated ROC AUC: {roc_auc:.4f}, PR AUC: {pr_auc:.4f}")
        except Exception:
            pass

    # Save temperature alongside model
    temp_path = os.path.join(CHECKPOINT_DIR, "temperature.pt")
    torch.save({"temperature": float(temp_scaler.temp.item()), "checkpoint": best_fname}, temp_path)
    print("Saved temperature to:", temp_path)


if __name__ == "__main__":
    main()
