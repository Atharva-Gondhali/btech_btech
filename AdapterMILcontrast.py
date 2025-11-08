#!/usr/bin/env python3
"""
adapter_mil_train.py

Train an attention-MIL adapter on projected per-patient embeddings.

Example:
  python adapter_mil_train.py \
    --proj_dir embeddings_projected_npy \
    --metadata metadata_preprocessed_multiscale.csv \
    --out model_adapter_best.pt \
    --batch_patients 8 \
    --patches_per_patient 256 \
    --epochs 20 \
    --device cuda

Notes:
  - For large per-patient T, set --patches_per_patient to sample a subset each epoch.
  - For binary tasks, AUC computed; for multi-class, accuracy computed for best model.
"""
import os
import argparse
import random
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# optional metrics
from sklearn.metrics import roc_auc_score, accuracy_score

# ---------- CLI ----------
parser = argparse.ArgumentParser()
parser.add_argument("--metadata", type=str, default="metadata_preprocessed_multiscale.csv")
parser.add_argument("--proj_dir", type=str, default="embeddings_projected_npy")
parser.add_argument("--out", type=str, default="adapter_mil_best.pt")
parser.add_argument("--batch_patients", type=int, default=24, help="Number of patient bags per batch")
parser.add_argument("--patches_per_patient", type=int, default=256, help="Max patches per patient per bag (sampled)")
parser.add_argument("--in_dim", type=int, default=None, help="Projected embedding dim; autodetect if not provided")
parser.add_argument("--hidden", type=int, default=256, help="Adapter hidden dim")
parser.add_argument("--clf_hidden", type=int, default=128, help="Classifier hidden dim")
parser.add_argument("--lr", type=float, default=1e-4)
parser.add_argument("--weight_decay", type=float, default=1e-5)
parser.add_argument("--epochs", type=int, default=20)
parser.add_argument("--num_workers", type=int, default=6)
parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--fp16", action="store_true", help="Enable AMP mixed precision")
parser.add_argument("--save_every", type=int, default=1)
args = parser.parse_args()

# ---------- helpers ----------
def safe_name(x):
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in str(x)).rstrip("._-")

# ---------- discover per-patient projected files ----------
import pandas as pd
df = pd.read_csv(args.metadata)
if "split" in df.columns:
    train_pids = df[df["split"] == "train"]["patient_id"].unique().tolist()
    val_pids = df[df["split"] == "val"]["patient_id"].unique().tolist()
else:
    pids = df["patient_id"].unique().tolist()
    random.shuffle(pids)
    cut = int(len(pids) * 0.9)
    train_pids = pids[:cut]
    val_pids = pids[cut:]
# ensure val_pids not empty
if len(val_pids) == 0:
    # take 10% of train as val
    n = max(1, int(len(train_pids) * 0.1))
    val_pids = train_pids[:n]
    train_pids = train_pids[n:]

label_values = df.set_index("patient_id")["label"].to_dict()
classes = sorted(list(set(df["label"].tolist())))
num_classes = len(classes)
label_to_idx = {lab: i for i, lab in enumerate(classes)}

proj_dir = Path(args.proj_dir)
patient_files = {}
for pid in df["patient_id"].unique():
    f = proj_dir / f"{safe_name(pid)}.npy"
    if f.exists():
        patient_files[pid] = str(f)

# filter train/val lists to patients that have files
train_pids = [p for p in train_pids if p in patient_files]
val_pids = [p for p in val_pids if p in patient_files]

if len(train_pids) == 0:
    raise SystemExit("No training patients found with projected files under proj_dir")

print(f"Train patients: {len(train_pids)}, Val patients: {len(val_pids)}, classes: {classes}")

# detect input dim if not provided
if args.in_dim is None:
    sample_path = next(iter(patient_files.values()))
    sample_arr = np.load(sample_path, mmap_mode="r")
    if sample_arr.ndim != 2:
        raise SystemExit("Projected files must be 2D arrays [T, D]; check proj_dir contents")
    IN_DIM = sample_arr.shape[1]
else:
    IN_DIM = args.in_dim

# ---------- Dataset ----------
class ProjectedPatientDataset(Dataset):
    """Yields a patient bag: sampled patches embeddings [T_sample, D] and label idx"""
    def __init__(self, patient_list, patient_files, label_map, patches_per_patient, seed=0):
        self.patient_list = list(patient_list)
        self.patient_files = patient_files
        self.label_map = label_map
        self.patches_per_patient = patches_per_patient
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self.patient_list)

    def __getitem__(self, idx):
        pid = self.patient_list[idx]
        arr = np.load(self.patient_files[pid], mmap_mode="r")
        T = arr.shape[0]
        k = min(self.patches_per_patient, T)
        if T <= k:
            selected = np.arange(T)
        else:
            selected = self.rng.sample(range(T), k)
        patches = arr[selected].astype(np.float32)   # [k, D]
        label_str = self.label_map[pid]
        label_idx = label_to_idx[label_str]          # convert to int index
        return patches, label_idx, pid

def collate_fn(batch):
    # batch is list of (patches [k_i,D], label_idx (int), pid)
    bags = []
    labels = []
    pids = []
    for patches, label_idx, pid in batch:
        bags.append(torch.from_numpy(patches))
        labels.append(int(label_idx))
        pids.append(pid)
    return bags, torch.tensor(labels, dtype=torch.long), pids


train_ds = ProjectedPatientDataset(train_pids, patient_files, label_values, args.patches_per_patient, seed=args.seed)
val_ds = ProjectedPatientDataset(val_pids, patient_files, label_values, args.patches_per_patient, seed=args.seed+1)

train_loader = DataLoader(train_ds, batch_size=args.batch_patients, shuffle=True,
                          num_workers=args.num_workers, collate_fn=collate_fn, pin_memory=True)
val_loader = DataLoader(val_ds, batch_size=args.batch_patients, shuffle=False,
                        num_workers=max(1, args.num_workers//2), collate_fn=collate_fn, pin_memory=True)

# ---------- Model: simple adapter + attention pooling + classifier ----------
class AttentionPooling(nn.Module):
    def __init__(self, in_dim, hidden_dim):
        super().__init__()
        self.att_v = nn.Linear(in_dim, hidden_dim)
        self.att_u = nn.Linear(hidden_dim, 1)

    def forward(self, x):  # x: [Npatch, D]
        # compute attention weights
        h = torch.tanh(self.att_v(x))         # [Npatch, hidden_dim]
        logits = self.att_u(h).squeeze(-1)    # [Npatch]
        att = torch.softmax(logits, dim=0)    # normalized over patches in bag
        pooled = torch.sum(att.unsqueeze(-1) * x, dim=0)
        return pooled, att

class AdapterMIL(nn.Module):
    def __init__(self, in_dim, adapter_hidden, att_hidden, clf_hidden, num_classes):
        super().__init__()
        self.adapter = nn.Sequential(
            nn.Linear(in_dim, adapter_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1)
        )
        self.att_pool = AttentionPooling(adapter_hidden, att_hidden)
        if num_classes == 2:
            self.classifier = nn.Sequential(nn.Linear(adapter_hidden, clf_hidden),
                                            nn.ReLU(inplace=True),
                                            nn.Linear(clf_hidden, 1))
        else:
            self.classifier = nn.Sequential(nn.Linear(adapter_hidden, clf_hidden),
                                            nn.ReLU(inplace=True),
                                            nn.Linear(clf_hidden, num_classes))

    def forward_bag(self, bag_tensor):
        # bag_tensor: [k, D_in] single bag on DEVICE
        z = self.adapter(bag_tensor)           # [k, adapter_hidden]
        pooled, att = self.att_pool(z)         # pooled: [adapter_hidden]
        logits = self.classifier(pooled)       # [1] or [num_classes]
        return logits, pooled, att

    def forward(self, bags):
        # bags: list of tensors (k_i, D)
        outs = []
        atts = []
        for bag in bags:
            logits, pooled, att = self.forward_bag(bag)
            outs.append(logits)
            atts.append(att)
        # stack
        out = torch.stack([o.squeeze(0) if o.dim()==1 else o.squeeze() for o in outs], dim=0)
        return out, atts

# ---------- training utilities ----------
device = torch.device(args.device)
model = AdapterMIL(IN_DIM, args.hidden, att_hidden=args.hidden, clf_hidden=args.clf_hidden, num_classes=num_classes).to(device)

opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
scaler = torch.amp.GradScaler(enabled=args.fp16)


# loss
if num_classes == 2:
    criterion = nn.BCEWithLogitsLoss()
else:
    criterion = nn.CrossEntropyLoss()

def train_epoch(epoch):
    model.train()
    losses = []
    pbar = tqdm(train_loader, desc=f"train[{epoch}]", leave=False)
    for bags, labels, pids in pbar:
        # move bags one-by-one to device; keep as list to support variable lengths
        bags_dev = [b.to(device, non_blocking=True) for b in bags]
        labels_dev = labels.to(device, non_blocking=True)
        opt.zero_grad()
        with torch.amp.autocast('cuda', enabled=args.fp16):
            logits, atts = model(bags_dev)
            if num_classes == 2:
                logits = logits.view(-1)
                loss = criterion(logits, labels_dev.float())
            else:
                loss = criterion(logits, labels_dev)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        losses.append(loss.item())
        pbar.set_postfix({"loss": f"{np.mean(losses):.4f}"})
    return float(np.mean(losses))

def evaluate(split_loader):
    model.eval()
    ys = []
    preds = []
    losses = []
    with torch.no_grad():
        for bags, labels, pids in tqdm(split_loader, desc="eval", leave=False):
            bags_dev = [b.to(device, non_blocking=True) for b in bags]
            labels_dev = labels.to(device, non_blocking=True)
            logits, atts = model(bags_dev)
            if num_classes == 2:
                logits = logits.view(-1)
                probs = torch.sigmoid(logits).cpu().numpy()
                loss = criterion(logits, labels_dev.float()).item()
                preds.extend(probs.tolist())
                ys.extend(labels.numpy().tolist())
            else:
                probs = F.softmax(logits, dim=1).cpu().numpy()
                pred_labels = probs.argmax(axis=1)
                preds.extend(pred_labels.tolist())
                ys.extend(labels.numpy().tolist())
                loss = criterion(logits, labels_dev).item()
            losses.append(loss)
    avg_loss = float(np.mean(losses)) if len(losses)>0 else 0.0
    if num_classes == 2:
        try:
            auc = roc_auc_score(ys, preds)
        except Exception:
            auc = 0.0
        return avg_loss, auc
    else:
        acc = accuracy_score(ys, preds)
        return avg_loss, acc

# ---------- main loop ----------
best_metric = -1.0
best_epoch = -1
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

for epoch in range(1, args.epochs + 1):
    train_loss = train_epoch(epoch)
    val_loss, val_metric = evaluate(val_loader)
    if num_classes == 2:
        print(f"Epoch {epoch}: train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_auc={val_metric:.4f}")
        metric_for_checkpoint = val_metric
    else:
        print(f"Epoch {epoch}: train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_acc={val_metric:.4f}")
        metric_for_checkpoint = val_metric

    if metric_for_checkpoint > best_metric:
        best_metric = metric_for_checkpoint
        best_epoch = epoch
        torch.save({
            "epoch": epoch,
            "model_state": model.state_dict(),
            "opt_state": opt.state_dict(),
            "best_metric": best_metric,
            "classes": classes,
        }, args.out)
        print(f"  Saved best model at epoch {epoch} metric={best_metric:.4f}")

print(f"Training finished. Best epoch {best_epoch} best_metric={best_metric:.4f}")
