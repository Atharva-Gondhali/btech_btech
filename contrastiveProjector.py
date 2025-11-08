#!/usr/bin/env python3
"""
contrastive_projector.py

- Trains a patient-level contrastive projector on precomputed per-patch embeddings.
- Stable progress bars for epoch/batch and for saving projected embeddings.
- Usage examples:
    python contrastive_projector.py --epochs 20 --batch_patients 64 --patches_per_patient 4 --save_projector
    python contrastive_projector.py --epochs 20 --batch_patients 64 --patches_per_patient 8 --save_projector --save_projected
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

from tqdm import tqdm

# ---------------- CLI ----------------
parser = argparse.ArgumentParser()
parser.add_argument("--metadata", type=str, default="metadata_preprocessed_multiscale.csv")
parser.add_argument("--npy_dir", type=str, default="embeddings_npy")
parser.add_argument("--out_dir", type=str, default="embeddings_projected_npy")
parser.add_argument("--proj_dim", type=int, default=128)
parser.add_argument("--hidden_dim", type=int, default=512)
parser.add_argument("--batch_patients", type=int, default=64, help="N patients per batch")
parser.add_argument("--patches_per_patient", type=int, default=4, help="M patches per patient")
parser.add_argument("--lr", type=float, default=1e-4)
parser.add_argument("--weight_decay", type=float, default=1e-5)
parser.add_argument("--epochs", type=int, default=20)
parser.add_argument("--temperature", type=float, default=0.07)
parser.add_argument("--num_workers", type=int, default=4)
parser.add_argument("--save_projector", action="store_true")
parser.add_argument("--save_projected", action="store_true", help="Save projected per-patch embeddings to disk")
parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

# ---------------- Helpers ----------------
def safe_name(x):
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in str(x)).rstrip("._-")

# ---------------- Discover embeddings ----------------
import pandas as pd
df = pd.read_csv(args.metadata)
patients = df["patient_id"].unique().tolist()

npy_dir = Path(args.npy_dir)
patient_files = defaultdict(list)
for p in patients:
    s = safe_name(p)
    f1 = npy_dir / f"{s}.npy"
    if f1.exists():
        patient_files[p].append(str(f1))
        continue
    # gather any file starting with the safe patient token
    for q in npy_dir.glob(f"{s}*"):
        if q.suffix == ".npy":
            patient_files[p].append(str(q))

# best-effort grouping for missing patients
missing = [p for p in patients if len(patient_files[p]) == 0]
if missing:
    all_npy = list(npy_dir.glob("*.npy"))
    for f in all_npy:
        fname = f.name
        for p in missing[:]:
            if str(p) in fname or safe_name(p) in fname:
                patient_files[p].append(str(f))
                if p in missing:
                    missing.remove(p)

patient_files = {p: files for p, files in patient_files.items() if len(files) > 0}
print(f"Discovered embeddings for {len(patient_files)} patients (requested {len(patients)})")

if len(patient_files) == 0:
    raise SystemExit("No embedding files found under --npy_dir; check paths and filenames.")

# ---------------- Index for sampling ----------------
class EmbeddingIndex:
    def __init__(self, patient_files):
        # patient_files: dict patient_id -> list of files
        self.index = {}
        for p, files in patient_files.items():
            if len(files) == 1:
                f = files[0]
                try:
                    arr = np.load(f, mmap_mode="r")
                    if arr.ndim == 2:
                        # index each row
                        self.index[p] = [(f, i) for i in range(arr.shape[0])]
                        continue
                except Exception:
                    pass
            # otherwise assume each file is one patch embedding
            entries = []
            for f in files:
                entries.append((f, None))
            self.index[p] = entries

    def get_random_patches(self, patient_id, k):
        entries = self.index[patient_id]
        if len(entries) == 0:
            raise RuntimeError(f"No embeddings found for patient {patient_id}")
        if len(entries) >= k:
            chosen = random.sample(entries, k)
        else:
            # sample with replacement if insufficient patches
            chosen = [random.choice(entries) for _ in range(k)]
        loaded = []
        for f, idx in chosen:
            arr = np.load(f, mmap_mode="r")
            if idx is not None:
                vec = arr[idx]
            else:
                if arr.ndim == 1:
                    vec = arr
                elif arr.ndim == 2:
                    vec = arr[0]
                else:
                    raise RuntimeError("Unexpected array shape in " + f)
            loaded.append(vec.astype(np.float32))
        return np.stack(loaded, axis=0)

index = EmbeddingIndex(patient_files)
patient_list = list(index.index.keys())

# ---------------- Sampler ----------------
class ContrastiveBatchSampler:
    """Yields lists of patient_ids of length batch_patients per iteration."""
    def __init__(self, patient_list, batch_patients, epochs=1):
        self.patient_list = patient_list[:]
        self.batch_patients = batch_patients
        self.epochs = epochs

    def __iter__(self):
        for _ in range(self.epochs):
            random.shuffle(self.patient_list)
            for i in range(0, len(self.patient_list), self.batch_patients):
                batch = self.patient_list[i:i+self.batch_patients]
                if len(batch) < self.batch_patients:
                    while len(batch) < self.batch_patients:
                        batch.append(random.choice(self.patient_list))
                yield batch

    def __len__(self):
        return (len(self.patient_list) + self.batch_patients - 1) // self.batch_patients

def collate_patient_batch(patient_ids):
    N = len(patient_ids)
    M = args.patches_per_patient
    rows = []
    pidx = []
    for i, pid in enumerate(patient_ids):
        vecs = index.get_random_patches(pid, M)  # [M, D]
        rows.append(vecs)
        pidx.extend([i] * M)
    arr = np.vstack(rows)  # [N*M, D]
    return torch.from_numpy(arr).float(), torch.tensor(pidx, dtype=torch.long)

# ---------------- Model ----------------
class Projector(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim)
        )

    def forward(self, x):
        return self.net(x)

# ---------------- Loss ----------------
def info_nce_loss(z, patient_idx, temperature=0.07, eps=1e-8):
    # z: [B, D] normalized
    sim = torch.matmul(z, z.t()) / temperature
    B = z.size(0)
    device = z.device
    pid = patient_idx.unsqueeze(1)
    pos_mask = (pid == pid.t()).to(torch.float32)
    eye = torch.eye(B, device=device)
    pos_mask = pos_mask * (1.0 - eye)
    exp_sim = torch.exp(sim) * (1.0 - eye)
    denom = exp_sim.sum(dim=1) + eps
    numer = (exp_sim * pos_mask).sum(dim=1)
    valid = (numer > 0).float()
    loss = -torch.log((numer + eps) / (denom + eps)) * valid
    if valid.sum() > 0:
        return loss.sum() / valid.sum()
    else:
        return torch.tensor(0.0, device=device, requires_grad=True)

# ---------------- Training helpers ----------------
def train_one_epoch(model, optimizer, sampler, device):
    model.train()
    total_loss = 0.0
    batches = 0
    total_batches = len(sampler)
    # create tqdm with known total for stable display
    with tqdm(total=total_batches, desc="batches", leave=False, dynamic_ncols=True) as pbar:
        for patient_batch in sampler:
            x_batch, pidx = collate_patient_batch(patient_batch)
            x_batch = x_batch.to(device)
            pidx = pidx.to(device)

            optimizer.zero_grad()
            z = model(x_batch)
            z = F.normalize(z, dim=1)
            loss = info_nce_loss(z, pidx, temperature=args.temperature)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            batches += 1
            pbar.set_postfix({"loss": f"{(total_loss/max(1,batches)):.6f}"})
            pbar.update(1)
    return total_loss / max(1, batches)

def evaluate_linear_probe(projector, device, sample_patients=2000):
    sel = random.sample(list(patient_files.keys()), min(sample_patients, len(patient_files)))
    X = []
    y = []
    label_map = {lab: i for i, lab in enumerate(sorted(df["label"].unique()))}
    for pid in sel:
        arr = index.get_random_patches(pid, min(200, args.patches_per_patient * 10))
        with torch.no_grad():
            v = torch.from_numpy(arr).float().to(device)
            z = projector(v)
            z = F.normalize(z, dim=1)
            pooled = z.mean(dim=0).cpu().numpy()
        X.append(pooled)
        lab = df[df["patient_id"] == pid]["label"].values[0]
        y.append(label_map[lab])
    X = np.stack(X, axis=0)
    y = np.array(y, dtype=np.int64)
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score
    clf = LogisticRegression(max_iter=2000).fit(X, y)
    preds = clf.predict(X)
    acc = accuracy_score(y, preds)
    return acc

# ---------------- Setup ----------------
torch.manual_seed(args.seed)
random.seed(args.seed)
np.random.seed(args.seed)
device = torch.device(args.device)

# detect input dim
sample_pid = next(iter(patient_files.keys()))
sample_vec = index.get_random_patches(sample_pid, 1)[0]
in_dim = sample_vec.shape[0]
print("Input embedding dim detected:", in_dim)

model = Projector(in_dim, args.hidden_dim, args.proj_dim).to(device)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

best_loss = float("inf")

# ---------------- Run training ----------------
for epoch in range(1, args.epochs + 1):
    print(f"Epoch {epoch}/{args.epochs}")
    # create a sampler for one epoch (sampler yields patient_id batches)
    sampler = ContrastiveBatchSampler(list(patient_files.keys()), args.batch_patients, epochs=1)
    avg_loss = train_one_epoch(model, opt, sampler, device)
    print(f"  InfoNCE loss: {avg_loss:.6f}")
    if epoch % 2 == 0:
        acc = evaluate_linear_probe(model, device, sample_patients=1000)
        print(f"  Linear-probe acc (pooled projected embeddings) ~ {acc:.4f}")
    if avg_loss < best_loss:
        best_loss = avg_loss
        if args.save_projector:
            torch.save(model.state_dict(), "projector_best.pt")
            print("  Saved projector_best.pt")

torch.save(model.state_dict(), "projector_final.pt")
print("Training complete. Final projector saved to projector_final.pt")

# ---------------- Optionally transform all embeddings and save ----------------
if args.save_projected:
    os.makedirs(args.out_dir, exist_ok=True)
    pid_items = list(patient_files.items())
    with torch.no_grad():
        with tqdm(total=len(pid_items), desc="saving projected", leave=True, dynamic_ncols=True) as pbar_save:
            for pid, files in pid_items:
                if len(files) == 1:
                    arr = np.load(files[0])
                    if arr.ndim == 2:
                        X = torch.from_numpy(arr.astype(np.float32)).to(device)
                        Z = model(X)
                        Z = F.normalize(Z, dim=1).cpu().numpy()
                        out_path = os.path.join(args.out_dir, f"{safe_name(pid)}.npy")
                        np.save(out_path, Z)
                        pbar_save.set_postfix({"saved": safe_name(pid)})
                        pbar_save.update(1)
                        continue
                parts = []
                for f in files:
                    arr = np.load(f)
                    if arr.ndim == 1:
                        vec = arr.astype(np.float32)
                    elif arr.ndim == 2:
                        vec = arr[0].astype(np.float32)
                    else:
                        raise RuntimeError("Unexpected shape")
                    parts.append(vec)
                if len(parts) == 0:
                    pbar_save.update(1)
                    continue
                X = torch.from_numpy(np.stack(parts, axis=0)).to(device)
                Z = model(X)
                Z = F.normalize(Z, dim=1).cpu().numpy()
                out_path = os.path.join(args.out_dir, f"{safe_name(pid)}.npy")
                np.save(out_path, Z)
                pbar_save.set_postfix({"saved": safe_name(pid)})
                pbar_save.update(1)
    print("Saved projected embeddings to", args.out_dir)
