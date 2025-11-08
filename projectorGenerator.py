#!/usr/bin/env python3
"""
save_projected_embeddings.py

Usage examples:
  python save_projected_embeddings.py --npy_dir embeddings_npy --metadata metadata_preprocessed_multiscale.csv \
    --projector projector_best.pt --out_dir embeddings_projected_npy --num_workers 6 --to_fp16

Notes:
  - Worker processes run on CPU. Provide a projector checkpoint (state_dict) compatible with the Projector architecture below.
  - Input layout supported:
      * per-patient .npy file with shape [T, D] (preferred)
      * many per-patch .npy files named with patient token (fallback)
  - Output: per-patient .npy file saved as <safe_patient_id>.npy containing [T, D_proj].
"""
import argparse
import os
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
import pandas as pd
import random
import multiprocessing

# ---------------- CLI ----------------
parser = argparse.ArgumentParser()
parser.add_argument("--metadata", type=str, default="metadata_preprocessed_multiscale.csv")
parser.add_argument("--npy_dir", type=str, default="embeddings_npy")
parser.add_argument("--projector", type=str, default="projector_best.pt")
parser.add_argument("--out_dir", type=str, default="embeddings_projected_npy")
parser.add_argument("--hidden_dim", type=int, default=512)
parser.add_argument("--proj_dim", type=int, default=128)
parser.add_argument("--num_workers", type=int, default=6)
parser.add_argument("--to_fp16", action="store_true", help="Save projected embeddings as float16 to reduce disk")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

# ---------------- Helpers ----------------
def safe_name(x):
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in str(x)).rstrip("._-")

def discover_patient_files(npy_dir, patients):
    npy_dir = Path(npy_dir)
    patient_files = {}
    for p in patients:
        s = safe_name(p)
        f1 = npy_dir / f"{s}.npy"
        if f1.exists():
            patient_files[p] = [str(f1)]
            continue
        # fallback: all files starting with token
        hits = sorted([str(pf) for pf in npy_dir.glob(f"{s}*.npy")])
        if hits:
            patient_files[p] = hits
    # best-effort: if some patients missing, try substring match across all files
    missing = [p for p in patients if p not in patient_files]
    if missing:
        all_npy = sorted([str(f) for f in npy_dir.glob("*.npy")])
        for f in all_npy:
            fname = Path(f).name
            for p in missing[:]:
                if str(p) in fname or safe_name(p) in fname:
                    patient_files.setdefault(p, []).append(f)
                    if p in missing: missing.remove(p)
    # keep only discovered
    patient_files = {p: files for p, files in patient_files.items() if len(files) > 0}
    return patient_files

# ---------------- Projector architecture (must match training) ----------------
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

# ---------------- Worker function ----------------
def worker_transform(args_tuple):
    """
    Runs in worker process on CPU.
    args_tuple: (pid, files_list, projector_state_dict_bytes, in_dim, hidden_dim, proj_dim, to_fp16, out_dir)
    projector_state_dict_bytes is a serialized state_dict via torch.save to bytes to avoid loading from disk repeatedly.
    """
    import io, torch, numpy as np
    pid, files_list, proj_state_bytes, in_dim, hidden_dim, proj_dim, to_fp16, out_dir = args_tuple

    # load projector on CPU
    buffer = io.BytesIO(proj_state_bytes)
    state = torch.load(buffer, map_location="cpu")
    model = Projector(in_dim, hidden_dim, proj_dim)
    # handle either full state_dict or nested keys
    if isinstance(state, dict) and not any(k.startswith("_") for k in state.keys()):
        try:
            model.load_state_dict(state)
        except Exception:
            # attempt common wrappers
            if "state_dict" in state:
                model.load_state_dict(state["state_dict"])
            elif "model_state" in state:
                model.load_state_dict(state["model_state"])
            else:
                # try stripping "module."
                sd = {k.replace("module.", ""): v for k,v in state.items()}
                model.load_state_dict(sd)
    else:
        model = state  # fallback if entire model saved
    model.eval()

    # gather all per-patch vectors for this patient
    parts = []
    for f in files_list:
        arr = np.load(f, mmap_mode="r")
        if arr.ndim == 1:
            parts.append(arr.astype(np.float32))
        elif arr.ndim == 2:
            # if single file contains multiple rows, append all
            # convert to float32 now
            parts.extend([row.astype(np.float32) for row in arr])
        else:
            raise RuntimeError(f"Unexpected array shape {arr.shape} in {f}")
    if len(parts) == 0:
        return pid, None, "empty"
    X = np.stack(parts, axis=0)  # [T, D_in]
    X_t = torch.from_numpy(X).float()  # CPU tensor
    with torch.no_grad():
        Z = model(X_t)                   # [T, D_proj]
        Z = F.normalize(Z, dim=1)        # normalize for cosine if desired
        Z_np = Z.cpu().numpy()
    if to_fp16:
        Z_np = Z_np.astype(np.float16)
    out_path = os.path.join(out_dir, f"{safe_name(pid)}.npy")
    np.save(out_path, Z_np)
    return pid, out_path, "ok"

# ---------------- Main ----------------
def main():
    random.seed(args.seed)
    np.random.seed(args.seed)

    df = pd.read_csv(args.metadata)
    patients = df["patient_id"].unique().tolist()
    patient_files = discover_patient_files(args.npy_dir, patients)
    if len(patient_files) == 0:
        raise SystemExit("No embedding files found under --npy_dir; check paths and filenames.")

    # detect input dim from a sample
    sample_files = next(iter(patient_files.values()))
    sample_arr = np.load(sample_files[0], mmap_mode="r")
    if sample_arr.ndim == 2:
        in_dim = sample_arr.shape[1]
    elif sample_arr.ndim == 1:
        in_dim = sample_arr.shape[0]
    else:
        raise RuntimeError("Unexpected sample shape: " + str(sample_arr.shape))

    # load projector state_dict once and serialize to bytes for worker processes
    proj_path = Path(args.projector)
    if not proj_path.exists():
        raise SystemExit(f"Projector checkpoint not found: {proj_path}")
    proj_state = torch.load(str(proj_path), map_location="cpu")
    # serialize to bytes
    import io
    buf = io.BytesIO()
    torch.save(proj_state, buf)
    proj_state_bytes = buf.getvalue()

    os.makedirs(args.out_dir, exist_ok=True)

    items = list(patient_files.items())
    total = len(items)
    print(f"Found {total} patients to transform. Workers={args.num_workers}. Output dir: {args.out_dir}")

    # prepare worker args
    worker_args = [
        (pid, files, proj_state_bytes, in_dim, args.hidden_dim, args.proj_dim, args.to_fp16, args.out_dir)
        for pid, files in items
    ]

    # run pool
    done = 0
    failures = []
    with ProcessPoolExecutor(max_workers=args.num_workers) as exe:
        futures = {exe.submit(worker_transform, wa): wa[0] for wa in worker_args}
        for fut in tqdm(as_completed(futures), total=total, desc="projecting", dynamic_ncols=True):
            pid = futures[fut]
            try:
                res = fut.result()
                done += 1
            except Exception as e:
                failures.append((pid, str(e)))

    print(f"Finished. Transformed: {done}/{total}. Failures: {len(failures)}")
    if failures:
        print("Some failures (patient_id, error):")
        for f in failures[:20]:
            print(f)

if __name__ == "__main__":
    main()
