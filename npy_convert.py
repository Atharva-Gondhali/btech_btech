import os
import h5py
import numpy as np
import tempfile
from multiprocessing import Pool
from tqdm import tqdm


# ----------- CONFIGURATION -----------
H5_PATH = "swin_embeddings_corrected.h5"  # update to your WSL-native path
OUT_DIR = "embeddings_npy"                # output directory (WSL-native)
WORKERS = 6                                              # set 0 for serial
RECURSIVE = True                                         # collect all datasets under each patient
OVERWRITE = False                                        # skip if file exists
# -------------------------------------

def safe_filename(pid):
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in str(pid)).rstrip("._-")

def collect_embeddings(h5_path, pid, recursive=True):
    with h5py.File(h5_path, "r") as hf:
        if pid not in hf:
            raise KeyError(f"{pid} not found in HDF5")
        group = hf[pid]
        arrays = []
        if recursive:
            def visitor(name, obj):
                if isinstance(obj, h5py.Dataset):
                    arrays.append(obj[()])
            group.visititems(visitor)
        else:
            for name, obj in group.items():
                if isinstance(obj, h5py.Dataset):
                    arrays.append(obj[()])
        if not arrays:
            raise ValueError(f"No datasets under {pid}")
        return np.concatenate([a.astype(np.float32) for a in arrays], axis=0)

def atomic_save_npy(arr, final_path):
    out_dir = os.path.dirname(final_path)
    os.makedirs(out_dir, exist_ok=True)
    fd, tmp_base = tempfile.mkstemp(prefix="tmp_", dir=out_dir)
    os.close(fd)
    tmp_npy = tmp_base + ".npy"
    try:
        np.save(tmp_npy, arr, allow_pickle=False)
        os.replace(tmp_npy, final_path)
    except Exception:
        for p in (tmp_npy, tmp_base):
            try:
                if os.path.exists(p): os.remove(p)
            except: pass
        raise

def convert_one(args):
    h5_path, pid, out_dir, recursive, overwrite = args
    try:
        safe_name = safe_filename(pid)
        out_path = os.path.join(out_dir, safe_name + ".npy")
        if os.path.exists(out_path) and not overwrite:
            return (pid, out_path, "skipped")
        arr = collect_embeddings(h5_path, pid, recursive)
        atomic_save_npy(arr, out_path)
        return (pid, out_path, "ok")
    except Exception as e:
        return (pid, None, f"error: {e}")

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    with h5py.File(H5_PATH, "r") as hf:
        pids = list(hf.keys())
    print(f"Found {len(pids)} patient IDs in HDF5")

    tasks = [(H5_PATH, pid, OUT_DIR, RECURSIVE, OVERWRITE) for pid in pids]
    results = []

    if WORKERS > 0:
        with Pool(WORKERS) as pool:
            for res in tqdm(pool.imap_unordered(convert_one, tasks), total=len(tasks)):
                results.append(res)
    else:
        for task in tqdm(tasks):
            results.append(convert_one(task))

    ok = [r for r in results if r[2] == "ok"]
    skipped = [r for r in results if r[2] == "skipped"]
    errors = [r for r in results if r[2].startswith("error")]

    print(f"\n✅ Converted: {len(ok)}  ⏭️ Skipped: {len(skipped)}  ❌ Errors: {len(errors)}")
    if errors:
        print("Sample errors:")
        for pid, _, msg in errors[:5]:
            print(f"  {pid}: {msg}")

if __name__ == "__main__":
    main()
