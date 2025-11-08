# inspect_h5_csv.py
import h5py, pandas as pd, collections, sys

H5  = sys.argv[1] if len(sys.argv) > 1 else "swin_finetuned_embeddings.h5"
CSV = sys.argv[2] if len(sys.argv) > 2 else "metadata_preprocessed_multiscale.csv"

print(f"Inspecting H5: {H5}")
with h5py.File(H5, "r") as hf:
    total = 0
    depth_ctr   = collections.Counter()
    second_tok  = collections.Counter()
    third_tok   = collections.Counter()
    fourth_tok  = collections.Counter()
    samples     = []

    def visit(name, obj):
        nonlocal_vars["total"] += 1
        parts = name.split("/")
        depth_ctr[len(parts)] += 1
        if len(parts) > 1: second_tok[parts[1]] += 1
        if len(parts) > 2: third_tok[parts[2]] += 1
        if len(parts) > 3: fourth_tok[parts[3]] += 1
        if isinstance(obj, h5py.Dataset) and len(samples) < 20:
            samples.append((name, obj.shape, obj.dtype))

    nonlocal_vars = {"total": 0}
    hf.visititems(visit)
    total = nonlocal_vars["total"]

print("TOTAL datasets:", total)
print("Path depth histogram (number of /parts):", dict(depth_ctr))
print("Top tokens at depth=2:", second_tok.most_common(10))
print("Top tokens at depth=3:", third_tok.most_common(10))
print("Top tokens at depth=4:", fourth_tok.most_common(10))
print("Sample datasets:")
for k, shp, dt in samples:
    print("  ", k, shp, dt)

print("\nInspecting CSV:", CSV)
df = pd.read_csv(CSV)
print("Rows:", len(df))
print("Unique patient_id:", df["patient_id"].nunique())
print("Unique split (raw):", df["split"].value_counts(dropna=False).to_dict())
print("Unique scale (raw):", df["scale"].value_counts(dropna=False).to_dict())

df["split_norm"] = df["split"].astype(str).str.strip().str.lower()
df["scale_norm"] = df["scale"].astype(str).str.strip().str.lower()
print("Unique split (norm):", df["split_norm"].value_counts(dropna=False).to_dict())
print("Unique scale (norm):", df["scale_norm"].value_counts(dropna=False).to_dict())

split_by_pid = df.groupby("patient_id")["split_norm"].nunique().value_counts().to_dict()
print("How many splits per patient? {n_splits: #patients}:", split_by_pid)
