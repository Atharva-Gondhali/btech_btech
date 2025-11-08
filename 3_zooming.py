import os
import pandas as pd
from PIL import Image
from tqdm import tqdm

# -----------------------------
# Config
# -----------------------------
METADATA_CSV   = "metadata_preprocessed.csv"   # already normalized & filtered
OUTPUT_ROOT    = "Data_Preprocessed_Multi"     # new output directory
TARGET_SCALES  = { "20x": (224, 224), "10x": (112, 112) }  # scales & sizes

# -----------------------------
# 1. Load preprocessed metadata
# -----------------------------
df = pd.read_csv(METADATA_CSV)

# -----------------------------
# 2. Process each patch
# -----------------------------
records = []
for _, row in tqdm(df.iterrows(), total=len(df), desc="Generating multi-scale patches"):
    src_path   = row["filepath"]
    split      = row["split"]
    label      = row["label"]
    patient_id = row["patient_id"]

    try:
        img = Image.open(src_path).convert("RGB")
    except:
        continue

    # Save at different scales
    for scale_name, size in TARGET_SCALES.items():
        out_dir = os.path.join(OUTPUT_ROOT, split, label, scale_name)
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, os.path.basename(src_path))
        img.resize(size, Image.BILINEAR).save(out_path)
        records.append([out_path, label, split, patient_id, scale_name])

# -----------------------------
# 3. Save new metadata
# -----------------------------
processed_df = pd.DataFrame(records, 
                            columns=["filepath", "label", "split", "patient_id", "scale"])
processed_df.to_csv("metadata_preprocessed_multiscale.csv", index=False)

print("✅ Done. Saved metadata_preprocessed_multiscale.csv")
