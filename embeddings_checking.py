#!/usr/bin/env python3
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics.pairwise import cosine_distances
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# CONFIG
METADATA_CSV = "metadata_preprocessed_multiscale.csv"
NPY_DIR = "embeddings_npy"
SAMPLE_MAX = 5000   # max patients to sample (reduce if still heavy)
PCA_DIMS = 50       # reduce before t-SNE
TSNE_DIMS = 2
RANDOM_SEED = 0

# load metadata and patient list
df = pd.read_csv(METADATA_CSV)
patients = df.groupby("patient_id").first().reset_index()
label_values = sorted(df["label"].unique())
label_map = {lab: i for i, lab in enumerate(label_values)}

# sample patient ids (deterministic)
np.random.seed(RANDOM_SEED)
all_pids = patients["patient_id"].values
if len(all_pids) > SAMPLE_MAX:
    sampled_idx = np.random.choice(len(all_pids), SAMPLE_MAX, replace=False)
    sampled_patients = patients.iloc[sampled_idx].reset_index(drop=True)
else:
    sampled_patients = patients.copy().reset_index(drop=True)

X_list = []
y_list = []
pids = []
missing = 0

for _, row in sampled_patients.iterrows():
    pid = row["patient_id"]
    safe_name = "".join(c if c.isalnum() or c in "-_." else "_" for c in str(pid)).rstrip("._-")
    path = os.path.join(NPY_DIR, safe_name + ".npy")
    if not os.path.exists(path):
        missing += 1
        continue
    emb = np.load(path)
    if emb.ndim == 1:
        emb = emb[None, :]
    pooled = emb.mean(axis=0)
    X_list.append(pooled)
    y_list.append(label_map[row["label"]])
    pids.append(pid)

X = np.vstack(X_list).astype(np.float32)
y = np.array(y_list, dtype=np.int32)

print(f"Loaded pooled embeddings: {X.shape}; labels counts: {np.bincount(y)}; missing files: {missing}")

# PCA for dimensionality reduction (fast, memory-friendly)
if X.shape[1] > PCA_DIMS:
    pca = PCA(n_components=PCA_DIMS, random_state=RANDOM_SEED)
    X_reduced = pca.fit_transform(X)
    print(f"PCA reduced from {X.shape[1]} -> {X_reduced.shape[1]} explained_var_ratio_sum={pca.explained_variance_ratio_.sum():.3f}")
else:
    X_reduced = X.copy()

# Linear-probe (logistic regression) on reduced features
clf = LogisticRegression(max_iter=2000, solver="lbfgs")
clf.fit(X_reduced, y)
pred = clf.predict(X_reduced)
acc = accuracy_score(y, pred)
print(f"Linear-probe accuracy on sampled pooled embeddings: {acc:.4f}")

# Intra vs inter class cosine distances computed on the sample (per-class)
intra_means = []
inter_means = []
for c in np.unique(y):
    idx = np.where(y == c)[0]
    if len(idx) < 2:
        continue
    S = X_reduced[idx]
    # compute pairwise distances for this class only (smaller)
    intra = cosine_distances(S, S)
    iu = np.triu_indices(intra.shape[0], k=1)
    if iu[0].size > 0:
        intra_means.append(intra[iu].mean())
    others = X_reduced[y != c]
    if others.shape[0] > 0:
        inter_means.append(cosine_distances(S, others).mean())

print("Mean intra-class cosine distance (sample):", np.mean(intra_means) if intra_means else float("nan"))
print("Mean inter-class cosine distance (sample):", np.mean(inter_means) if inter_means else float("nan"))

# t-SNE on PCA-reduced features (cheap and small memory)
tsne_n = min(len(X_reduced), 2000)  # limit t-SNE points
idx_tsne = np.random.RandomState(RANDOM_SEED).choice(len(X_reduced), tsne_n, replace=False)
X_tsne_in = X_reduced[idx_tsne]

print(f"Running t-SNE on {X_tsne_in.shape[0]} points (PCA->TSNE). This may take a minute.")
tsne = TSNE(n_components=TSNE_DIMS, random_state=RANDOM_SEED, init="pca", learning_rate="auto", perplexity=30)
Z = tsne.fit_transform(X_tsne_in)
print("t-SNE done. Sample coords (first 5):")
print(Z[:5])
print("Sample labels (first 20):", y[idx_tsne][:20])

# save reduced data for inspection
np.save("pooled_embeddings_reduced.npy", X_reduced)
np.save("pooled_labels_sampled.npy", y)
print("Saved pooled_embeddings_reduced.npy and pooled_labels_sampled.npy")
