MSI vs MSS Classification — Frontend
====================================

This repository contains training scripts for multi-scale Swin + MIL models and a simple Gradio app to run inference on a single image.

Quick start
-----------

1) Install dependencies (ensure you pick the right CUDA wheel for torch if needed):

```
pip install -r requirements.txt
```

2) Ensure the following model files are in the project root:

- `swin_finetuned_model.pth` — finetuned Swin-T backbone (used to compute embeddings)
- `mil_transformer_from_embeddings_attn_tuned.pth` — trained MIL transformer (preferred)
	- or `mil_transformer_from_embeddings.pth` as a fallback
- `mil_transformer_best_threshold.json` — best probability threshold (optional; defaults to 0.5)

3) Launch the app:

```
python app.py
```

By default, the app runs at http://localhost:7860.

How it works
------------

- The app creates two multiscale variants of your uploaded image (10x and 20x) similar to training.
- A finetuned Swin-T encoder generates embeddings for each scale.
- A Transformer-based MIL model with attention pooling predicts the probability of MSS (positive class).
- The decision threshold is loaded from `mil_transformer_best_threshold.json` if present.

Troubleshooting
---------------

- If the app shows a warning about missing checkpoints, verify the files listed above exist in the root directory.
- For CUDA usage, install the appropriate torch version with matching CUDA toolkit.

