import os
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torchvision.transforms as transforms
import timm
import gradio as gr


# =====================
# Paths & Config
# =====================
ROOT = Path(__file__).parent
SWIN_CKPT = ROOT / "swin_finetuned_model.pth"
MIL_CKPT_BASE = ROOT / "mil_transformer_from_embeddings.pth"
THRESHOLD_JSON = ROOT / "mil_transformer_best_threshold.json"

EMBED_DIM = 768
NUM_HEADS = 8
NUM_LAYERS = 4
DROPOUT = 0.1

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =====================
# Model components (match training)
# =====================
def sinusoidal_positional_encoding(L: int, D: int, device):
    pe = torch.zeros(L, D, device=device)
    position = torch.arange(0, L, dtype=torch.float32, device=device).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, D, 2, device=device).float() * (-math.log(10000.0) / D))
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe


class AttentionMILPool(nn.Module):
    pass  # Not used in base model; kept as placeholder


class MultiScaleTransformerMIL(nn.Module):
    """
    Base CLS-pooling MIL model (matches 6_train.py):
    - Scale embeddings (10x/20x)
    - Transformer encoder
    - Prepend CLS token, take CLS output, classify into 2 logits (MSS index = 1)
    """
    def __init__(self, embedding_dim: int, num_heads: int, num_layers: int, dropout: float):
        super().__init__()
        self.embedding_dim = embedding_dim

        self.scale_embeddings = nn.Embedding(2, embedding_dim)
        enc = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc, num_layers=num_layers)

        self.cls_token  = nn.Parameter(torch.randn(1, 1, embedding_dim))
        self.input_norm = nn.LayerNorm(embedding_dim)
        self.proj       = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 2),
        )

    def forward(self, emb_pad: torch.Tensor, sc_pad: torch.Tensor, pad_mask: torch.Tensor):
        B, L, D = emb_pad.shape
        x = emb_pad + self.scale_embeddings(sc_pad)
        pos = sinusoidal_positional_encoding(L, D, emb_pad.device).unsqueeze(0)
        x = self.input_norm(x + pos)
        x = self.proj(x)

        cls = self.cls_token.expand(B, 1, D)
        x = torch.cat([cls, x], dim=1)

        if pad_mask is not None:
            cls_mask = torch.zeros(B, 1, dtype=torch.bool, device=pad_mask.device)
            pad_mask_ext = torch.cat([cls_mask, pad_mask], dim=1)
        else:
            pad_mask_ext = None

        z = self.encoder(x, src_key_padding_mask=pad_mask_ext)
        cls_out = z[:, 0, :]
        logits = self.classifier(cls_out)
        return logits


# =====================
# Feature extractor (Swin-T)
# =====================
def build_feature_extractor(ckpt_path: Path):
    model = timm.create_model(
        "swin_tiny_patch4_window7_224",
        pretrained=False,
        num_classes=0,
        global_pool="avg",
    )
    if ckpt_path.exists():
        state = torch.load(ckpt_path, map_location="cpu")
        # Handle possible "backbone." prefix as in training scripts
        if any(k.startswith("backbone.") for k in state.keys()):
            state = {k.replace("backbone.", "", 1): v for k, v in state.items() if k.startswith("backbone.")}
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"[Swin] Loaded checkpoint: missing={len(missing)}, unexpected={len(unexpected)}")
    else:
        print(f"[Swin] Warning: checkpoint not found at {ckpt_path}. Using random-initialized encoder.")
    model.eval().to(DEVICE)
    return model


def build_mil_model(ckpt_base: Path):
    model = MultiScaleTransformerMIL(
        embedding_dim=EMBED_DIM,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
    ).to(DEVICE)

    if ckpt_base.exists():
        state = torch.load(ckpt_base, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"[MIL] Loaded checkpoint '{ckpt_base.name}': missing={len(missing)}, unexpected={len(unexpected)}")
    else:
        print("[MIL] Warning: MIL checkpoint not found. The app will not produce meaningful predictions.")

    model.eval()
    return model


def load_threshold(json_path: Path, default: float = 0.5) -> float:
    if json_path.exists():
        try:
            with open(json_path, "r") as f:
                data = json.load(f)
            # Accept either {"best_threshold": x} or a raw number
            if isinstance(data, dict) and "best_threshold" in data:
                return float(data["best_threshold"])
            if isinstance(data, (int, float)):
                return float(data)
        except Exception as e:
            print(f"[Thr] Failed to read threshold JSON: {e}")
    return float(default)


# =====================
# Preprocess and inference
# =====================
IMG_TRANSFORM_224 = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def make_multiscale_tensors(pil_img: Image.Image) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Create two scale variants similar to training data:
    - 20x: direct resize to 224
    - 10x: downscale to 112 then (the pipeline upsizes to 224) to mimic lower mag
    Returns: (embeddings_input_images [N,3,224,224], scale_ids [N])
    """
    img20 = IMG_TRANSFORM_224(pil_img)
    img10_small = pil_img.resize((112, 112), Image.BILINEAR)
    img10 = IMG_TRANSFORM_224(img10_small)
    imgs = torch.stack([img10, img20], dim=0)  # order: 10x, 20x
    scales = torch.tensor([0, 1], dtype=torch.long)
    return imgs, scales


@torch.no_grad()
def extract_embeddings(encoder, imgs: torch.Tensor) -> torch.Tensor:
    encoder = encoder.to(DEVICE)
    imgs = imgs.to(DEVICE, non_blocking=True)
    feats = encoder(imgs)  # (N, D)
    return feats.float().detach().cpu()


@torch.no_grad()
def predict_image(pil_img: Image.Image, encoder, mil_model, threshold: float) -> dict:
    # Prepare tokens
    imgs, scales = make_multiscale_tensors(pil_img)
    feats = extract_embeddings(encoder, imgs)  # (N, D)

    # Build batch of size 1 for MIL: (B=1, L=N, D)
    emb_pad = feats.unsqueeze(0).to(DEVICE)
    sc_pad = scales.unsqueeze(0).to(DEVICE)
    pad_mask = torch.zeros(1, emb_pad.size(1), dtype=torch.bool, device=DEVICE)

    logits = mil_model(emb_pad, sc_pad, pad_mask)  # (1,2)
    prob = torch.softmax(logits, dim=1)[0]
    prob_mss = prob[1].item()  # MSS is index 1 per training
    label = "MSS" if prob_mss >= threshold else "MSI"
    return {
        "label": label,
        "prob_MSS": float(prob_mss),
        "prob_MSI": float(1.0 - prob_mss),
        "threshold": float(threshold),
    }


# =====================
# Build app
# =====================
_ENCODER = build_feature_extractor(SWIN_CKPT)
_MIL = build_mil_model(MIL_CKPT_BASE)
_THR = load_threshold(THRESHOLD_JSON, default=0.5)


def infer_gradio(img: Image.Image):
    if img is None:
        return {"Error: No image provided": 1.0}, ""
    try:
        res = predict_image(img.convert("RGB"), _ENCODER, _MIL, _THR)
        # Format confidence display with color-coded label
        label_class = res['label']
        confidence = res['prob_MSS'] if label_class == "MSS" else res['prob_MSI']
        
        # Check if prediction is uncertain (close to threshold or low confidence)
        threshold = res['threshold']
        uncertainty_margin = 0.15  # If within 15% of threshold, show warning
        is_uncertain = abs(res['prob_MSS'] - threshold) < uncertainty_margin or confidence < 0.70
        
        # Details text with formatted percentages
        details = f"""
        ### Probability Breakdown
        - **MSS**: {res['prob_MSS']*100:.1f}%
        - **MSI**: {res['prob_MSI']*100:.1f}%
        
        *Decision threshold: {res['threshold']:.2f}*
        """
        
        # Add warning for uncertain predictions
        if is_uncertain:
            details += f"""
        
        ---
        
        **Clinical Advisory:** The model shows relatively low confidence in this prediction. 
        These results should be interpreted with caution and **confirmed through clinical consultation** 
        and additional diagnostic methods. Please consult with a qualified pathologist or oncologist 
        for definitive diagnosis.
        """
        
        return {
            f"{label_class}": confidence,
        }, details
    except Exception as e:
        return {f"Error: {str(e)}": 1.0}, f"**Error Details:** {str(e)}"


# Custom CSS for enhanced styling
custom_css = """
#main-container {
    max-width: 1200px;
    margin: auto;
}

.header-text {
    text-align: center;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    font-size: 2.5em !important;
    font-weight: 800 !important;
    margin-bottom: 0.5em;
}

.subtitle {
    text-align: center;
    color: #666;
    font-size: 1.1em;
    margin-bottom: 2em;
}

.upload-container {
    border: 2px dashed #667eea;
    border-radius: 15px;
    padding: 20px;
    background: rgba(102, 126, 234, 0.03);
}

.result-container {
    border-radius: 15px;
    padding: 20px;
    background: rgba(102, 126, 234, 0.05);
    box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    min-height: 400px;
    display: flex;
    flex-direction: column;
}

.predict-btn {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
    border: none !important;
    font-size: 1.1em !important;
    font-weight: 600 !important;
    padding: 12px 40px !important;
    border-radius: 25px !important;
    transition: all 0.3s ease !important;
}

.predict-btn:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(102, 126, 234, 0.4) !important;
}

.footer-text {
    text-align: center;
    color: #999;
    font-size: 0.9em;
    margin-top: 2em;
    padding-top: 1em;
    border-top: 1px solid #eee;
}

.info-box {
    background: rgba(102, 126, 234, 0.08);
    border-radius: 10px;
    padding: 15px;
    margin: 15px 0;
    border-left: 4px solid #667eea;
}
"""

with gr.Blocks(title="MSI vs MSS Classifier", css=custom_css, theme=gr.themes.Soft()) as demo:
    with gr.Column(elem_id="main-container"):
        # Header
        gr.Markdown(
            """
            <h1 class="header-text">🔬 MSI vs MSS Classifier</h1>
            <p class="subtitle">Advanced AI-powered Microsatellite Instability Detection for H&E Histopathology Images</p>
            """,
            elem_classes="header"
        )
        
        # Info box
        with gr.Row():
            gr.Markdown(
                """
                <div class="info-box">
                
                **How it works:**
                This deep learning model analyzes H&E-stained tissue patches using multi-scale embeddings (10× and 20× magnification) 
                and a Transformer-based Multiple Instance Learning architecture to predict Microsatellite Instability status.
                
                </div>
                """
            )
        
        # Main interface
        with gr.Row(equal_height=True):
            # Left column - Input
            with gr.Column(scale=1):
                gr.Markdown("### Upload Image")
                inp = gr.Image(
                    type="pil", 
                    label="H&E Histopathology Patch",
                    elem_classes="upload-container"
                )
                btn = gr.Button(
                    "Analyze Image",
                    variant="primary",
                    size="lg",
                    elem_classes="predict-btn"
                )
                
                gr.Markdown(
                    """
                    <small>
                    
                    **Supported formats:** PNG, JPG, JPEG
                    
                    **Tip:** For best results, use high-quality H&E-stained tissue images
                    </small>
                    """
                )
            
            # Right column - Output
            with gr.Column(scale=1):
                with gr.Column(elem_classes="result-container"):
                    gr.Markdown("### Prediction Results")
                    out = gr.Label(
                        label="Classification",
                        num_top_classes=2,
                        show_label=False
                    )
                    details = gr.Markdown(
                        label="Details",
                        value="*Upload an image and click 'Analyze Image' to see results*"
                    )
        
        # Footer
        gr.Markdown(
            """
            <div class="footer-text">
            
            **Model Architecture:** Swin Transformer (feature extraction) + Multi-scale MIL Transformer (classification)
            
            MSS: Microsatellite Stable | MSI: Microsatellite Instability
            </div>
            """
        )
    
    # Wire up the interaction
    btn.click(fn=infer_gradio, inputs=inp, outputs=[out, details])


if __name__ == "__main__":
    # Share=False by default; set to True if you need a public link.
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
