"""
BraTS Tumor Segmentation — Streamlit App
Loads TextGuidedUNet, runs inference + Grad-CAM on uploaded .npy / image files.
"""

import os, cv2, io
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp
from PIL import Image

# ─── Constants ────────────────────────────────────────────────────────────────
IMG_SIZE = 128
TEXT_EMB_DIM = 768
MODEL_PATH = os.path.join(os.path.dirname(__file__), "best_model_final.pt")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ─── Model Architecture (from notebook) ──────────────────────────────────────
class TextProjection(nn.Module):
    def __init__(self, in_dim=768, hidden=512, out_dim=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(hidden, out_dim), nn.LayerNorm(out_dim), nn.GELU(),
        )
        self.out_dim = out_dim

    def forward(self, text_emb):
        return self.mlp(text_emb)


class CrossAttentionFusion(nn.Module):
    def __init__(self, img_ch, text_dim, heads=4):
        super().__init__()
        self.q_proj = nn.Linear(img_ch, img_ch)
        self.k_proj = nn.Linear(text_dim, img_ch)
        self.v_proj = nn.Linear(text_dim, img_ch)
        self.out_proj = nn.Linear(img_ch, img_ch)
        self.norm = nn.LayerNorm(img_ch)
        self.heads = heads
        self.scale = (img_ch // heads) ** -0.5

    def forward(self, feat, text_vec):
        B, C, H, W = feat.shape
        q = feat.permute(0, 2, 3, 1).reshape(B, H * W, C)
        q = self.q_proj(q)
        if text_vec.dim() == 2:
            text_vec = text_vec.unsqueeze(1)
        k = self.k_proj(text_vec)
        v = self.v_proj(text_vec)
        attn = torch.softmax(q @ k.transpose(-2, -1) * self.scale, dim=-1)
        out = attn @ v
        out = self.norm(out + q)
        out = self.out_proj(out)
        return out.permute(0, 2, 1).reshape(B, C, H, W)


class TextGuidedUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.unet = smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1)
        self.feat_conv = nn.Sequential(nn.Conv2d(1, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True))
        self.text_proj = TextProjection(TEXT_EMB_DIM, 512, 256)
        self.cross_attn = CrossAttentionFusion(img_ch=64, text_dim=256, heads=4)
        self.fusion = nn.Sequential(
            nn.Conv2d(64 + 256, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(True), nn.Dropout2d(0.1),
            nn.Conv2d(128, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.Conv2d(64, 1, 1),
        )

    def forward(self, image, text_emb):
        seg_out = self.unet(image)
        feat = self.feat_conv(seg_out)
        text_vec = self.text_proj(text_emb)
        feat_attn = self.cross_attn(feat, text_vec)
        B, _, H, W = feat_attn.shape
        text_spatial = text_vec.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, H, W)
        fused = torch.cat([feat_attn, text_spatial], dim=1)
        return self.fusion(fused)


# ─── Grad-CAM ────────────────────────────────────────────────────────────────
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.grads = self.feats = None
        self._hooks = [
            target_layer.register_forward_hook(lambda m, i, o: setattr(self, "feats", o)),
            target_layer.register_full_backward_hook(
                lambda m, gi, go: setattr(self, "grads", go[0] if go[0] is not None else gi[0])
            ),
        ]

    def generate(self, img, text_emb):
        self.model.zero_grad()
        logits = self.model(img, text_emb)
        score = torch.sigmoid(logits)[:, 0].sum()
        score.backward()
        w = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.feats).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=img.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam - cam.flatten(1).min(1)[0].view(-1, 1, 1, 1)
        cam = cam / (cam.flatten(1).max(1)[0].view(-1, 1, 1, 1) + 1e-8)
        return cam.detach().cpu().numpy()

    def remove(self):
        for h in self._hooks:
            h.remove()


# ─── Metrics ──────────────────────────────────────────────────────────────────
def compute_metrics(pred_mask, gt_mask):
    p = pred_mask.flatten().astype(float)
    t = gt_mask.flatten().astype(float)
    inter = (p * t).sum()
    union = p.sum() + t.sum()
    tp = inter
    fp = (p * (1 - t)).sum()
    fn = ((1 - p) * t).sum()
    return {
        "Dice": (2 * inter + 1) / (union + 1),
        "IoU": (inter + 1) / (union - inter + 1),
        "Precision": tp / (tp + fp + 1e-8),
        "Recall": tp / (tp + fn + 1e-8),
    }


# ─── Helpers ──────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model = TextGuidedUNet().to(DEVICE)
    ckpt = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
    state = ckpt.get("model", ckpt)
    model.load_state_dict(state)
    model.eval()
    return model


def load_image_input(uploaded_file):
    """Load an uploaded file as a 2D grayscale numpy array (or 3D volume)."""
    name = uploaded_file.name.lower()
    data = uploaded_file.read()
    if name.endswith(".npy"):
        arr = np.load(io.BytesIO(data), allow_pickle=True).astype(np.float32)
    else:
        pil = Image.open(io.BytesIO(data)).convert("L")
        arr = np.array(pil).astype(np.float32)
        arr = arr / (arr.max() + 1e-8)
    return arr


def preprocess_slice(sl):
    """Normalize and convert a 2D slice to model-ready tensor."""
    sl = cv2.resize(sl.astype(np.float32), (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    mu, sig = sl.mean(), sl.std()
    sl = (sl - mu) / (sig + 1e-8)
    img = np.stack([sl, sl, sl], axis=0)[None]  # (1, 3, H, W)
    return torch.from_numpy(img).float().to(DEVICE)


def preprocess_mask(mask_arr, slice_idx=None):
    """Convert mask array to binary 2D mask."""
    if mask_arr.ndim == 4:
        wt = (mask_arr[..., 1:].sum(-1) > 0).astype(np.float32)
    elif mask_arr.ndim == 3 and mask_arr.shape[-1] in (1, 3, 4):
        wt = (mask_arr.sum(-1) > 0).astype(np.float32)
    else:
        wt = (mask_arr > 0).astype(np.float32)

    if wt.ndim == 3 and slice_idx is not None:
        wt = wt[:, :, slice_idx]
    return cv2.resize(wt.astype(np.float32), (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)


def make_overlay_fig(image_2d, pred_mask, cam, gt_mask=None):
    """Create matplotlib figure with results."""
    has_gt = gt_mask is not None
    ncols = 4 if has_gt else 3
    fig, axes = plt.subplots(1, ncols, figsize=(4 * ncols, 4))

    axes[0].imshow(image_2d, cmap="gray")
    axes[0].set_title("Input MRI", fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(image_2d, cmap="gray")
    axes[1].imshow(np.ma.masked_where(pred_mask < 0.5, pred_mask), cmap="Reds", alpha=0.6)
    axes[1].set_title("Prediction", fontweight="bold")
    axes[1].axis("off")

    cam_smooth = cv2.GaussianBlur(cam, (15, 15), 0)
    cam_smooth = (cam_smooth - cam_smooth.min()) / (cam_smooth.max() - cam_smooth.min() + 1e-8)
    axes[2].imshow(image_2d, cmap="gray")
    axes[2].imshow(cam_smooth, cmap="jet", alpha=0.5)
    axes[2].set_title("Grad-CAM", fontweight="bold")
    axes[2].axis("off")

    if has_gt:
        axes[3].imshow(image_2d, cmap="gray")
        axes[3].imshow(np.ma.masked_where(gt_mask < 0.5, gt_mask), cmap="Greens", alpha=0.6)
        axes[3].set_title("Ground Truth", fontweight="bold")
        axes[3].axis("off")

    plt.tight_layout()
    return fig


# ─── Streamlit UI ─────────────────────────────────────────────────────────────
st.set_page_config(page_title="BraTS Tumor Segmentation", page_icon="🧠", layout="wide")

st.markdown("""
<style>
    .main { background: linear-gradient(135deg, #0f0c29, #302b63, #24243e); }
    .stApp { background: linear-gradient(135deg, #0f0c29, #302b63, #24243e); }
    h1 { color: #e0e0ff; text-align: center; }
    h2, h3 { color: #c0c0ff; }
    .metric-card {
        background: rgba(255,255,255,0.08);
        border-radius: 12px; padding: 20px;
        border: 1px solid rgba(255,255,255,0.15);
        text-align: center; backdrop-filter: blur(10px);
    }
    .metric-value { font-size: 2rem; font-weight: 700; color: #7dd3fc; }
    .metric-label { font-size: 0.9rem; color: #94a3b8; margin-top: 4px; }
    .upload-section {
        background: rgba(255,255,255,0.05);
        border-radius: 16px; padding: 24px;
        border: 1px solid rgba(255,255,255,0.1);
        margin-bottom: 20px;
    }
    .stButton>button {
        background: linear-gradient(90deg, #6366f1, #8b5cf6);
        color: white; border: none; border-radius: 8px;
        padding: 0.6rem 2rem; font-weight: 600;
    }
    .stButton>button:hover { background: linear-gradient(90deg, #818cf8, #a78bfa); }
</style>
""", unsafe_allow_html=True)

st.title("🧠 BraTS Tumor Segmentation & Grad-CAM")
st.markdown("<p style='text-align:center;color:#94a3b8;'>Upload a brain MRI (.npy or image) to get tumor prediction and model attention maps</p>", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    threshold = st.slider("Prediction Threshold", 0.1, 0.9, 0.5, 0.05)
    st.markdown("---")
    st.markdown("**Supported formats**")
    st.markdown("- `.npy` — NumPy array (2D slice or 3D volume)")
    st.markdown("- `.png`, `.jpg` — Grayscale image")
    st.markdown("---")
    st.markdown(f"**Device:** `{DEVICE}`")

# Upload section
col_up1, col_up2 = st.columns(2)

with col_up1:
    st.markdown('<div class="upload-section">', unsafe_allow_html=True)
    st.subheader("📤 Upload MRI Image")
    img_file = st.file_uploader("Image (.npy / .png / .jpg)", type=["npy", "png", "jpg", "jpeg"], key="img")
    st.markdown('</div>', unsafe_allow_html=True)

with col_up2:
    st.markdown('<div class="upload-section">', unsafe_allow_html=True)
    st.subheader("📤 Upload Ground Truth (optional)")
    mask_file = st.file_uploader("Mask (.npy / .png / .jpg)", type=["npy", "png", "jpg", "jpeg"], key="mask")
    st.markdown('</div>', unsafe_allow_html=True)

# ─── Main Logic ───────────────────────────────────────────────────────────────
if img_file is not None:
    # Load image
    img_arr = load_image_input(img_file)
    is_volume = img_arr.ndim == 3

    # Slice selector for volumes
    slice_idx = None
    if is_volume:
        n_slices = img_arr.shape[-1] if img_arr.shape[-1] != 3 else img_arr.shape[0]
        st.info(f"📦 3D volume detected — shape: {img_arr.shape}")
        slice_idx = st.slider("Select slice", 0, n_slices - 1, n_slices // 2)
        image_2d = img_arr[:, :, slice_idx] if img_arr.shape[-1] != 3 else img_arr[slice_idx]
    else:
        image_2d = img_arr

    # Load ground truth if provided
    gt_mask = None
    if mask_file is not None:
        mask_arr = load_image_input(mask_file)
        gt_mask = preprocess_mask(mask_arr, slice_idx)

    # Run button
    if st.button("🚀 Run Segmentation & Grad-CAM", use_container_width=True):
        with st.spinner("Loading model & running inference..."):
            model = load_model()
            img_tensor = preprocess_slice(image_2d)
            dummy_text = torch.zeros(1, TEXT_EMB_DIM).to(DEVICE)

            # Prediction
            with torch.no_grad():
                logits = model(img_tensor, dummy_text)
            pred_prob = torch.sigmoid(logits).cpu().numpy()[0, 0]
            pred_mask = (pred_prob > threshold).astype(np.float32)

            # Grad-CAM
            gcam = GradCAM(model, model.unet.decoder.blocks[-2])
            with torch.set_grad_enabled(True):
                cams = gcam.generate(img_tensor, dummy_text)
            gcam.remove()
            cam = cams[0, 0]

        # Display image for resize reference
        disp_img = cv2.resize(image_2d, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)

        # Results
        st.markdown("---")
        st.subheader("📊 Results")
        fig = make_overlay_fig(disp_img, pred_mask, cam, gt_mask)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        # Metrics (if GT available)
        if gt_mask is not None:
            st.markdown("---")
            st.subheader("📈 Segmentation Metrics")
            metrics = compute_metrics(pred_mask, gt_mask)
            cols = st.columns(4)
            for col, (name, val) in zip(cols, metrics.items()):
                with col:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-value">{val:.4f}</div>
                        <div class="metric-label">{name}</div>
                    </div>
                    """, unsafe_allow_html=True)

        # Prediction stats
        st.markdown("---")
        st.subheader("ℹ️ Prediction Stats")
        c1, c2, c3 = st.columns(3)
        c1.metric("Tumor Pixels", int(pred_mask.sum()))
        c2.metric("Coverage %", f"{pred_mask.mean() * 100:.2f}%")
        c3.metric("Max Confidence", f"{pred_prob.max():.4f}")

else:
    st.markdown("""
    <div style='text-align:center; padding:60px; color:#64748b;'>
        <h3>👆 Upload an MRI image to get started</h3>
        <p>You can try with the sample files in the <code>sample/</code> directory</p>
    </div>
    """, unsafe_allow_html=True)
