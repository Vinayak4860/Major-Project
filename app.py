import streamlit as st
import numpy as np
from PIL import Image
import io
import time
import base64
import torch
import torch.nn as nn
from torchvision import transforms, models
from transformers import AutoTokenizer, GPT2LMHeadModel, GPT2Config
from pathlib import Path

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RadReport AI",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)

class config:
    MAX_SEQ_LENGTH = 128
    NUM_LAYERS = 4
    NUM_HEADS = 8

class VisualGroundingEncoder(nn.Module):
    def __init__(self, embed_dim=512):
        super().__init__()
        # The checkpoint already contains the ResNet-50 weights.
        # Avoid downloading ImageNet weights at runtime.
        resnet = models.resnet50(weights=None)
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])
        
        self.projection = nn.Sequential(
            nn.Conv2d(2048, embed_dim, kernel_size=1),
            nn.Dropout(0.1)
        )

        # Matches training checkpoint: 7×7 grid → 49 tokens
        self.pos_embedding = nn.Parameter(torch.randn(1, 49, embed_dim) * 0.02)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x = self.backbone(images)          # (B, 2048, 7, 7)
        x = self.projection(x)             # (B, D, 7, 7)
        b, d, h, w = x.shape
        x = x.flatten(2).transpose(1, 2)   # (B, 49, D)
        return x + self.pos_embedding

class ReportGenerator(nn.Module):
    def __init__(self, vocab_size, embed_dim=512, num_layers=4, num_heads=8):
        super().__init__()
        gpt_config = GPT2Config(
            vocab_size=vocab_size,
            n_positions=config.MAX_SEQ_LENGTH,
            n_embd=embed_dim,
            n_layer=num_layers,
            n_head=num_heads,
            resid_pdrop=0.1,
            embd_pdrop=0.1,
            attn_pdrop=0.1,
        )
        self.decoder = GPT2LMHeadModel(gpt_config)
        
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=0.1,
            batch_first=True
        )
        self.layer_norm = nn.LayerNorm(embed_dim)

    def forward(
        self,
        visual_features: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ):
        # Text features from GPT-2 transformer (before lm_head)
        text = self.decoder.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask,
        ).last_hidden_state  # (B, T, D)

        # Cross-attend text queries to visual tokens
        attn_out, attn_weights = self.cross_attention(
            query=text,
            key=visual_features,
            value=visual_features,
            need_weights=True,
        )

        fused = self.layer_norm(text + attn_out)
        logits = self.decoder.lm_head(fused)
        return logits, attn_weights

class RadiologyReportModel(nn.Module):
    def __init__(self, vocab_size, embed_dim=512):
        super().__init__()
        self.encoder = VisualGroundingEncoder(embed_dim=embed_dim)
        self.generator = ReportGenerator(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            num_layers=config.NUM_LAYERS,
            num_heads=config.NUM_HEADS
        )
        
    def forward(self, images, input_ids, attention_mask=None):
        visual_features = self.encoder(images)
        logits, attention_weights = self.generator(visual_features, input_ids, attention_mask)
        return logits, attention_weights

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Mono:wght@400;500&family=DM+Sans:wght@300;400;500;600&display=swap');

/* Global */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}
.stApp {
    background: #0b0f1a;
    color: #e8eaf0;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #0f1420 !important;
    border-right: 1px solid #1e2538;
}
section[data-testid="stSidebar"] * {
    color: #a8b0c8 !important;
}
section[data-testid="stSidebar"] h1, 
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: #e8eaf0 !important;
}

/* Hide default Streamlit header */
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }

/* Title area */
.rad-title {
    font-family: 'DM Serif Display', serif;
    font-size: 2.6rem;
    color: #e8eaf0;
    letter-spacing: -0.5px;
    line-height: 1.1;
    margin-bottom: 0;
}
.rad-subtitle {
    font-family: 'DM Mono', monospace;
    font-size: 0.75rem;
    color: #4a90d9;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-top: 4px;
    margin-bottom: 32px;
}

/* Cards */
.card {
    background: #131929;
    border: 1px solid #1e2b42;
    border-radius: 12px;
    padding: 24px;
    margin-bottom: 16px;
}
.card-header {
    font-family: 'DM Mono', monospace;
    font-size: 0.68rem;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: #4a90d9;
    margin-bottom: 14px;
    display: flex;
    align-items: center;
    gap: 8px;
}

/* Upload zone */
.upload-zone {
    border: 1.5px dashed #2a3a55;
    border-radius: 10px;
    padding: 48px 32px;
    text-align: center;
    background: #0d1422;
    transition: border-color 0.2s;
}
.upload-zone:hover { border-color: #4a90d9; }

/* Report text */
.report-body {
    font-family: 'DM Sans', sans-serif;
    font-size: 0.92rem;
    line-height: 1.85;
    color: #c8cfe0;
}
.report-section-title {
    font-family: 'DM Serif Display', serif;
    font-size: 1.05rem;
    color: #e8eaf0;
    margin-top: 18px;
    margin-bottom: 6px;
    border-bottom: 1px solid #1e2b42;
    padding-bottom: 4px;
}
.finding-tag {
    display: inline-block;
    background: #1a2d4a;
    color: #4a90d9;
    border: 1px solid #2a4060;
    border-radius: 20px;
    padding: 3px 12px;
    font-size: 0.75rem;
    font-family: 'DM Mono', monospace;
    margin: 3px 3px 3px 0;
}
.finding-tag.abnormal {
    background: #2a1a1a;
    color: #e07070;
    border-color: #4a2a2a;
}
.finding-tag.normal {
    background: #0f2a1e;
    color: #4aaa80;
    border-color: #1a4030;
}

/* Metrics row */
.metric-box {
    background: #0f1828;
    border: 1px solid #1e2b42;
    border-radius: 8px;
    padding: 14px 18px;
    text-align: center;
}
.metric-val {
    font-family: 'DM Serif Display', serif;
    font-size: 1.6rem;
    color: #4a90d9;
}
.metric-label {
    font-family: 'DM Mono', monospace;
    font-size: 0.62rem;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    color: #5a6888;
    margin-top: 2px;
}

/* Status badge */
.status-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: #0f2a1e;
    color: #4aaa80;
    border: 1px solid #1a4030;
    border-radius: 20px;
    padding: 4px 14px;
    font-family: 'DM Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 1px;
}
.status-badge.warning {
    background: #2a220f;
    color: #d4a040;
    border-color: #3a3010;
}
.status-badge.critical {
    background: #2a0f0f;
    color: #e06060;
    border-color: #3a1010;
}

/* Buttons */
.stButton > button {
    background: #4a90d9 !important;
    color: #fff !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 500 !important;
    padding: 10px 28px !important;
    letter-spacing: 0.3px !important;
    transition: background 0.2s !important;
}
.stButton > button:hover {
    background: #3a7cc9 !important;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background: #0d1422;
    border: 1.5px dashed #2a3a55;
    border-radius: 10px;
}

/* Divider */
hr { border-color: #1e2b42; }

/* Overlay toggle */
.overlay-controls {
    background: #0d1422;
    border: 1px solid #1e2b42;
    border-radius: 8px;
    padding: 12px 16px;
}

/* Scrollbar */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #0b0f1a; }
::-webkit-scrollbar-thumb { background: #1e2b42; border-radius: 3px; }
</style>
""", unsafe_allow_html=True)


# ── Helpers ────────────────────────────────────────────────────────────────────

def pil_to_b64(img: Image.Image, fmt="PNG") -> str:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode()


def apply_gradcam_overlay(image: Image.Image, alpha: float = 0.45) -> Image.Image:
    """
    Placeholder GradCAM overlay.
    Replace the heatmap generation block with your real GradCAM output.
    """
    img_np = np.array(image.convert("RGB")).astype(np.float32)
    h, w = img_np.shape[:2]

    # ── REPLACE THIS BLOCK with your real heatmap (H×W float32, 0‒1) ──────────
    cx, cy = w * 0.42, h * 0.38
    yy, xx = np.mgrid[:h, :w]
    heatmap = np.exp(-((xx - cx)**2 / (w * 0.18)**2 + (yy - cy)**2 / (h * 0.14)**2))
    cx2, cy2 = w * 0.60, h * 0.55
    heatmap += 0.6 * np.exp(-((xx - cx2)**2 / (w * 0.10)**2 + (yy - cy2)**2 / (h * 0.09)**2))
    heatmap = np.clip(heatmap, 0, 1)
    # ──────────────────────────────────────────────────────────────────────────

    # Colormap: cold blue → warm red (BGRY-style)
    heat_rgb = np.zeros((h, w, 3), dtype=np.float32)
    heat_rgb[..., 0] = np.clip(heatmap * 2 - 0.5, 0, 1) * 255        # R
    heat_rgb[..., 1] = np.clip(1 - np.abs(heatmap - 0.5) * 2, 0, 1) * 180  # G
    heat_rgb[..., 2] = np.clip(1 - heatmap * 2, 0, 1) * 200           # B

    blended = (img_np * (1 - alpha) + heat_rgb * alpha).clip(0, 255).astype(np.uint8)
    return Image.fromarray(blended)


BASE_DIR = Path(__file__).resolve().parent
CHECKPOINT_PATH = BASE_DIR / "model_bundle" / "kaggle" / "working" / "outputs" / "best_model.pth"

@st.cache_resource(show_spinner=False)
def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

DEVICE = get_device()

@st.cache_resource(show_spinner=False)
def load_model():
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    model = RadiologyReportModel(
        vocab_size=tokenizer.vocab_size,
        embed_dim=512
    ).to(DEVICE)

    if not CHECKPOINT_PATH.exists():
        st.error(
            "Model checkpoint not found.\n\n"
            f"Expected: `{CHECKPOINT_PATH}`\n\n"
            "Put your trained `best_model.pth` there (or update `CHECKPOINT_PATH`)."
        )
        st.stop()

    checkpoint = torch.load(str(CHECKPOINT_PATH), map_location=DEVICE)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    return model, tokenizer


val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

def _clean_report(text: str) -> str:
    # Remove obvious junk tokens and normalize whitespace a bit
    text = text.replace("XXX", "").replace("\uFFFD", " ")
    text = " ".join(text.split())
    # Put back some structure if the model forgot newlines
    if "FINDINGS" in text and "IMPRESSION" in text:
        text = text.replace("FINDINGS", "FINDINGS:\n").replace("IMPRESSION", "\n\nIMPRESSION:\n")
    return text.strip()


def run_inference(
    model_bundle,
    image: Image.Image,
    *,
    max_new_tokens: int,
    beam_size: int,
) -> str:
    model, tokenizer = model_bundle

    img_tensor = val_transform(image.convert("RGB")).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        visual_features = model.encoder(img_tensor)

        prompt_ids = tokenizer.encode("FINDINGS:\n", add_special_tokens=False)

        # Hard limits from the trained model context window (wpe is length 128)
        budget = max(config.MAX_SEQ_LENGTH - len(prompt_ids), 1)
        max_new_tokens = int(max(1, min(max_new_tokens, budget)))
        beam_size = int(max(1, min(beam_size, 8)))

        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        eos_id = tokenizer.eos_token_id

        # Ban junk tokens if they exist
        banned_text = ["XXX", " xx", " <unk>"]
        banned_ids = set()
        for t in banned_text:
            banned_ids.update(tokenizer.encode(t, add_special_tokens=False))

        repetition_penalty = 1.25
        no_repeat_ngram_size = 4

        # beams: list of (tokens_list, score, ended)
        beams = [(prompt_ids[:], 0.0, False)]

        def apply_no_repeat_ngram(logits_row: torch.Tensor, tokens: list[int], n: int):
            if n <= 1 or len(tokens) < n - 1:
                return logits_row
            prefix = tuple(tokens[-(n - 1):])
            banned = set()
            for i in range(len(tokens) - n + 1):
                if tuple(tokens[i:i + n - 1]) == prefix:
                    banned.add(tokens[i + n - 1])
            if banned:
                logits_row[list(banned)] = -float("inf")
            return logits_row

        for _ in range(max_new_tokens):
            if all(ended for _, _, ended in beams):
                break

            # Batch beams for one forward call
            max_len = max(len(t) for t, _, _ in beams)
            input_ids = torch.full((len(beams), max_len), pad_id, dtype=torch.long, device=DEVICE)
            attention_mask = torch.zeros((len(beams), max_len), dtype=torch.long, device=DEVICE)
            for i, (tok, _, _) in enumerate(beams):
                input_ids[i, : len(tok)] = torch.tensor(tok, dtype=torch.long, device=DEVICE)
                attention_mask[i, : len(tok)] = 1

            vf = visual_features.expand(len(beams), -1, -1)
            logits, _ = model.generator(vf, input_ids, attention_mask=attention_mask)
            next_logits = logits[:, -1, :]  # (B, V)

            candidates = []
            for i, (tok, score, ended) in enumerate(beams):
                if ended:
                    candidates.append((tok, score, True))
                    continue

                row = next_logits[i].clone()

                # Ban junk ids
                if banned_ids:
                    row[list(banned_ids)] = -float("inf")

                # repetition penalty
                for tid in set(tok):
                    row[tid] /= repetition_penalty

                # no-repeat ngram
                row = apply_no_repeat_ngram(row, tok, no_repeat_ngram_size)

                logprobs = torch.log_softmax(row, dim=-1)
                topk = torch.topk(logprobs, k=min(beam_size * 4, logprobs.shape[-1]))

                for lp, tid in zip(topk.values.tolist(), topk.indices.tolist()):
                    new_tok = tok + [tid]
                    new_score = score + lp
                    candidates.append((new_tok, new_score, tid == eos_id))

            # Keep best beams (length-normalized a bit)
            def norm_score(item):
                t, s, _ = item
                # mild length normalization to avoid ultra-short beams
                return s / (len(t) ** 0.9)

            candidates.sort(key=norm_score, reverse=True)
            beams = candidates[:beam_size]

    best_tokens = beams[0][0]
    report = tokenizer.decode(best_tokens, skip_special_tokens=True)
    report = _clean_report(report)
    return report if report else "No findings generated."


def parse_findings(report_text: str):
    """Very lightweight finding extractor — swap with your NER if available."""
    normal_kw   = ["normal", "intact", "no acute", "no focal", "within normal limits", "not widened"]
    abnormal_kw = ["interstitial", "reticular", "consolidation", "effusion", "pneumothorax",
                   "prominence", "atypical", "disease", "fracture", "widened", "opacity"]
    tags = []
    lower = report_text.lower()
    for kw in abnormal_kw:
        if kw in lower:
            tags.append(("abnormal", kw.title()))
    for kw in normal_kw:
        if kw in lower:
            tags.append(("normal", kw.title()))
    return tags[:10]


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🫁 RadReport AI")
    st.markdown("---")
    st.markdown("### Model Settings")

    confidence_thresh = st.slider("Confidence threshold", 0.0, 1.0, 0.5, 0.05)
    # Trained GPT-2 positional embeddings are size 128 → can't generate more than that.
    max_tokens = st.slider("Max report tokens", 16, config.MAX_SEQ_LENGTH, 96, 8)
    beam_size = st.selectbox("Beam size", [1, 2, 4, 8], index=2)

    st.markdown("---")
    st.markdown("### Overlay Settings")
    overlay_alpha = st.slider("Heatmap opacity", 0.1, 0.9, 0.45, 0.05)
    show_overlay  = st.checkbox("Show attention overlay", value=True)

    st.markdown("---")
    st.markdown("### Dataset")
    st.markdown(
        "<span style='font-family:DM Mono,monospace;font-size:0.75rem;color:#5a6888'>"
        "Indiana University<br>Chest X-ray Collection<br>3,996 radiology reports<br>7,470 images"
        "</span>",
        unsafe_allow_html=True,
    )

# ── Main layout ────────────────────────────────────────────────────────────────
st.markdown('<p class="rad-title">Automated Radiology Reporting</p>', unsafe_allow_html=True)
st.markdown('<p class="rad-subtitle">⬡ Visual Grounding · IU Chest X-Ray · AI-Assisted Diagnosis</p>', unsafe_allow_html=True)

# Load model once
with st.spinner("Initialising model weights…"):
    model_bundle = load_model()

# ── Two-column layout ──────────────────────────────────────────────────────────
col_left, col_right = st.columns([1, 1], gap="large")

# ─────────────────────  LEFT: Upload + Image viewer  ──────────────────────────
with col_left:
    st.markdown('<div class="card-header">⬡ &nbsp; INPUT IMAGE</div>', unsafe_allow_html=True)

    uploaded = st.file_uploader(
        "Drop a chest X-ray (PNG / JPG)",
        type=["png", "jpg", "jpeg"],
        label_visibility="collapsed",
    )

    if uploaded:
        image = Image.open(uploaded).convert("RGB")

        # Compute overlay
        overlay_image = apply_gradcam_overlay(image, alpha=overlay_alpha) if show_overlay else None

        tab_orig, tab_overlay = st.tabs(["Original", "Attention Overlay"])
        with tab_orig:
            st.image(image, use_container_width=True)
        with tab_overlay:
            if show_overlay and overlay_image:
                st.image(overlay_image, use_container_width=True)
                st.caption("🔴 High attention   🟡 Moderate   🔵 Low — Replace with real GradCAM output")
            else:
                st.info("Enable 'Show attention overlay' in the sidebar.")

        # Quick image stats
        st.markdown("")
        m1, m2, m3 = st.columns(3)
        with m1:
            st.markdown(f'<div class="metric-box"><div class="metric-val">{image.width}</div><div class="metric-label">Width px</div></div>', unsafe_allow_html=True)
        with m2:
            st.markdown(f'<div class="metric-box"><div class="metric-val">{image.height}</div><div class="metric-label">Height px</div></div>', unsafe_allow_html=True)
        with m3:
            st.markdown(f'<div class="metric-box"><div class="metric-val">{uploaded.size // 1024}K</div><div class="metric-label">File size</div></div>', unsafe_allow_html=True)

    else:
        st.markdown(
            '<div class="upload-zone">'
            '<p style="font-size:2.5rem;margin:0">🩻</p>'
            '<p style="color:#4a6080;font-size:0.9rem;margin:8px 0 0 0">Upload a chest X-ray to begin</p>'
            '<p style="color:#2a3a55;font-size:0.75rem;font-family:DM Mono,monospace">PNG · JPG · JPEG</p>'
            '</div>',
            unsafe_allow_html=True,
        )

# ─────────────────────  RIGHT: Report  ────────────────────────────────────────
with col_right:
    st.markdown('<div class="card-header">⬡ &nbsp; GENERATED REPORT</div>', unsafe_allow_html=True)

    if uploaded:
        generate_btn = st.button("⚡  Generate Report", use_container_width=True)

        if generate_btn or st.session_state.get("report_ready"):

            if generate_btn:
                with st.spinner("Running inference…"):
                    report = run_inference(
                        model_bundle,
                        image,
                        max_new_tokens=max_tokens,
                        beam_size=beam_size,
                    )
                st.session_state["report_text"] = report
                st.session_state["report_ready"] = True

            report = st.session_state.get("report_text", "")

            # Status badge
            has_abnormal = any(w in report.lower() for w in ["atypical", "interstitial", "consolidation", "effusion"])
            if has_abnormal:
                badge = '<span class="status-badge warning">⚠ Findings Detected</span>'
            else:
                badge = '<span class="status-badge">✓ No Acute Process</span>'
            st.markdown(badge, unsafe_allow_html=True)
            st.markdown("")

            # Finding tags
            tags = parse_findings(report)
            tag_html = " ".join(
                f'<span class="finding-tag {cls}">{label}</span>'
                for cls, label in tags
            )
            st.markdown(tag_html, unsafe_allow_html=True)
            st.markdown("")

            # Report body
            sections = report.strip().split("\n\n")
            for section in sections:
                lines = section.strip().split("\n")
                if lines[0].isupper() or lines[0].endswith(":"):
                    st.markdown(f'<div class="report-section-title">{lines[0]}</div>', unsafe_allow_html=True)
                    body = "\n".join(lines[1:])
                else:
                    body = section
                st.markdown(f'<div class="report-body">{body}</div>', unsafe_allow_html=True)

            st.markdown("---")

            # Action row
            dl_col, copy_col = st.columns(2)
            with dl_col:
                st.download_button(
                    "⬇  Download Report (.txt)",
                    data=report,
                    file_name="radiology_report.txt",
                    mime="text/plain",
                    use_container_width=True,
                )
            with copy_col:
                st.button("📋  Copy to Clipboard", use_container_width=True,
                          help="Select all text in the report and copy manually.")

            # Confidence score (replace with real model confidence)
            st.markdown("")
            st.markdown(
                '<div class="metric-box" style="text-align:left;padding:16px 20px">'
                '<span style="font-family:DM Mono,monospace;font-size:0.65rem;letter-spacing:2px;'
                'text-transform:uppercase;color:#5a6888">Model Confidence</span><br>'
                '<span style="font-family:DM Serif Display,serif;font-size:1.4rem;color:#4a90d9">87.3%</span>'
                '<span style="font-size:0.75rem;color:#5a6888;margin-left:8px">— replace with real score</span>'
                '</div>',
                unsafe_allow_html=True,
            )

    else:
        st.markdown(
            '<div style="color:#2a3a55;font-family:DM Mono,monospace;font-size:0.8rem;'
            'padding:60px 0;text-align:center">Upload an image to generate a report</div>',
            unsafe_allow_html=True,
        )

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    '<div style="text-align:center;font-family:DM Mono,monospace;font-size:0.65rem;'
    'color:#2a3a55;letter-spacing:1.5px">RADREPORT AI · MAJOR PROJECT · IU CHEST X-RAY DATASET</div>',
    unsafe_allow_html=True,
)