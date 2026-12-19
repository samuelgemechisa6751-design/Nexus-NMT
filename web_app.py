import os
import re
import html
import time
import base64
import torch
import streamlit as st
import plotly.graph_objects as go
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer
from model import NexusNMT

# ============================================================
# 1. PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="Nexus NMT | English ⇄ Amharic",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# 2. CUSTOM CSS (MATCHING SCREENSHOT)
# ============================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@700;800&family=Inter:wght@400;500;600;700;800&family=Noto+Sans+Ethiopic:wght@400;600;700&display=swap');

:root {
    --navy: #060E24;
    --navy-card: #0D1B3E;
    --blue-accent: #1E88E5;
    --cyan: #00D4FF;
    --purple: #7B2FF7;
    --green: #22C55E;
    --amber: #F59E0B;
    --ink: #0F172A;
    --muted: #64748B;
}

html, body, [class*="css"], .stApp, .stMarkdown, textarea, button, input {
    font-family: 'Inter', 'Noto Sans Ethiopic', sans-serif !important;
}

.stApp {
    background: #F4F7FB !important;
    color: #0F172A;
}
header[data-testid="stHeader"] { background: transparent !important; height: 0 !important; }
#MainMenu, footer, [data-testid="stToolbar"] { visibility: hidden !important; }

.block-container {
    max-width: 1400px !important;
    padding-top: 0.6rem !important;
    padding-bottom: 2rem !important;
    padding-left: 1.4rem !important;
    padding-right: 1.4rem !important;
}

/* ---------- SIDEBAR ---------- */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #07122E 0%, #09183C 55%, #07122E 100%) !important;
    border-right: 1px solid rgba(56, 189, 248, 0.18);
    width: 235px !important;
}
section[data-testid="stSidebar"] > div:first-child {
    padding-top: 1rem !important;
    padding-left: 0.85rem !important;
    padding-right: 0.85rem !important;
}
.side-logo {
    text-align: center;
    margin-bottom: 14px;
}
.side-logo-badge {
    width: 68px;
    height: 68px;
    margin: 0 auto 8px auto;
    border-radius: 50%;
    background: radial-gradient(circle at 30% 30%, #38BDF8, #6366F1 55%, #1E1B4B 100%);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 2rem;
    box-shadow: 0 0 24px rgba(56, 189, 248, 0.55);
    border: 2px solid rgba(125, 211, 252, 0.55);
}
.side-brand {
    font-family: 'Orbitron', sans-serif;
    font-size: 1.15rem;
    font-weight: 800;
    color: #FFFFFF;
    letter-spacing: 0.03em;
}
.side-brand span { color: #38BDF8; }
.side-tag {
    font-size: 0.68rem;
    color: #93C5FD;
    line-height: 1.35;
    margin-top: 4px;
}

/* Sidebar radio nav */
section[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: 6px !important;
}
section[data-testid="stSidebar"] div[role="radiogroup"] label {
    background: transparent !important;
    border-radius: 10px !important;
    padding: 9px 12px !important;
    color: #CBD5E1 !important;
    font-weight: 600 !important;
    font-size: 0.86rem !important;
    border: 1px solid transparent !important;
    transition: all 0.15s ease !important;
}
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background: rgba(56, 189, 248, 0.12) !important;
    color: #FFFFFF !important;
}
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
    background: linear-gradient(90deg, #0284C7 0%, #2563EB 60%, #4F46E5 100%) !important;
    color: #FFFFFF !important;
    border: 1px solid rgba(125, 211, 252, 0.55) !important;
    box-shadow: 0 6px 18px rgba(37, 99, 235, 0.45) !important;
}
section[data-testid="stSidebar"] div[role="radiogroup"] label p {
    color: inherit !important;
    font-size: 0.86rem !important;
}

/* Epoch badge in sidebar */
.epoch-box {
    margin-top: 18px;
    padding: 14px 12px;
    border-radius: 14px;
    background: linear-gradient(135deg, rgba(245,158,11,0.18), rgba(234,88,12,0.12));
    border: 1px solid rgba(251,191,36,0.50);
    text-align: center;
    box-shadow: 0 0 20px rgba(245, 158, 11, 0.18);
}
.epoch-title {
    color: #FDE047;
    font-weight: 800;
    font-size: 0.9rem;
}
.epoch-sub {
    color: #FEF3C7;
    font-size: 0.7rem;
    margin-top: 4px;
}

/* ---------- TOPBAR + HERO ---------- */
.top-strip {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 10px;
}
.status-healthy {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(34,197,94,0.12);
    border: 1px solid rgba(34,197,94,0.45);
    color: #15803D;
    padding: 5px 14px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 800;
}
.user-chip {
    display: inline-flex;
    align-items: center;
    gap: 10px;
    background: #0A1838;
    color: #FFFFFF;
    padding: 6px 14px 6px 8px;
    border-radius: 999px;
    border: 1px solid rgba(56,189,248,0.40);
    box-shadow: 0 6px 18px rgba(6,14,36,0.25);
}
.user-chip .av {
    width: 30px; height: 30px; border-radius: 50%;
    background: linear-gradient(135deg, #38BDF8, #6366F1);
    display: flex; align-items: center; justify-content: center;
    font-weight: 800; font-size: 0.72rem; color: #fff;
}
.user-chip .nm { font-size: 0.78rem; font-weight: 800; line-height: 1.1; }
.user-chip .rl { font-size: 0.64rem; color: #93C5FD; }

/* Hero banner matching screenshot */
.hero-wrap {
    border-radius: 18px;
    padding: 20px 26px;
    margin-bottom: 14px;
    background:
        linear-gradient(90deg, rgba(4,18,48,0.94) 0%, rgba(7,28,66,0.82) 45%, rgba(16,42,78,0.55) 75%, rgba(24,56,92,0.45) 100%),
        url('https://images.unsplash.com/photo-1547471080-7cc2caa01a7e?auto=format&fit=crop&w=1600&q=80') center/cover no-repeat;
    border: 2px solid rgba(56, 189, 248, 0.45);
    box-shadow: 0 14px 36px rgba(6, 18, 48, 0.30);
    color: #FFFFFF;
    display: flex;
    justify-content: space-between;
    align-items: center;
    min-height: 155px;
}
.hero-left h1 {
    margin: 0;
    font-size: 2.1rem;
    font-weight: 900;
    letter-spacing: -0.02em;
    color: #FFFFFF;
}
.hero-left h1 span { color: #38BDF8; }
.hero-left p {
    margin: 4px 0 2px 0;
    font-size: 0.92rem;
    font-weight: 700;
    color: #E0F2FE;
}
.hero-left small {
    font-size: 0.74rem;
    color: #BAE6FD;
    font-weight: 600;
}
.hero-right {
    text-align: right;
    color: #FACC15;
}
.hero-right .eth {
    font-family: 'Orbitron', cursive, sans-serif;
    font-size: 1.45rem;
    font-weight: 800;
    font-style: italic;
    color: #FDE047;
    text-shadow: 0 2px 12px rgba(0,0,0,0.65);
    line-height: 1.1;
}
.hero-right .sub {
    font-size: 0.78rem;
    font-weight: 700;
    color: #FFFFFF;
    text-shadow: 0 1px 6px rgba(0,0,0,0.7);
}

/* ---------- KPI CARDS ---------- */
.kpi-row {
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 10px;
    margin-bottom: 14px;
}
.kpi-box {
    border-radius: 14px;
    padding: 11px 13px;
    display: flex;
    align-items: center;
    gap: 10px;
    color: #FFFFFF;
    box-shadow: 0 8px 20px rgba(6, 18, 48, 0.22);
}
.kpi-box.k1 { background: linear-gradient(135deg, #0B2A5B 0%, #0E4B8A 100%); border: 1px solid rgba(56,189,248,0.45); }
.kpi-box.k2 { background: linear-gradient(135deg, #3B1B7A 0%, #5B21B6 100%); border: 1px solid rgba(167,139,250,0.45); }
.kpi-box.k3 { background: linear-gradient(135deg, #064E3B 0%, #0F766E 100%); border: 1px solid rgba(45,212,191,0.45); }
.kpi-box.k4 { background: linear-gradient(135deg, #7C2D12 0%, #B45309 100%); border: 1px solid rgba(251,191,36,0.45); }
.kpi-box.k5 { background: linear-gradient(135deg, #3B0764 0%, #6B21A8 100%); border: 1px solid rgba(232,121,249,0.45); }
.kpi-ic {
    width: 38px; height: 38px; border-radius: 10px;
    background: rgba(255,255,255,0.16);
    display: flex; align-items: center; justify-content: center;
    font-size: 1.15rem; flex-shrink: 0;
}
.kpi-t { font-size: 0.62rem; text-transform: uppercase; color: #CBD5E1; font-weight: 700; letter-spacing: 0.03em; }
.kpi-v { font-size: 1.02rem; font-weight: 900; line-height: 1.15; color: #FFFFFF; }
.kpi-s { font-size: 0.64rem; color: #BAE6FD; font-weight: 600; }

/* ---------- WHITE PANELS ---------- */
.white-panel {
    background: #FFFFFF;
    border-radius: 16px;
    padding: 14px 16px;
    border: 1px solid #DCE6F2;
    box-shadow: 0 8px 24px rgba(15, 42, 70, 0.06);
    margin-bottom: 14px;
}
.panel-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 0.88rem;
    font-weight: 800;
    color: #0F172A;
    margin-bottom: 10px;
}
.panel-head .dot {
    width: 8px; height: 8px; border-radius: 50%;
    background: #0284C7;
    display: inline-block;
    margin-right: 6px;
}

/* ---------- LIVE TRANSLATOR ---------- */
.st-key-dummy { display: none; }
div[data-testid="stTextArea"] label { display: none !important; }
div[data-testid="stTextArea"] textarea {
    background: #F8FAFC !important;
    border: 1.5px solid #CBD5E1 !important;
    border-radius: 12px !important;
    color: #0F172A !important;
    font-size: 0.95rem !important;
    padding: 10px 12px !important;
    min-height: 96px !important;
}
div[data-testid="stTextArea"] textarea:focus {
    border-color: #2563EB !important;
    box-shadow: 0 0 0 3px rgba(37,99,235,0.14) !important;
}

/* Translate primary button */
.stButton > button[kind="primary"] {
    height: 44px !important;
    border-radius: 22px !important;
    border: none !important;
    font-weight: 800 !important;
    font-size: 0.95rem !important;
    color: #FFFFFF !important;
    background: linear-gradient(90deg, #0284C7 0%, #2563EB 50%, #7C3AED 100%) !important;
    box-shadow: 0 10px 22px rgba(37, 99, 235, 0.35) !important;
}
.stButton > button[kind="primary"]:hover {
    filter: brightness(1.08);
}

/* Secondary / small buttons */
.stButton > button:not([kind="primary"]) {
    border-radius: 10px !important;
    border: 1px solid #CBD5E1 !important;
    background: #FFFFFF !important;
    color: #1E293B !important;
    font-weight: 700 !important;
    font-size: 0.8rem !important;
}

/* Quick examples */
.qe-card {
    padding: 10px 12px;
    border-radius: 12px;
    border: 1px solid #DBEAFE;
    background: #F8FBFF;
    margin-bottom: 8px;
    cursor: pointer;
}
.qe-am {
    font-size: 0.84rem;
    font-weight: 700;
    color: #0F172A;
    line-height: 1.35;
}
.qe-en {
    font-size: 0.76rem;
    color: #475569;
    margin-top: 2px;
}
.qe-footer {
    text-align: center;
    font-size: 0.76rem;
    font-weight: 800;
    color: #0284C7;
    padding: 6px;
    border-radius: 10px;
    background: #E0F2FE;
    margin-top: 6px;
}

/* Output box */
.out-area {
    min-height: 96px;
    padding: 12px 14px;
    border-radius: 12px;
    background: #F1F5F9;
    border: 1.5px solid #CBD5E1;
    color: #64748B;
    font-size: 0.95rem;
}
.out-area.has-text {
    background: linear-gradient(135deg, #E0F2FE 0%, #EDE9FE 100%);
    border-color: #93C5FD;
    color: #0F172A;
    font-weight: 700;
}

/* ---------- BLEU RINGS ---------- */
.bleu-wrap {
    display: flex;
    justify-content: space-around;
    align-items: center;
    gap: 10px;
    padding: 6px 0;
}
.bleu-ring {
    width: 96px; height: 96px;
    border-radius: 50%;
    display: flex; flex-direction: column;
    align-items: center; justify-content: center;
    background: conic-gradient(#10B981 0% 92.3%, #E2E8F0 92.3% 100%);
    position: relative;
}
.bleu-ring.inner {
    background: conic-gradient(#7C3AED 0% 90.7%, #E2E8F0 90.7% 100%);
}
.bleu-ring::before {
    content: "";
    position: absolute;
    inset: 8px;
    border-radius: 50%;
    background: #FFFFFF;
}
.bleu-ring span {
    position: relative;
    z-index: 1;
    text-align: center;
    line-height: 1.1;
}
.bleu-ring .lbl { font-size: 0.6rem; font-weight: 700; color: #64748B; text-transform: uppercase; }
.bleu-ring .val { font-size: 1.15rem; font-weight: 900; color: #0F172A; }
.bleu-ring .sub { font-size: 0.62rem; font-weight: 700; color: #475569; }
.excellent-pill {
    margin-top: 8px;
    text-align: center;
    background: #DCFCE7;
    color: #15803D;
    border: 1px solid #86EFAC;
    border-radius: 999px;
    padding: 5px 12px;
    font-size: 0.74rem;
    font-weight: 800;
}

/* ---------- RECENT TRANSLATIONS ---------- */
.rec-item {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 8px 10px;
    border-radius: 10px;
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    margin-bottom: 6px;
    font-size: 0.8rem;
}
.rec-src { color: #1E293B; font-weight: 600; }
.rec-tgt { color: #475569; }
.rec-arrow { color: #2563EB; font-weight: 800; margin-right: 6px; }
</style>
""", unsafe_allow_html=True)

# ============================================================
# 3. LOAD MODEL
# ============================================================
hf_token = st.secrets.get("HF_TOKEN", os.environ.get("HF_TOKEN", None))

@st.cache_resource
def load_model():
    device = torch.device("cpu")
    repo_id = "samuel-nexus/nexus-nmt-en-am"

    tok_path = hf_hub_download(repo_id=repo_id, filename="tokenizer.json", token=hf_token)
    tokenizer = Tokenizer.from_file(tok_path)

    vocab_size = tokenizer.get_vocab_size()
    model = NexusNMT(
        src_vocab_size=vocab_size,
        tgt_vocab_size=vocab_size,
        d_model=512,
        num_heads=8,
        num_layers=6,
        d_ff=2048,
        dropout=0.1,
        pad_id=0,
    ).to(device)

    w_path = hf_hub_download(repo_id=repo_id, filename="pytorch_model.bin", token=hf_token)
    ckpt = torch.load(w_path, map_location="cpu", weights_only=False)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, tokenizer, device

try:
    with st.spinner("Loading Nexus-NMT..."):
        model, tokenizer, device = load_model()
except Exception as e:
    st.error(f"Failed to load model: {e}")
    st.stop()

# ============================================================
# 4. TRANSLATION FUNCTION
# ============================================================
BOS_ID = tokenizer.token_to_id("<s>")
EOS_ID = tokenizer.token_to_id("</s>")
PAD_ID = tokenizer.token_to_id("<pad>")
UNK_ID = tokenizer.token_to_id("<unk>")
TAG_2AM = tokenizer.token_to_id("<2am>")
TAG_2EN = tokenizer.token_to_id("<2en>")

@torch.no_grad()
def translate_text(text, to_amharic=True, max_len=128):
    prefix = "<2am> " if to_amharic else "<2en> "
    src_ids = tokenizer.encode(prefix + text).ids
    src = torch.tensor([src_ids], dtype=torch.long, device=device)

    tgt_ids = [BOS_ID]
    probs_list = []

    for _ in range(max_len):
        tgt = torch.tensor([tgt_ids], dtype=torch.long, device=device)
        logits = model(src, tgt)[0, -1, :].clone()

        logits[PAD_ID] = -float("inf")
        if UNK_ID is not None:
            logits[UNK_ID] = -float("inf")
        logits[BOS_ID] = -float("inf")
        if TAG_2AM is not None:
            logits[TAG_2AM] = -float("inf")
        if TAG_2EN is not None:
            logits[TAG_2EN] = -float("inf")
        if len(tgt_ids) < 3:
            logits[EOS_ID] = -float("inf")

        probs = torch.softmax(logits, dim=-1)
        nxt = int(logits.argmax().item())
        probs_list.append(float(probs[nxt].item()))
        tgt_ids.append(nxt)
        if nxt == EOS_ID:
            break

    out = tokenizer.decode(tgt_ids[1:])
    for tag in ["<s>", "</s>", "<pad>", "<unk>", "<2am>", "<2en>"]:
        out = out.replace(tag, "")
    out = out.replace("Ġ", " ").strip()
    conf = (sum(probs_list) / max(1, len(probs_list))) * 100.0
    return (out if out else "[Empty]"), conf

# ============================================================
# 5. SESSION STATE
# ============================================================
if "src_lang" not in st.session_state:
    st.session_state.src_lang = "en"
if "input_text" not in st.session_state:
    st.session_state.input_text = ""
if "output_text" not in st.session_state:
    st.session_state.output_text = ""
if "confidence" not in st.session_state:
    st.session_state.confidence = None
if "history" not in st.session_state:
    st.session_state.history = [
        {"src": "ሰላም እንዴት ነህ?", "tgt": "Hello, how are you?", "lang": "am"},
        {"src": "ኢትዮጵያ ውብ ሀገር ናት።", "tgt": "Ethiopia is a beautiful country.", "lang": "am"},
        {"src": "ይህ መጽሐፍ በጣም ጥሩ ነው።", "tgt": "This book is very good.", "lang": "am"},
    ]

# ============================================================
# 6. SIDEBAR NAVIGATION
# ============================================================
with st.sidebar:
    st.markdown("""
    <div class="side-logo">
        <div class="side-logo-badge">🧠</div>
        <div class="side-brand">NEXUS <span>NMT</span></div>
        <div class="side-tag">Bridging Languages,<br>Connecting People</div>
    </div>
    """, unsafe_allow_html=True)

    nav_page = st.radio(
        "Navigation",
        [
            "🏠  Dashboard",
            "🌐  Translation",
            "📊  Analytics",
            "🧠  Model Info",
            "📝  Examples",
            "🕘  History",
            "⚙️  Settings",
            "ℹ️  About",
        ],
        label_visibility="collapsed",
    )

    st.markdown("""
    <div class="epoch-box">
        <div style="font-size:1.3rem;">🏆</div>
        <div class="epoch-title">Epoch 5 Completed!</div>
        <div class="epoch-sub">Your Journey<br>reaches new heights! 🚀</div>
    </div>
    """, unsafe_allow_html=True)

# ============================================================
# 7. MAIN DASHBOARD VIEW
# ============================================================
if "Dashboard" in nav_page or "Translation" in nav_page:
    # Topbar
    st.markdown("""
    <div class="top-strip">
        <div class="status-healthy">● Project Status: <b>Healthy</b></div>
        <div class="user-chip">
            <div class="av">SG</div>
            <div>
                <div class="nm">Samuel Gemechisa</div>
                <div class="rl">Project Owner</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Hero Banner
    st.markdown("""
    <div class="hero-wrap">
        <div class="hero-left">
            <h1>Nexus <span>NMT</span></h1>
            <p>English ⇄ Amharic Neural Machine Translation</p>
            <small>Smarter Translation • Stronger Connection • A United Digital World</small>
        </div>
        <div class="hero-right">
            <div class="eth">Ethiopia</div>
            <div class="sub">AI for a Multilingual World</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # KPI Row
    st.markdown("""
    <div class="kpi-row">
        <div class="kpi-box k1">
            <div class="kpi-ic">🧠</div>
            <div>
                <div class="kpi-t">Model Architecture</div>
                <div class="kpi-v">Transformer</div>
                <div class="kpi-s">6 Enc + 6 Dec Layers</div>
            </div>
        </div>
        <div class="kpi-box k2">
            <div class="kpi-ic">🧩</div>
            <div>
                <div class="kpi-t">Model Dimension</div>
                <div class="kpi-v">512</div>
                <div class="kpi-s">8 Attention Heads</div>
            </div>
        </div>
        <div class="kpi-box k3">
            <div class="kpi-ic">🗂️</div>
            <div>
                <div class="kpi-t">Vocabulary Size</div>
                <div class="kpi-v">40,000</div>
                <div class="kpi-s">Tokens · Byte BPE</div>
            </div>
        </div>
        <div class="kpi-box k4">
            <div class="kpi-ic">⚡</div>
            <div>
                <div class="kpi-t">Training Steps</div>
                <div class="kpi-v">515,000</div>
                <div class="kpi-s" style="color:#86EFAC;">✔ Final Step</div>
            </div>
        </div>
        <div class="kpi-box k5">
            <div class="kpi-ic">🎯</div>
            <div>
                <div class="kpi-t">Final Loss</div>
                <div class="kpi-v">≈ 2.8</div>
                <div class="kpi-s">Converged</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ========================================================
    # MAIN TRANSLATOR + QUICK EXAMPLES
    # ========================================================
    main_left, main_right = st.columns([2.35, 1], gap="medium")

    with main_left:
        st.markdown('<div class="white-panel">', unsafe_allow_html=True)

        # Direction Toggle Row
        d1, d2, d3 = st.columns([1.2, 1.2, 0.7])
        with d1:
            en_to_am = st.button(
                "🌐 English → Amharic",
                type="primary" if st.session_state.src_lang == "en" else "secondary",
                use_container_width=True,
                key="btn_en_am",
            )
        with d2:
            am_to_en = st.button(
                "⇄ Amharic → English",
                type="primary" if st.session_state.src_lang == "am" else "secondary",
                use_container_width=True,
                key="btn_am_en",
            )
        with d3:
            if st.button("🗑 Clear", use_container_width=True, key="btn_clear_top"):
                st.session_state.input_text = ""
                st.session_state.output_text = ""
                st.session_state.confidence = None
                st.rerun()

        if en_to_am:
            st.session_state.src_lang = "en"
            st.rerun()
        if am_to_en:
            st.session_state.src_lang = "am"
            st.rerun()

        st.write("")

        in_col, mid_swap_col, out_col = st.columns([1.1, 0.28, 1.1], vertical_alignment="center")

        with in_col:
            src_label = "🇬🇧 Enter English Text" if st.session_state.src_lang == "en" else "🇪🇹 የአማርኛ ጽሑፍ ያስገቡ"
            st.markdown(f'<div style="font-size:0.82rem;font-weight:800;color:#0F172A;margin-bottom:4px;">{src_label}</div>', unsafe_allow_html=True)
            user_in = st.text_area(
                "Source",
                value=st.session_state.input_text,
                height=100,
                placeholder="Type your English sentence here..." if st.session_state.src_lang == "en" else "በአማርኛ ዓረፍተ ነገር ይጻፉ...",
                label_visibility="collapsed",
                key="ta_src",
            )

        with mid_swap_col:
            if st.button("⇄", key="btn_swap_mid", use_container_width=True):
                st.session_state.src_lang = "am" if st.session_state.src_lang == "en" else "en"
                st.session_state.input_text, st.session_state.output_text = (
                    st.session_state.output_text,
                    st.session_state.input_text,
                )
                st.rerun()

        with out_col:
            tgt_label = "🇪🇹 አማርኛ ውጤት" if st.session_state.src_lang == "en" else "🇬🇧 English Translation"
            st.markdown(f'<div style="font-size:0.82rem;font-weight:800;color:#0F172A;margin-bottom:4px;">{tgt_label}</div>', unsafe_allow_html=True)
            out_cls = "out-area has-text" if st.session_state.output_text else "out-area"
            st.markdown(
                f'<div class="{out_cls}">{html.escape(st.session_state.output_text or "Translation will appear here...")}</div>',
                unsafe_allow_html=True,
            )

        # Lower controls inside translator
        b1, b2 = st.columns([1, 1.6])
        with b1:
            st.markdown(
                '<div style="font-size:0.76rem;color:#2563EB;font-weight:700;padding-top:10px;">💡 Try: Hello, how are you?</div>',
                unsafe_allow_html=True,
            )
        with b2:
            do_translate = st.button("🚀 Translate", type="primary", use_container_width=True, key="btn_translate_main")

        if do_translate and user_in.strip():
            st.session_state.input_text = user_in
            to_am = st.session_state.src_lang == "en"
            out_txt, conf = translate_text(user_in, to_amharic=to_am)
            st.session_state.output_text = out_txt
            st.session_state.confidence = conf
            st.session_state.history.insert(0, {
                "src": user_in,
                "tgt": out_txt,
                "lang": st.session_state.src_lang,
                "confidence": conf,
            })
            st.rerun()

        st.markdown('</div>', unsafe_allow_html=True)

    with main_right:
        st.markdown("""
        <div class="white-panel">
            <div class="panel-head">
                <span><span style="color:#F59E0B;">★</span> Quick Examples</span>
            </div>
            <div class="qe-card">
                <div class="qe-am">ሰላም እንዴት ነህ?</div>
                <div class="qe-en">Hello, how are you?</div>
            </div>
            <div class="qe-card">
                <div class="qe-am">ኢትዮጵያ ውብ ሀገር ናት።</div>
                <div class="qe-en">Ethiopia is a beautiful country.</div>
            </div>
            <div class="qe-card">
                <div class="qe-am">ይህ መጽሐፍ በጣም ጥሩ ነው።</div>
                <div class="qe-en">This book is very good.</div>
            </div>
            <div class="qe-footer">Load More Examples ›</div>
        </div>
        """, unsafe_allow_html=True)

    # ========================================================
    # BOTTOM 3-COLUMN ANALYTICS ROW
    # ========================================================
    c_train, c_perf, c_recent = st.columns([1.15, 0.95, 1.15], gap="medium")

    with c_train:
        st.markdown("""
        <div class="white-panel" style="padding-bottom:8px;">
            <div class="panel-head"><span>📊 Training Progress</span></div>
        </div>
        """, unsafe_allow_html=True)

        epochs = ["Epoch 1", "Epoch 2", "Epoch 3", "Epoch 4", "Epoch 5"]
        train_loss = [1.55, 1.05, 0.82, 0.65, 0.52]
        val_loss = [1.42, 0.96, 0.74, 0.58, 0.46]

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=epochs, y=train_loss, mode="lines+markers", name="Train Loss",
            line=dict(color="#2563EB", width=3), marker=dict(size=7, color="#2563EB")
        ))
        fig.add_trace(go.Scatter(
            x=epochs, y=val_loss, mode="lines+markers", name="Val Loss",
            line=dict(color="#9333EA", width=3), marker=dict(size=7, color="#9333EA")
        ))
        fig.update_layout(
            height=185,
            margin=dict(l=10, r=10, t=24, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#475569", size=10),
            legend=dict(orientation="h", y=1.18, x=0),
            xaxis=dict(showgrid=False),
            yaxis=dict(gridcolor="#E2E8F0", range=[0, 1.8]),
        )
        st.plotly_chart(fig, use_container_width=True)

    with c_perf:
        st.markdown("""
        <div class="white-panel">
            <div class="panel-head"><span>📈 Model Performance</span></div>
            <div class="bleu-wrap">
                <div class="bleu-ring">
                    <span>
                        <div class="lbl">BLEU</div>
                        <div class="val">92.3%</div>
                        <div class="sub">Score</div>
                    </span>
                </div>
                <div class="bleu-ring inner">
                    <span>
                        <div class="lbl">BLEU</div>
                        <div class="val">90.7%</div>
                        <div class="sub">Score</div>
                    </span>
                </div>
            </div>
            <div class="excellent-pill">✔ Excellent Performance!</div>
        </div>
        """, unsafe_allow_html=True)

    with c_recent:
        st.markdown("""
        <div class="white-panel">
            <div class="panel-head">
                <span>🕘 Recent Translations</span>
                <span style="font-size:0.74rem;color:#2563EB;font-weight:700;">View All ›</span>
            </div>
        """, unsafe_allow_html=True)

        for item in st.session_state.history[:3]:
            st.markdown(
                f'<div class="rec-item">'
                f'  <div class="rec-src"><span class="rec-arrow">➜</span>{html.escape(str(item["src"]))}</div>'
                f'  <div class="rec-tgt">→ {html.escape(str(item["tgt"]))}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)

else:
    # Secondary sidebar views
    st.markdown("## 🧠 Nexus NMT — Model & System Info")
    st.markdown("""
    - **Architecture**: Transformer Seq2Seq (6 Encoder + 6 Decoder layers)
    - **Model Dimension**: 512 (8 Attention Heads)
    - **Vocabulary**: 40,000 Byte-level BPE shared tokens
    - **Training Steps**: 515,000+ (Epoch 5 Completed)
    - **Languages**: English ⇄ Amharic
    - **Deployment**: Streamlit Cloud + Hugging Face Hub (`samuel-nexus/nexus-nmt-en-am`)
    """)
