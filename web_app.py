import json
import math
import os
from pathlib iimport json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Nexus-NMT | AI Translation Platform",
    page_icon="🌐",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# CSS
# ============================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
#MainMenu, footer, header { visibility: hidden; }

.stApp { background: #eef5fc; }
.block-container {
    padding: 0.5rem 1.1rem 0.8rem 1.1rem !important;
    max-width: 1700px;
}

/* SIDEBAR */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #031b3d 0%, #042a5c 48%, #021938 100%) !important;
    min-width: 235px !important;
    max-width: 235px !important;
}
section[data-testid="stSidebar"] > div:first-child {
    padding: 0.7rem 0.6rem !important;
}
.side-brand {
    display: flex; align-items: center; gap: 10px;
    padding: 4px 2px 10px 2px;
    border-bottom: 1px solid rgba(255,255,255,0.1);
    margin-bottom: 8px;
}
.side-logo {
    width: 40px; height: 40px; border-radius: 11px;
    background: linear-gradient(135deg, #22d3ee, #2563eb);
    display: flex; align-items: center; justify-content: center;
    font-size: 22px; font-weight: 900; color: #fff;
}
.side-brand-text h3 { margin:0; font-size:16px; font-weight:900; color:#fff !important; }
.side-brand-text span { font-size:10px; color:#93c5fd !important; }

section[data-testid="stSidebar"] .stButton > button {
    width: 100%; text-align: left !important; justify-content: flex-start !important;
    background: transparent !important; border: none !important;
    color: #cbd5e1 !important; font-size: 12px !important; font-weight: 600 !important;
    padding: 7px 10px !important; border-radius: 9px !important;
    margin-bottom: 1px !important; box-shadow: none !important;
}
section[data-testid="stSidebar"] .stButton > button:hover {
    background: rgba(255,255,255,0.08) !important; color: #fff !important;
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background: linear-gradient(90deg, #2563eb, #1d4ed8) !important;
    color: #fff !important;
}

.sidebar-footer-card {
    margin-top: 14px; padding: 10px 6px; border-radius: 10px;
    background: rgba(15, 23, 42, 0.55);
    border: 1px solid rgba(56, 189, 248, 0.25);
    text-align: center; color: #bae6fd !important;
    font-size: 10px; font-weight: 700; line-height: 1.35;
}

/* TOP BAR */
.top-bar {
    display: flex; align-items: center; justify-content: space-between;
    margin-bottom: 6px;
}
.status-pill {
    display: inline-flex; align-items: center; gap: 5px;
    padding: 4px 10px; border-radius: 999px;
    background: #dcfce7; color: #166534 !important;
    font-weight: 800; font-size: 11px; border: 1px solid #86efac;
}
.owner-box {
    display: flex; align-items: center; gap: 7px;
    background: #f8fafc; color: #0f172a !important;
    padding: 3px 10px 3px 5px; border-radius: 999px;
    border: 1px solid #cbd5e1;
}
.owner-avatar {
    width: 24px; height: 24px; border-radius: 50%;
    background: #2563eb; display: flex; align-items: center; justify-content: center;
    font-size: 10px; font-weight: 800; color: #fff;
}
.owner-name { font-size: 11px; font-weight: 800; line-height: 1.1; }
.owner-role { font-size: 9px; color: #64748b !important; }

/* HERO BANNER */
.nexus-banner {
    position: relative; overflow: hidden;
    border-radius: 16px; padding: 16px 22px;
    background: linear-gradient(108deg, #e0f2fe 0%, #bfdbfe 32%, #38bdf8 68%, #0284c7 100%);
    border: 1px solid #93c5fd;
    box-shadow: 0 5px 16px rgba(37, 99, 235, 0.12);
    margin-bottom: 10px;
    min-height: 118px;
}
.nexus-banner h1 {
    font-size: 26px; font-weight: 900; color: #1d4ed8;
    margin: 0 0 3px 0;
}
.banner-sub1 { font-size: 13.5px; font-weight: 800; color: #0f172a; }
.banner-sub2 { font-size: 11.5px; font-weight: 600; color: #1e3a8a; margin-top: 1px; }
.banner-tagline {
    position: absolute; right: 240px; top: 48%;
    transform: translateY(-50%); text-align: right;
    font-size: 12px; font-weight: 800; font-style: italic;
    color: #ffffff; text-shadow: 0 2px 6px rgba(0,0,0,0.25);
    line-height: 1.3;
}
.banner-graphic {
    position: absolute; right: 16px; top: 0; bottom: 0;
    width: 210px; display: flex; align-items: center; justify-content: flex-end;
    opacity: 0.95;
}

/* 6 KPI CARDS — FORCED ONE ROW */
.kpi-row {
    display: grid;
    grid-template-columns: repeat(6, minmax(0, 1fr));
    gap: 8px;
    margin-bottom: 10px;
}
.kpi-card {
    background: #ffffff; border-radius: 12px;
    padding: 9px 8px; border: 1px solid #dbeafe;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    display: flex; align-items: center; gap: 8px;
    min-height: 58px;
}
.kpi-icon {
    width: 32px; height: 32px; border-radius: 9px;
    display: flex; align-items: center; justify-content: center;
    font-size: 15px; flex-shrink: 0;
}
.kpi-val { font-size: 15px; font-weight: 900; color: #0f172a; line-height: 1.1; }
.kpi-lbl { font-size: 9.5px; font-weight: 600; color: #64748b; white-space: nowrap; }

/* PANELS */
.panel-card {
    background: #ffffff; border-radius: 14px;
    padding: 11px 13px; border: 1px solid #dbeafe;
    box-shadow: 0 3px 10px rgba(15, 23, 42, 0.045);
    margin-bottom: 8px;
}
.panel-title {
    font-size: 13.5px; font-weight: 800; color: #0f172a;
    margin-bottom: 7px; display: flex; align-items: center; justify-content: space-between;
}
.panel-link { font-size: 11px; font-weight: 600; color: #2563eb; }
.box-label { font-weight: 800; font-size: 11.5px; color: #0f172a; margin-bottom: 3px; }

.output-box {
    min-height: 96px; border-radius: 11px;
    border: 1.5px solid #cbd5e1; padding: 10px;
    font-size: 12.5px; background: #f1f5f9; color: #0f172a;
    white-space: pre-wrap;
}
.stTextArea textarea {
    border-radius: 11px !important;
    border: 1.5px solid #cbd5e1 !important;
    background: #f8fafc !important;
    font-size: 12.5px !important;
    padding: 9px !important;
    min-height: 96px !important;
}
div.stButton > button {
    border-radius: 10px; font-weight: 700; font-size: 12px;
    padding: 7px 11px; border: 1px solid #cbd5e1;
    background: #f8fafc; color: #0f172a;
}
div.stButton > button[kind="primary"] {
    background: linear-gradient(90deg, #0284c7, #2563eb) !important;
    color: #fff !important; border: none !important;
}

/* METRIC TABS — PILL STYLE */
div[data-testid="stRadio"] > div {
    flex-direction: row !important; gap: 6px !important;
}
div[data-testid="stRadio"] label {
    background: #f1f5f9; border: 1px solid #cbd5e1;
    border-radius: 8px; padding: 2px 9px !important;
    font-size: 11px !important; font-weight: 700 !important;
}
div[data-testid="stRadio"] label[data-checked="true"] {
    background: #dbeafe !important; border-color: #60a5fa !important;
    color: #1d4ed8 !important;
}
div[data-testid="stRadio"] div[role="radiogroup"] > label > div:first-child {
    display: none !important;
}

/* ARCH */
.arch-box {
    display: flex; align-items: center; justify-content: space-around;
    gap: 6px; padding: 10px 5px; background: #f8fafc;
    border-radius: 11px; border: 1px solid #e2e8f0; text-align: center;
}
.arch-node {
    padding: 8px 10px; border-radius: 9px; font-size: 11px; font-weight: 800;
    background: #e0f2fe; color: #0369a1; border: 1px solid #7dd3fc;
}
.arch-core {
    padding: 10px 12px; border-radius: 9px; font-size: 11px; font-weight: 800;
    background: #1e293b; color: #fff;
}
.arch-badge {
    margin-top: 8px; padding: 6px 9px; border-radius: 9px;
    background: #ecfdf5; color: #047857; font-size: 10px; font-weight: 800;
    text-align: center; border: 1px solid #a7f3d0;
}

/* HISTORY */
.hist-row {
    display: flex; align-items: center; justify-content: space-between;
    padding: 5px 0; border-bottom: 1px solid #f1f5f9;
    font-size: 11.5px; color: #0f172a;
}
.hist-row:last-child { border-bottom: none; }
.hist-badge-en {
    background: #dbeafe; color: #1d4ed8;
    padding: 2px 6px; border-radius: 6px;
    font-size: 9.5px; font-weight: 800;
}
.hist-badge-am {
    background: #dcfce7; color: #166534;
    padding: 2px 6px; border-radius: 6px;
    font-size: 9.5px; font-weight: 800;
}
.hist-time { color: #64748b; font-size: 10px; white-space: nowrap; }
</style>
""", unsafe_allow_html=True)

# ============================================================
# OPTIONAL MODEL LOADING
# ============================================================
ROOT = Path(__file__).resolve().parent
TOKENIZER_PATH = ROOT / "data" / "tokenizer.json"
MODELS_DIR = ROOT / "models"

@st.cache_resource
def load_nmt_resources():
    try:
        import torch
        from tokenizers import Tokenizer
        from model import NexusNMT
        if not TOKENIZER_PATH.exists():
            return None
        tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
        ckpts = sorted(list(MODELS_DIR.glob("*.pt")) + list(MODELS_DIR.glob("*.pth")))
        if not ckpts:
            return None
        vocab_size = tokenizer.get_vocab_size()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = NexusNMT(
            src_vocab_size=vocab_size, tgt_vocab_size=vocab_size,
            d_model=512, num_heads=8, num_layers=6, d_ff=2048,
            dropout=0.1, pad_id=0,
        ).to(device)
        ckpt = torch.load(str(ckpts[0]), map_location=device)
        state = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
        model.load_state_dict(state)
        model.eval()
        return model, tokenizer, device
    except Exception:
        return None

RESOURCES = load_nmt_resources()

def translate_text(text, direction):
    if not text.strip():
        return "Please enter text to translate."
    if RESOURCES is not None:
        import torch
        model, tokenizer, device = RESOURCES
        try:
            src_ids = tokenizer.encode(text.strip()).ids
            if not src_ids:
                return "Unable to tokenize input."
            bos_id = tokenizer.token_to_id("<s>") or 1
            eos_id = tokenizer.token_to_id("</s>") or 2
            tgt = [bos_id]
            with torch.no_grad():
                src_t = torch.tensor([src_ids], dtype=torch.long, device=device)
                for _ in range(64):
                    tgt_t = torch.tensor([tgt], dtype=torch.long, device=device)
                    logits = model(src_t, tgt_t)
                    nxt = int(torch.argmax(logits[:, -1, :], dim=-1).item())
                    if nxt == eos_id:
                        break
                    tgt.append(nxt)
            return tokenizer.decode(tgt[1:], skip_special_tokens=True) or text.strip()
        except Exception as e:
            return f"Inference error: {e}"
    prefix = "EN → AM" if direction == "en-am" else "AM → EN"
    return f"[{prefix} preview] {text.strip()}"

# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown("""
    <div class="side-brand">
        <div class="side-logo">N</div>
        <div class="side-brand-text">
            <h3>Nexus-NMT</h3>
            <span>AI Translation Platform</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if "page" not in st.session_state:
        st.session_state.page = "Overview"

    nav_items = [
        ("🏠  Overview", "Overview"),
        ("⇄  Translation Studio", "Translation Studio"),
        ("📊  Model Analytics", "Model Analytics"),
        ("📈  Training Progress", "Training Progress"),
        ("🧠  Architecture", "Architecture"),
        ("⚖  Model Comparison", "Model Comparison"),
        ("🕘  History", "History"),
        ("⚙  Settings", "Settings"),
    ]
    for label, key in nav_items:
        if st.button(label, key=f"nav_{key}", use_container_width=True,
                     type="primary" if st.session_state.page == key else "secondary"):
            st.session_state.page = key
            st.rerun()

    st.markdown("""
    <div class="sidebar-footer-card">
        <div style="font-size:24px;line-height:1;">🛡️</div>
        <div style="margin-top:5px;">Bridging Languages<br>Empowering Ethiopia</div>
    </div>
    """, unsafe_allow_html=True)

# ============================================================
# TOP BAR
# ============================================================
status_label = "Model Status: Ready" if RESOURCES is not None else "Model Status: UI Preview"
st.markdown(f"""
<div class="top-bar">
    <div class="status-pill">✓ {status_label}</div>
    <div class="owner-box">
        <div class="owner-avatar">SG</div>
        <div>
            <div class="owner-name">Samuel Gemechisa</div>
            <div class="owner-role">Project Owner</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# ============================================================
# HERO BANNER with SVG brain + Ethiopian skyline
# ============================================================
st.markdown("""
<div class="nexus-banner">
    <h1>Nexus-NMT</h1>
    <div class="banner-sub1">English ⇄ Amharic Neural Machine Translation</div>
    <div class="banner-sub2">A custom Transformer, trained from scratch</div>
    <div class="banner-tagline">
        One Model.<br>
        Two Languages.<br>
        A Connected World.
    </div>
    <div class="banner-graphic">
        <svg viewBox="0 0 220 120" width="220" height="120" xmlns="http://www.w3.org/2000/svg">
            <!-- brain -->
            <g stroke="#ffffff" stroke-width="1.6" fill="none" opacity="0.9">
                <path d="M55 32 C35 32 26 48 32 64 C20 72 24 94 44 96 C50 106 72 106 78 96 C98 98 104 80 94 68 C104 56 96 38 80 36 C74 26 60 26 55 32 Z"/>
                <path d="M55 40 C48 48 50 58 58 62"/>
                <path d="M68 42 C76 48 74 58 66 64"/>
                <path d="M50 72 C58 78 68 78 76 72"/>
                <path d="M60 52 L60 84"/>
                <circle cx="42" cy="56" r="3"/>
                <circle cx="84" cy="54" r="3"/>
                <circle cx="50" cy="84" r="3"/>
                <circle cx="76" cy="84" r="3"/>
                <path d="M42 56 L60 52 M84 54 L60 52 M50 84 L60 62 M76 84 L60 62"/>
            </g>
            <!-- Ethiopian skyline -->
            <g fill="#0e4a6e" opacity="0.75">
                <path d="M120 112 L120 90 L132 74 L144 90 L144 112 Z"/>
                <rect x="150" y="86" width="18" height="26"/>
                <path d="M176 112 L176 58 L182 44 L188 58 L188 112 Z"/>
                <rect x="196" y="76" width="14" height="36"/>
                <rect x="112" y="100" width="108" height="12"/>
            </g>
        </svg>
    </div>
</div>
""", unsafe_allow_html=True)

# ============================================================
# 6 KPI CARDS (one row)
# ============================================================
st.markdown("""
<div class="kpi-row">
    <div class="kpi-card">
        <div class="kpi-icon" style="background:#e0f2fe;">🧊</div>
        <div><div class="kpi-val">105.6M</div><div class="kpi-lbl">Total Parameters</div></div>
    </div>
    <div class="kpi-card">
        <div class="kpi-icon" style="background:#dcfce7;">📚</div>
        <div><div class="kpi-val">5 / 5</div><div class="kpi-lbl">Training Epochs</div></div>
    </div>
    <div class="kpi-card">
        <div class="kpi-icon" style="background:#dbeafe;">🏆</div>
        <div><div class="kpi-val">19.43</div><div class="kpi-lbl">BLEU (AM → EN)</div></div>
    </div>
    <div class="kpi-card">
        <div class="kpi-icon" style="background:#f3e8ff;">🏆</div>
        <div><div class="kpi-val">10.29</div><div class="kpi-lbl">BLEU (EN → AM)</div></div>
    </div>
    <div class="kpi-card">
        <div class="kpi-icon" style="background:#dcfce7;">⚡</div>
        <div><div class="kpi-val">2.96</div><div class="kpi-lbl">Final Val. Loss</div></div>
    </div>
    <div class="kpi-card">
        <div class="kpi-icon" style="background:#ede9fe;">⏱️</div>
        <div><div class="kpi-val">8h+</div><div class="kpi-lbl">Training Time</div></div>
    </div>
</div>
""", unsafe_allow_html=True)

# ============================================================
# MAIN ROW: TRANSLATION STUDIO + MODEL PERFORMANCE
# ============================================================
col_studio, col_perf = st.columns([1.35, 1])

with col_studio:
    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.markdown('<div class="panel-title">⇄ Translation Studio <span class="panel-link">⚡ Quick Translate</span></div>', unsafe_allow_html=True)

    if "direction" not in st.session_state:
        st.session_state.direction = "en-am"
    if "translation" not in st.session_state:
        st.session_state.translation = "Translation will appear here..."

    d1, d2 = st.columns([1, 1])
    with d1:
        if st.button("🇬🇧  English → Amharic", use_container_width=True,
                     type="primary" if st.session_state.direction == "en-am" else "secondary",
                     key="dir_en_am"):
            st.session_state.direction = "en-am"
            st.rerun()
    with d2:
        if st.button("🇪🇹  Amharic → English", use_container_width=True,
                     type="primary" if st.session_state.direction == "am-en" else "secondary",
                     key="dir_am_en"):
            st.session_state.direction = "am-en"
            st.rerun()

    in_col, mid_col, out_col = st.columns([5, 0.75, 5])
    with in_col:
        in_label = "● English Text" if st.session_state.direction == "en-am" else "● Amharic Text"
        st.markdown(f'<div class="box-label">{in_label}</div>', unsafe_allow_html=True)
        input_text = st.text_area("", placeholder="Type your English sentence here..."
                                  if st.session_state.direction == "en-am"
                                  else "Type your Amharic sentence here...",
                                  max_chars=1000, height=96, key="studio_input",
                                  label_visibility="collapsed")
    with mid_col:
        st.markdown("<div style='height:18px;'></div>", unsafe_allow_html=True)
        if st.button("⇄", use_container_width=True, key="swap_btn"):
            st.session_state.direction = "am-en" if st.session_state.direction == "en-am" else "en-am"
            st.rerun()
    with out_col:
        out_label = "● Amharic Translation" if st.session_state.direction == "en-am" else "● English Translation"
        st.markdown(f'<div class="box-label">{out_label}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="output-box">{st.session_state.translation}</div>', unsafe_allow_html=True)

    b1, b2 = st.columns([5, 1])
    with b1:
        translate_clicked = st.button("✈  Translate", use_container_width=True, type="primary", key="translate_btn")
    with b2:
        clear_clicked = st.button("Clear", use_container_width=True, key="clear_btn")

    if clear_clicked:
        st.session_state.translation = "Translation will appear here..."
        st.rerun()
    if translate_clicked:
        st.session_state.translation = translate_text(input_text, st.session_state.direction)
        st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)

with col_perf:
    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.markdown('<div class="panel-title">📊 Model Performance <span class="panel-link">View Details →</span></div>', unsafe_allow_html=True)

    metric_tab = st.radio("", ["BLEU", "chrF", "chrF++"], horizontal=True,
                          label_visibility="collapsed", key="metric_tab")

    if metric_tab == "BLEU":
        nx, nl = [10.29, 19.43], [13.65, 19.52]
    elif metric_tab == "chrF":
        nx, nl = [28.15, 42.08], [36.41, 42.52]
    else:
        nx, nl = [27.35, 41.29], [34.23, 41.70]

    fig = go.Figure()
    fig.add_trace(go.Bar(name="Nexus-NMT", x=["EN → AM", "AM → EN"], y=nx, marker_color="#2563eb", text=nx, textposition="outside"))
    fig.add_trace(go.Bar(name="NLLB-600M", x=["EN → AM", "AM → EN"], y=nl, marker_color="#8b5cf6", text=nl, textposition="outside"))
    fig.update_layout(
        barmode="group", height=195, margin=dict(l=5, r=5, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(size=10, color="#334155"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        yaxis=dict(gridcolor="#e2e8f0", range=[0, max(nx + nl) * 1.18]),
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    st.markdown("</div>", unsafe_allow_html=True)

# ============================================================
# BOTTOM ROW: TRAINING + ARCHITECTURE + HISTORY
# ============================================================
col_train, col_arch, col_hist = st.columns([1.05, 1.15, 1.05])

with col_train:
    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.markdown('<div class="panel-title">📈 Training Progress <span class="panel-link">View Full Logs →</span></div>', unsafe_allow_html=True)
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=["Epoch 1", "Epoch 2", "Epoch 3", "Epoch 4", "Epoch 5"],
                              y=[4.6, 3.6, 3.3, 3.15, 3.05], mode="lines+markers",
                              name="Training Loss", line=dict(color="#2563eb", width=2.5)))
    fig2.add_trace(go.Scatter(x=["Epoch 1", "Epoch 2", "Epoch 3", "Epoch 4", "Epoch 5"],
                              y=[3.55, 3.25, 3.0, 2.96, 2.96], mode="lines+markers",
                              name="Validation Loss", line=dict(color="#10b981", width=2.5)))
    fig2.update_layout(
        height=155, margin=dict(l=5, r=5, t=8, b=8),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(size=9.5, color="#334155"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        yaxis=dict(gridcolor="#e2e8f0", range=[2.4, 5.0]),
    )
    st.plotly_chart(fig2, use_container_width=True, config={"displayModeBar": False})
    st.markdown("</div>", unsafe_allow_html=True)

with col_arch:
    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.markdown('<div class="panel-title">🧠 Transformer Architecture <span class="panel-link">Learn More →</span></div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="arch-box">
        <div class="arch-node">Encoder<br>(6 Layers)</div>
        <div class="arch-core">Nexus-NMT<br>Transformer<br>(44M Core)</div>
        <div class="arch-node">Decoder<br>(6 Layers)</div>
    </div>
    <div class="arch-badge">✓ From Scratch · ✓ 40K BPE · ✓ 2.9M Training Pairs</div>
    """, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

with col_hist:
    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.markdown('<div class="panel-title">🕘 Recent Translation History <span class="panel-link">View All →</span></div>', unsafe_allow_html=True)
    st.markdown("""
    <div>
        <div class="hist-row"><span><span class="hist-badge-en">EN → AM</span> &nbsp; Hello, how are you?</span><span class="hist-time">2m ago</span></div>
        <div class="hist-row"><span><span class="hist-badge-am">AM → EN</span> &nbsp; ሰላም ነህ? እንዴት ነህ?</span><span class="hist-time">3m ago</span></div>
        <div class="hist-row"><span><span class="hist-badge-en">EN → AM</span> &nbsp; This is a test sentence.</span><span class="hist-time">5m ago</span></div>
        <div class="hist-row"><span><span class="hist-badge-am">AM → EN</span> &nbsp; ኢትዮጵያ ውብ አገር ናት</span><span class="hist-time">7m ago</span></div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)mport Path

import pandas as pd
import streamlit as st

# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Nexus-NMT | AI Translation Platform",
    page_icon="🌐",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# GLOBAL CSS (MATCHES THE SECOND DASHBOARD SCREENSHOT)
# ============================================================

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}
#MainMenu, footer, header { visibility: hidden; }

.stApp {
    background: #eef5fc;
}

.block-container {
    padding: 0.7rem 1.4rem 1rem 1.4rem !important;
    max-width: 1700px;
}

/* ---------------- SIDEBAR ---------------- */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #031b3d 0%, #042a5c 48%, #021938 100%) !important;
    border-right: 1px solid rgba(255,255,255,0.08);
    min-width: 275px !important;
    max-width: 275px !important;
}
section[data-testid="stSidebar"] > div:first-child {
    padding: 0.9rem 0.75rem !important;
}

.side-brand {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 4px 4px 14px 4px;
    border-bottom: 1px solid rgba(255,255,255,0.1);
    margin-bottom: 12px;
}
.side-logo {
    width: 46px;
    height: 46px;
    border-radius: 12px;
    background: linear-gradient(135deg, #22d3ee, #2563eb);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 25px;
    font-weight: 900;
    color: #fff;
    box-shadow: 0 0 16px rgba(34, 211, 238, 0.45);
}
.side-brand-text h3 {
    margin: 0;
    font-size: 18px;
    font-weight: 900;
    color: #ffffff !important;
    line-height: 1.1;
}
.side-brand-text span {
    font-size: 11px;
    color: #93c5fd !important;
}

section[data-testid="stSidebar"] .stButton > button {
    width: 100%;
    text-align: left !important;
    justify-content: flex-start !important;
    background: transparent !important;
    border: none !important;
    color: #cbd5e1 !important;
    font-size: 13px !important;
    font-weight: 600 !important;
    padding: 9px 12px !important;
    border-radius: 10px !important;
    margin-bottom: 2px !important;
    box-shadow: none !important;
}
section[data-testid="stSidebar"] .stButton > button:hover {
    background: rgba(255,255,255,0.08) !important;
    color: #ffffff !important;
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background: linear-gradient(90deg, #2563eb, #1d4ed8) !important;
    color: #ffffff !important;
    box-shadow: 0 4px 12px rgba(37, 99, 235, 0.4) !important;
}

.sidebar-footer-card {
    margin-top: 18px;
    padding: 12px 8px;
    border-radius: 12px;
    background: rgba(15, 23, 42, 0.55);
    border: 1px solid rgba(56, 189, 248, 0.25);
    text-align: center;
    color: #bae6fd !important;
    font-size: 11px;
    font-weight: 700;
    line-height: 1.45;
}

/* ---------------- TOP BAR ---------------- */
.top-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 10px;
}
.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 5px 12px;
    border-radius: 999px;
    background: #dcfce7;
    color: #166534 !important;
    font-weight: 800;
    font-size: 12px;
    border: 1px solid #86efac;
}
.owner-box {
    display: flex;
    align-items: center;
    gap: 8px;
    background: #f8fafc;
    color: #0f172a !important;
    padding: 4px 12px 4px 6px;
    border-radius: 999px;
    border: 1px solid #cbd5e1;
}
.owner-avatar {
    width: 26px;
    height: 26px;
    border-radius: 50%;
    background: #2563eb;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 11px;
    font-weight: 800;
    color: #fff;
}
.owner-name {
    font-size: 12px;
    font-weight: 800;
    line-height: 1.1;
    color: #0f172a !important;
}
.owner-role {
    font-size: 10px;
    color: #64748b !important;
}

/* ---------------- HERO BANNER ---------------- */
.nexus-banner {
    position: relative;
    overflow: hidden;
    border-radius: 16px;
    padding: 18px 24px;
    background: linear-gradient(110deg, #dbeafe 0%, #bfdbfe 38%, #38bdf8 70%, #0284c7 100%);
    border: 1px solid #93c5fd;
    box-shadow: 0 6px 20px rgba(37, 99, 235, 0.14);
    margin-bottom: 14px;
    min-height: 140px;
}
.nexus-banner h1 {
    font-size: 30px;
    font-weight: 900;
    color: #1d4ed8;
    margin: 0 0 4px 0;
}
.banner-sub1 {
    font-size: 15px;
    font-weight: 800;
    color: #0f172a;
}
.banner-sub2 {
    font-size: 12px;
    font-weight: 600;
    color: #1e3a8a;
    margin-top: 2px;
}
.banner-tagline {
    position: absolute;
    right: 28px;
    top: 48%;
    transform: translateY(-50%);
    text-align: right;
    font-size: 13px;
    font-weight: 800;
    font-style: italic;
    color: #ffffff;
    text-shadow: 0 2px 6px rgba(0,0,0,0.28);
    line-height: 1.35;
}

/* ---------------- KPI CARDS ---------------- */
.kpi-row {
    display: grid;
    grid-template-columns: repeat(6, 1fr);
    gap: 10px;
    margin-bottom: 14px;
}
.kpi-card {
    background: #ffffff;
    border-radius: 14px;
    padding: 12px 10px;
    border: 1px solid #dbeafe;
    box-shadow: 0 3px 10px rgba(15, 23, 42, 0.04);
    display: flex;
    align-items: center;
    gap: 10px;
}
.kpi-icon {
    width: 36px;
    height: 36px;
    border-radius: 10px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 18px;
    background: #e0f2fe;
}
.kpi-val {
    font-size: 17px;
    font-weight: 900;
    color: #0f172a;
    line-height: 1.1;
}
.kpi-lbl {
    font-size: 10px;
    font-weight: 600;
    color: #64748b;
}

/* ---------------- PANELS ---------------- */
.panel-card {
    background: #ffffff;
    border-radius: 16px;
    padding: 14px 16px;
    border: 1px solid #dbeafe;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
    margin-bottom: 14px;
}
.panel-title {
    font-size: 15px;
    font-weight: 800;
    color: #0f172a;
    margin-bottom: 10px;
    display: flex;
    align-items: center;
    justify-content: space-between;
}
.panel-link {
    font-size: 12px;
    font-weight: 600;
    color: #2563eb;
}
.box-label {
    font-weight: 800;
    font-size: 13px;
    color: #0f172a;
    margin-bottom: 4px;
}
.output-box {
    min-height: 110px;
    border-radius: 12px;
    border: 1.5px solid #cbd5e1;
    padding: 12px;
    font-size: 14px;
    background: #f1f5f9;
    color: #0f172a;
    white-space: pre-wrap;
}

.stTextArea textarea {
    border-radius: 12px !important;
    border: 1.5px solid #cbd5e1 !important;
    background: #f8fafc !important;
    font-size: 14px !important;
    padding: 12px !important;
}

div.stButton > button {
    border-radius: 12px;
    font-weight: 700;
    font-size: 13px;
    padding: 9px 14px;
    border: 1px solid #cbd5e1;
    background: #f8fafc;
    color: #0f172a;
}
div.stButton > button[kind="primary"] {
    background: linear-gradient(90deg, #0284c7, #2563eb) !important;
    color: #ffffff !important;
    border: none !important;
    box-shadow: 0 4px 14px rgba(37, 99, 235, 0.3) !important;
}

.arch-box {
    display: flex;
    align-items: center;
    justify-content: space-around;
    gap: 8px;
    padding: 12px 6px;
    background: #f8fafc;
    border-radius: 12px;
    border: 1px solid #e2e8f0;
    text-align: center;
}
.arch-node {
    padding: 10px 12px;
    border-radius: 10px;
    font-size: 12px;
    font-weight: 800;
    background: #e0f2fe;
    color: #0369a1;
    border: 1px solid #7dd3fc;
}
.arch-core {
    padding: 12px 14px;
    border-radius: 10px;
    font-size: 12px;
    font-weight: 800;
    background: #1e293b;
    color: #ffffff;
}
.arch-badge {
    margin-top: 10px;
    padding: 7px 10px;
    border-radius: 10px;
    background: #ecfdf5;
    color: #047857;
    font-size: 11px;
    font-weight: 800;
    text-align: center;
    border: 1px solid #a7f3d0;
}

@media (max-width: 1200px) {
    .kpi-row { grid-template-columns: repeat(3, 1fr); }
    .banner-tagline { display: none; }
}
</style>
""",
    unsafe_allow_html=True,
)

# ============================================================
# OPTIONAL REAL MODEL LOADING (NexusNMT + tokenizer + checkpoint)
# ============================================================

ROOT = Path(__file__).resolve().parent
TOKENIZER_PATH = ROOT / "data" / "tokenizer.json"
MODELS_DIR = ROOT / "models"


@st.cache_resource
def load_nmt_resources():
    """Try loading model.py + checkpoint + tokenizer. Fallback to None if unavailable."""
    try:
        import torch
        from tokenizers import Tokenizer
        from model import NexusNMT

        if not TOKENIZER_PATH.exists():
            return None

        tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))

        ckpt_files = sorted(
            list(MODELS_DIR.glob("*.pt")) + list(MODELS_DIR.glob("*.pth"))
        )
        if not ckpt_files:
            return None

        vocab_size = tokenizer.get_vocab_size()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

        ckpt = torch.load(str(ckpt_files[0]), map_location=device)
        state = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
        model.load_state_dict(state)
        model.eval()

        return model, tokenizer, device
    except Exception:
        return None


RESOURCES = load_nmt_resources()


def translate_text(text, direction):
    """Use real model if loaded; otherwise clean fallback preview."""
    if not text.strip():
        return "Please enter text to translate."

    if RESOURCES is not None:
        import torch

        model, tokenizer, device = RESOURCES
        try:
            src_ids = tokenizer.encode(text.strip()).ids
            if not src_ids:
                return "Unable to tokenize input."

            max_len = 64
            bos_id = tokenizer.token_to_id("<s>") or 1
            eos_id = tokenizer.token_to_id("</s>") or 2

            tgt = [bos_id]
            with torch.no_grad():
                src_tensor = torch.tensor([src_ids], dtype=torch.long, device=device)
                for _ in range(max_len):
                    tgt_tensor = torch.tensor([tgt], dtype=torch.long, device=device)
                    logits = model(src_tensor, tgt_tensor)
                    next_id = int(torch.argmax(logits[:, -1, :], dim=-1).item())
                    if next_id == eos_id:
                        break
                    tgt.append(next_id)

            out_ids = tgt[1:]
            return tokenizer.decode(out_ids, skip_special_tokens=True) or text.strip()
        except Exception as exc:
            return f"Model loaded, but inference error: {exc}"

    # Demo fallback when checkpoint/torch isn't ready yet
    prefix = "EN → AM" if direction == "en-am" else "AM → EN"
    return f"[{prefix} preview] {text.strip()}"


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown(
        """
    <div class="side-brand">
        <div class="side-logo">N</div>
        <div class="side-brand-text">
            <h3>Nexus-NMT</h3>
            <span>AI Translation Platform</span>
        </div>
    </div>
    """,
        unsafe_allow_html=True,
    )

    if "page" not in st.session_state:
        st.session_state.page = "Overview"

    nav_items = [
        ("🏠  Overview", "Overview"),
        ("⇄  Translation Studio", "Translation Studio"),
        ("📊  Model Analytics", "Model Analytics"),
        ("📈  Training Progress", "Training Progress"),
        ("🧠  Architecture", "Architecture"),
        ("⚖  Model Comparison", "Model Comparison"),
        ("🕘  History", "History"),
        ("⚙  Settings", "Settings"),
    ]

    for label, key in nav_items:
        if st.button(
            label,
            key=f"nav_{key}",
            use_container_width=True,
            type="primary" if st.session_state.page == key else "secondary",
        ):
            st.session_state.page = key
            st.rerun()

    st.markdown(
        """
    <div class="sidebar-footer-card">
        <div style="font-size:28px;line-height:1;">🛡️</div>
        <div style="margin-top:6px;">Bridging Languages<br>Empowering Ethiopia</div>
    </div>
    """,
        unsafe_allow_html=True,
    )

# ============================================================
# MAIN HEADER
# ============================================================

status_label = "Model Status: Ready" if RESOURCES is not None else "Model Status: UI Preview"
st.markdown(
    f"""
<div class="top-bar">
    <div class="status-pill">✓ {status_label}</div>
    <div class="owner-box">
        <div class="owner-avatar">SG</div>
        <div>
            <div class="owner-name">Samuel Gemechisa</div>
            <div class="owner-role">Project Owner</div>
        </div>
    </div>
</div>
""",
    unsafe_allow_html=True,
)

# ============================================================
# HERO BANNER
# ============================================================

st.markdown(
    """
<div class="nexus-banner">
    <h1>Nexus-NMT</h1>
    <div class="banner-sub1">English ⇄ Amharic Neural Machine Translation</div>
    <div class="banner-sub2">A custom Transformer, trained from scratch</div>
    <div class="banner-tagline">
        One Model.<br>
        Two Languages.<br>
        A Connected World.
    </div>
</div>
""",
    unsafe_allow_html=True,
)

# ============================================================
# 6 KPI CARDS
# ============================================================

st.markdown(
    """
<div class="kpi-row">
    <div class="kpi-card">
        <div class="kpi-icon" style="background:#e0f2fe;">🧊</div>
        <div><div class="kpi-val">105.6M</div><div class="kpi-lbl">Total Parameters</div></div>
    </div>
    <div class="kpi-card">
        <div class="kpi-icon" style="background:#dcfce7;">📚</div>
        <div><div class="kpi-val">5 / 5</div><div class="kpi-lbl">Training Epochs</div></div>
    </div>
    <div class="kpi-card">
        <div class="kpi-icon" style="background:#dbeafe;">🏆</div>
        <div><div class="kpi-val">19.43</div><div class="kpi-lbl">BLEU (AM → EN)</div></div>
    </div>
    <div class="kpi-card">
        <div class="kpi-icon" style="background:#f3e8ff;">🏆</div>
        <div><div class="kpi-val">10.29</div><div class="kpi-lbl">BLEU (EN → AM)</div></div>
    </div>
    <div class="kpi-card">
        <div class="kpi-icon" style="background:#dcfce7;">⚡</div>
        <div><div class="kpi-val">2.96</div><div class="kpi-lbl">Final Val. Loss</div></div>
    </div>
    <div class="kpi-card">
        <div class="kpi-icon" style="background:#ede9fe;">⏱️</div>
        <div><div class="kpi-val">8h+</div><div class="kpi-lbl">Training Time</div></div>
    </div>
</div>
""",
    unsafe_allow_html=True,
)

# ============================================================
# MAIN ROW: TRANSLATION STUDIO + MODEL PERFORMANCE
# ============================================================

col_studio, col_perf = st.columns([1.38, 1])

with col_studio:
    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.markdown(
        '<div class="panel-title">⇄ Translation Studio <span class="panel-link">⚡ Quick Translate</span></div>',
        unsafe_allow_html=True,
    )

    if "direction" not in st.session_state:
        st.session_state.direction = "en-am"
    if "translation" not in st.session_state:
        st.session_state.translation = "Translation will appear here..."

    d1, d2 = st.columns([1, 1])
    with d1:
        if st.button(
            "🇬🇧  English → Amharic",
            use_container_width=True,
            type="primary" if st.session_state.direction == "en-am" else "secondary",
            key="dir_en_am",
        ):
            st.session_state.direction = "en-am"
            st.rerun()

    with d2:
        if st.button(
            "🇪🇹  Amharic → English",
            use_container_width=True,
            type="primary" if st.session_state.direction == "am-en" else "secondary",
            key="dir_am_en",
        ):
            st.session_state.direction = "am-en"
            st.rerun()

    in_col, mid_col, out_col = st.columns([5, 0.9, 5])

    with in_col:
        in_label = "🇬🇧 English Text" if st.session_state.direction == "en-am" else "🇪🇹 Amharic Text"
        st.markdown(f'<div class="box-label">{in_label}</div>', unsafe_allow_html=True)
        input_text = st.text_area(
            "",
            placeholder="Type your English sentence here..."
            if st.session_state.direction == "en-am"
            else "Type your Amharic sentence here...",
            max_chars=1000,
            height=115,
            key="studio_input",
            label_visibility="collapsed",
        )

    with mid_col:
        st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
        if st.button("⇄", use_container_width=True, key="swap_btn"):
            st.session_state.direction = (
                "am-en" if st.session_state.direction == "en-am" else "en-am"
            )
            st.rerun()
        if st.button("📋", use_container_width=True, key="copy_btn"):
            st.toast("Translation copied (preview).")

    with out_col:
        out_label = (
            "🇪🇹 Amharic Translation"
            if st.session_state.direction == "en-am"
            else "🇬🇧 English Translation"
        )
        st.markdown(f'<div class="box-label">{out_label}</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="output-box">{st.session_state.translation}</div>',
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:6px;'></div>", unsafe_allow_html=True)
    b1, b2 = st.columns([4, 1])
    with b1:
        translate_clicked = st.button(
            "✈  Translate", use_container_width=True, type="primary", key="translate_btn"
        )
    with b2:
        clear_clicked = st.button("Clear", use_container_width=True, key="clear_btn")

    if clear_clicked:
        st.session_state.translation = "Translation will appear here..."
        st.rerun()

    if translate_clicked:
        st.session_state.translation = translate_text(
            input_text, st.session_state.direction
        )
        st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)

with col_perf:
    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.markdown(
        '<div class="panel-title">📊 Model Performance <span class="panel-link">View Details →</span></div>',
        unsafe_allow_html=True,
    )

    metric_tab = st.radio(
        "",
        ["BLEU", "chrF", "chrF++"],
        horizontal=True,
        label_visibility="collapsed",
        key="metric_tab",
    )

    if metric_tab == "BLEU":
        perf_df = pd.DataFrame(
            {"Nexus-NMT": [10.29, 19.43], "NLLB-600M": [13.65, 19.52]},
            index=["EN → AM", "AM → EN"],
        )
    elif metric_tab == "chrF":
        perf_df = pd.DataFrame(
            {"Nexus-NMT": [28.15, 42.08], "NLLB-600M": [36.41, 42.52]},
            index=["EN → AM", "AM → EN"],
        )
    else:
        perf_df = pd.DataFrame(
            {"Nexus-NMT": [27.35, 41.29], "NLLB-600M": [34.23, 41.70]},
            index=["EN → AM", "AM → EN"],
        )

    st.bar_chart(perf_df, height=225, color=["#2563eb", "#8b5cf6"])
    st.markdown("</div>", unsafe_allow_html=True)

# ============================================================
# BOTTOM ROW: TRAINING + ARCHITECTURE + HISTORY
# ============================================================

col_train, col_arch, col_hist = st.columns([1.05, 1.15, 1.05])

with col_train:
    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.markdown(
        '<div class="panel-title">📈 Training Progress <span class="panel-link">View Full Logs →</span></div>',
        unsafe_allow_html=True,
    )

    train_df = pd.DataFrame(
        {
            "Training Loss": [4.6, 3.6, 3.3, 3.15, 3.05],
            "Validation Loss": [3.55, 3.25, 3.0, 2.96, 2.96],
        },
        index=["Epoch 1", "Epoch 2", "Epoch 3", "Epoch 4", "Epoch 5"],
    )
    st.line_chart(train_df, height=175, color=["#2563eb", "#10b981"])
    st.markdown("</div>", unsafe_allow_html=True)

with col_arch:
    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.markdown(
        '<div class="panel-title">🧠 Transformer Architecture <span class="panel-link">Learn More →</span></div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
    <div class="arch-box">
        <div class="arch-node">Encoder<br>(6 Layers)</div>
        <div class="arch-core">Nexus-NMT<br>Transformer<br>(44M Core)</div>
        <div class="arch-node">Decoder<br>(6 Layers)</div>
    </div>
    <div class="arch-badge">✓ From Scratch · ✓ 40K BPE · ✓ 2.9M Training Pairs</div>
    """,
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

with col_hist:
    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.markdown(
        '<div class="panel-title">🕘 Recent Translation History <span class="panel-link">View All →</span></div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
    <div style="font-size:13px;line-height:2.0;color:#0f172a;">
        <div><span style="background:#dbeafe;color:#1d4ed8;padding:2px 6px;border-radius:6px;font-size:10px;font-weight:800;">EN → AM</span> &nbsp; Hello, how are you? <span style="float:right;color:#64748b;font-size:11px;">2m ago</span></div>
        <div><span style="background:#dcfce7;color:#166534;padding:2px 6px;border-radius:6px;font-size:10px;font-weight:800;">AM → EN</span> &nbsp; ሰላም ነህ? እንዴት ነህ? <span style="float:right;color:#64748b;font-size:11px;">3m ago</span></div>
        <div><span style="background:#dbeafe;color:#1d4ed8;padding:2px 6px;border-radius:6px;font-size:10px;font-weight:800;">EN → AM</span> &nbsp; This is a test sentence. <span style="float:right;color:#64748b;font-size:11px;">5m ago</span></div>
        <div><span style="background:#dcfce7;color:#166534;padding:2px 6px;border-radius:6px;font-size:10px;font-weight:800;">AM → EN</span> &nbsp; ኢትዮጵያ ውብ አገር ናት <span style="float:right;color:#64748b;font-size:11px;">7m ago</span></div>
    </div>
    """,
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)
