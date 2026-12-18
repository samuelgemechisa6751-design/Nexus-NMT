import os
import html
import time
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
    page_title="NEXUS NMT | English ⇄ Amharic",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ============================================================
# 2. CLEAN DARK NEON CSS
# ============================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@700;800&family=Inter:wght@400;500;600;700;800&family=Noto+Sans+Ethiopic:wght@400;600;700&display=swap');

:root {
    --border: rgba(0, 180, 255, 0.22);
    --cyan: #00D4FF;
    --purple: #8B5CF6;
    --green: #22C55E;
    --yellow: #FACC15;
    --ink: #E6F1FF;
    --muted: #7CA0C8;
}

html, body, [class*="css"], .stApp, .stMarkdown, textarea, button, input {
    font-family: 'Inter', 'Noto Sans Ethiopic', sans-serif !important;
}
.stApp {
    background:
        radial-gradient(1100px 550px at 50% -10%, rgba(37, 99, 235, 0.20), transparent 60%),
        radial-gradient(700px 450px at 10% 20%, rgba(0, 212, 255, 0.08), transparent 60%),
        radial-gradient(700px 450px at 90% 20%, rgba(139, 92, 246, 0.10), transparent 60%),
        #050B1A !important;
    color: var(--ink);
}
header[data-testid="stHeader"] { background: transparent !important; }
#MainMenu, footer, [data-testid="stToolbar"] { visibility: hidden; }
.block-container { max-width: 1450px; padding-top: 1.2rem; padding-bottom: 1.5rem; }

/* Topbar */
.topbar {
    display: flex; justify-content: space-between; align-items: center;
    padding: 10px 18px; border-radius: 14px; margin-bottom: 14px;
    background: linear-gradient(90deg, rgba(6,20,44,0.95), rgba(10,28,62,0.92));
    border: 1px solid var(--border);
}
.status-pill {
    display: inline-flex; align-items: center; gap: 8px;
    background: rgba(34,197,94,0.12); border: 1px solid rgba(34,197,94,0.45);
    color: #86EFAC; padding: 5px 14px; border-radius: 999px;
    font-size: 0.8rem; font-weight: 700;
}
.user-box { display: flex; align-items: center; gap: 10px; font-size: 0.85rem; color: #DBEAFE; font-weight: 600; }
.user-avatar {
    width: 34px; height: 34px; border-radius: 50%;
    background: linear-gradient(135deg, #38BDF8, #6366F1);
    display: flex; align-items: center; justify-content: center;
    font-weight: 800; color: #fff; font-size: 0.8rem;
}

/* Hero */
.hero-banner {
    border-radius: 18px; padding: 22px 26px; margin-bottom: 16px;
    background: linear-gradient(90deg, rgba(4,12,30,0.96) 0%, rgba(7,22,52,0.88) 55%, rgba(16,24,58,0.82) 100%);
    border: 1px solid rgba(0,212,255,0.32);
    box-shadow: 0 0 35px rgba(0,180,255,0.14);
}
.hero-title { font-family: 'Orbitron', sans-serif; font-size: 2.2rem; font-weight: 800; margin: 0; color: #fff; }
.hero-title span { color: #38BDF8; }
.hero-sub { font-size: 0.96rem; font-weight: 600; color: #E2F2FF; margin-top: 5px; }
.hero-tags { font-size: 0.8rem; color: #93C5FD; margin-top: 5px; }
.hero-right { text-align: right; color: #FACC15; font-family: 'Orbitron', sans-serif; font-weight: 800; font-size: 1.05rem; }
.hero-right small { display: block; color: #E0F2FE; font-family: 'Inter', sans-serif; font-size: 0.78rem; font-weight: 600; }

/* KPI */
.kpi-grid { display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; margin-bottom: 16px; }
.kpi-card {
    background: linear-gradient(180deg, rgba(11,28,60,0.95), rgba(7,18,42,0.95));
    border: 1px solid var(--border); border-radius: 14px; padding: 12px 14px;
    display: flex; align-items: center; gap: 10px;
}
.kpi-icon {
    width: 42px; height: 42px; border-radius: 12px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.25rem; background: rgba(0,212,255,0.12);
    border: 1px solid rgba(0,212,255,0.35);
}
.kpi-label { font-size: 0.68rem; text-transform: uppercase; color: var(--muted); font-weight: 700; }
.kpi-val { font-size: 1.1rem; font-weight: 800; color: #fff; }
.kpi-sub { font-size: 0.7rem; color: #7DD3FC; }

/* Dark Cards */
.dark-card {
    background: linear-gradient(180deg, rgba(10,24,52,0.95), rgba(6,16,38,0.96));
    border: 1px solid var(--border); border-radius: 16px; padding: 16px; margin-bottom: 14px;
}
.card-title {
    font-size: 0.92rem; font-weight: 800; color: #E0F2FE;
    display: flex; align-items: center; gap: 8px; margin-bottom: 10px;
}
.card-title .dot { width: 8px; height: 8px; border-radius: 50%; background: #00D4FF; box-shadow: 0 0 10px #00D4FF; }

/* Performance bars */
.perf-row { margin-bottom: 12px; }
.perf-top { display: flex; justify-content: space-between; font-size: 0.8rem; font-weight: 700; color: #DBEAFE; margin-bottom: 4px; }
.perf-score { font-size: 1.2rem; font-weight: 800; color: #fff; }
.perf-bar-track { height: 9px; border-radius: 999px; background: rgba(255,255,255,0.08); overflow: hidden; }
.perf-bar-fill { height: 100%; border-radius: 999px; }

/* Textarea */
.stTextArea label { display: none; }
div[data-testid="stTextArea"] textarea {
    background: #07132B !important;
    border: 1.5px solid rgba(56, 189, 248, 0.55) !important;
    border-radius: 12px !important;
    color: #F8FAFC !important;
    font-size: 1rem !important;
    padding: 12px !important;
    box-shadow: inset 0 0 12px rgba(0, 180, 255, 0.08) !important;
}
div[data-testid="stTextArea"] textarea:focus {
    border-color: #00D4FF !important;
    box-shadow: 0 0 14px rgba(0, 212, 255, 0.28) !important;
}

/* FROM / TO selectboxes */
div[data-testid="stSelectbox"] label {
    color: #7CA0C8 !important;
    font-size: 0.72rem !important;
    font-weight: 800 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.06em !important;
    margin-bottom: 4px !important;
}
div[data-testid="stSelectbox"] > div > div {
    background: #07132B !important;
    border: 1.5px solid rgba(56, 189, 248, 0.50) !important;
    border-radius: 12px !important;
    color: #F8FAFC !important;
    font-weight: 700 !important;
    font-size: 0.92rem !important;
    box-shadow: 0 0 14px rgba(0, 180, 255, 0.12) !important;
}
div[data-testid="stSelectbox"] svg {
    fill: #38BDF8 !important;
}

/* Primary buttons */
.stButton > button[kind="primary"] {
    height: 46px; border-radius: 23px !important; border: none !important;
    font-weight: 900; color: #021026 !important;
    background: linear-gradient(90deg, #00D4FF 0%, #3B82F6 52%, #8B5CF6 100%) !important;
    box-shadow: 0 0 24px rgba(0,212,255,0.48) !important;
}

/* History rows */
.tr-row {
    display: grid; grid-template-columns: 1fr 1.15fr; gap: 10px;
    padding: 10px 14px; border-radius: 10px; margin-bottom: 6px;
    background: rgba(15, 35, 75, 0.55);
    border: 1px solid rgba(0,212,255,0.14);
    font-size: 0.88rem;
}
.tr-src { color: #93C5FD; }
.tr-tgt { color: #F8FAFC; font-weight: 600; }
.tr-check { color: #22C55E; font-weight: 800; margin-right: 6px; }

/* Reuse / Return buttons (cyan glass) */
div[class*="st-key-reuse_hist_"] button {
    background: rgba(0, 180, 255, 0.16) !important;
    border: 1.5px solid rgba(56, 189, 248, 0.60) !important;
    color: #E0F2FE !important;
    border-radius: 8px !important;
    height: 34px !important; min-height: 34px !important;
    padding: 0 !important; font-size: 0.92rem !important;
    font-weight: 900 !important;
    box-shadow: 0 0 10px rgba(0, 212, 255, 0.20) !important;
    transition: all 0.15s ease !important;
}
div[class*="st-key-reuse_hist_"] button:hover {
    background: rgba(0, 212, 255, 0.34) !important;
    border-color: #38BDF8 !important;
    color: #FFFFFF !important;
    box-shadow: 0 0 14px rgba(0, 212, 255, 0.45) !important;
}

/* Small Clear all history sign/button */
.st-key-clear_all_hist button {
    width: auto !important;
    height: 30px !important;
    min-height: 30px !important;
    padding: 0 14px !important;
    background: rgba(185, 28, 28, 0.18) !important;
    border: 1px solid rgba(248, 113, 113, 0.50) !important;
    color: #FECACA !important;
    border-radius: 999px !important;
    font-size: 0.76rem !important;
    font-weight: 700 !important;
    box-shadow: 0 0 10px rgba(239, 68, 68, 0.16) !important;
}
.st-key-clear_all_hist button:hover {
    background: rgba(220, 38, 34, 0.34) !important;
    border-color: #F87171 !important;
    color: #FFFFFF !important;
}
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
    with st.spinner("Loading Nexus-NMT Epoch 5..."):
        model, tokenizer, device = load_model()
except Exception as e:
    st.error(f"Failed to load model: {e}")
    st.stop()

# ============================================================
# 4. TRANSLATION + CONFIDENCE
# ============================================================
BOS_ID = tokenizer.token_to_id("<s>")
EOS_ID = tokenizer.token_to_id("</s>")
PAD_ID = tokenizer.token_to_id("<pad>")
UNK_ID = tokenizer.token_to_id("<unk>")
TAG_2AM = tokenizer.token_to_id("<2am>")
TAG_2EN = tokenizer.token_to_id("<2en>")

@torch.no_grad()
def translate_with_confidence(text, to_amharic=True, max_len=128):
    t0 = time.time()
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
    return (out if out else "[Empty]"), conf, time.time() - t0

# ============================================================
# 5. STATE + NORMALIZATION
# ============================================================
if "src_lang" not in st.session_state:
    st.session_state.src_lang = "en"
if "from_sel" not in st.session_state:
    st.session_state.from_sel = "🇬🇧 English"
if "to_sel" not in st.session_state:
    st.session_state.to_sel = "🇪🇹 Amharic"
if "input_box" not in st.session_state:
    st.session_state.input_box = "Hello, how are you?"
if "output_text" not in st.session_state:
    st.session_state.output_text = ""
if "confidence" not in st.session_state:
    st.session_state.confidence = None
if "history" not in st.session_state:
    st.session_state.history = []

# Normalize history safely
_normalized = []
for _item in st.session_state.history:
    if isinstance(_item, dict):
        _normalized.append({
            "src": str(_item.get("src", "")),
            "tgt": str(_item.get("tgt", "")),
            "lang": _item.get("lang", "en"),
            "confidence": _item.get("confidence"),
        })
    elif isinstance(_item, (tuple, list)) and len(_item) >= 2:
        _normalized.append({
            "src": str(_item[0]),
            "tgt": str(_item[1]),
            "lang": "en",
            "confidence": None,
        })
st.session_state.history = _normalized

def _apply_language_change(new_src_lang):
    if new_src_lang != st.session_state.src_lang:
        prev_in = st.session_state.get("input_box", "")
        prev_out = st.session_state.get("output_text", "")

        st.session_state.src_lang = new_src_lang

        if new_src_lang == "am":
            st.session_state.input_box = prev_out if prev_out else "ሰላም እንዴት ነህ?"
            st.session_state.output_text = prev_in
        else:
            st.session_state.input_box = prev_out if prev_out else "Hello, how are you?"
            st.session_state.output_text = prev_in

        st.session_state.confidence = None

def on_from_change():
    val = st.session_state.from_sel
    if "English" in val:
        st.session_state.to_sel = "🇪🇹 Amharic"
        _apply_language_change("en")
    else:
        st.session_state.to_sel = "🇬🇧 English"
        _apply_language_change("am")

def on_to_change():
    val = st.session_state.to_sel
    if "Amharic" in val:
        st.session_state.from_sel = "🇬🇧 English"
        _apply_language_change("en")
    else:
        st.session_state.from_sel = "🇪🇹 Amharic"
        _apply_language_change("am")

def reuse_history(idx):
    if 0 <= idx < len(st.session_state.history):
        item = st.session_state.history[idx]
        lang = item.get("lang", "en")
        st.session_state.src_lang = lang
        if lang == "en":
            st.session_state.from_sel = "🇬🇧 English"
            st.session_state.to_sel = "🇪🇹 Amharic"
        else:
            st.session_state.from_sel = "🇪🇹 Amharic"
            st.session_state.to_sel = "🇬🇧 English"
        st.session_state.input_box = item["src"]
        st.session_state.output_text = item["tgt"]
        st.session_state.confidence = item.get("confidence")

def clear_history():
    st.session_state.history = []

# ============================================================
# 6. TOPBAR + HERO
# ============================================================
st.markdown("""
<div class="topbar">
    <div class="status-pill">✅ Project Status: Healthy &amp; Deployed</div>
    <div class="user-box">
        <div class="user-avatar">SG</div>
        <div>Samuel Gemechisa<br><span style="font-size:0.7rem;color:#7CA0C8;">Project Owner</span></div>
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero-banner">
    <div style="display:flex;justify-content:space-between;align-items:center;">
        <div>
            <div class="hero-title">NEXUS <span>NMT</span></div>
            <div class="hero-sub">English ↔ Amharic Neural Machine Translation</div>
            <div class="hero-tags">Smarter Translation • Stronger Connection • A United Digital World</div>
        </div>
        <div class="hero-right">
            🌍 Ethiopia
            <small>AI for a Multilingual World</small>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# ============================================================
# 7. KPI ROW
# ============================================================
st.markdown("""
<div class="kpi-grid">
    <div class="kpi-card">
        <div class="kpi-icon">🧠</div>
        <div>
            <div class="kpi-label">Model Architecture</div>
            <div class="kpi-val">Transformer</div>
            <div class="kpi-sub">6 Enc + 6 Dec Layers</div>
        </div>
    </div>
    <div class="kpi-card">
        <div class="kpi-icon">🧩</div>
        <div>
            <div class="kpi-label">Model Dimension</div>
            <div class="kpi-val">512</div>
            <div class="kpi-sub">(8 Heads)</div>
        </div>
    </div>
    <div class="kpi-card">
        <div class="kpi-icon">🗂️</div>
        <div>
            <div class="kpi-label">Vocabulary Size</div>
            <div class="kpi-val">40,000</div>
            <div class="kpi-sub">Tokens · Byte BPE</div>
        </div>
    </div>
    <div class="kpi-card">
        <div class="kpi-icon">⚡</div>
        <div>
            <div class="kpi-label">Training Steps</div>
            <div class="kpi-val">543,278</div>
            <div class="kpi-sub" style="color:#22C55E;">● Final Step</div>
        </div>
    </div>
    <div class="kpi-card">
        <div class="kpi-icon">🎯</div>
        <div>
            <div class="kpi-label">Current Epoch</div>
            <div class="kpi-val">5 / 5</div>
            <div class="kpi-sub" style="color:#22C55E;">● Completed</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# ============================================================
# 8. CHART + PERFORMANCE
# ============================================================
chart_col, perf_col = st.columns([1.55, 1], gap="medium")

with chart_col:
    st.markdown('<div class="card-title"><span class="dot"></span> Training Progress</div>', unsafe_allow_html=True)

    steps = [0, 90540, 181089, 271638, 362183, 452728, 543278]
    train_loss = [7.86, 4.90, 4.15, 3.85, 3.72, 3.64, 3.58]
    val_loss = [None, 3.27, 3.10, 3.02, 2.99, 2.97, 2.96]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=steps, y=train_loss, mode="lines+markers", name="Train Loss",
        line=dict(color="#00D4FF", width=3),
        marker=dict(size=6, color="#00D4FF"),
        fill="tozeroy", fillcolor="rgba(0,212,255,0.08)"
    ))
    fig.add_trace(go.Scatter(
        x=steps, y=val_loss, mode="lines+markers", name="Validation Loss",
        line=dict(color="#22C55E", width=3),
        marker=dict(size=6, color="#22C55E")
    ))
    fig.update_layout(
        height=225, margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#93C5FD", size=11),
        legend=dict(orientation="h", y=1.14, x=0, bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(gridcolor="rgba(255,255,255,0.06)", title=""),
        yaxis=dict(gridcolor="rgba(255,255,255,0.06)", title=""),
    )
    st.plotly_chart(fig, use_container_width=True)

with perf_col:
    st.markdown('<div class="card-title"><span class="dot"></span> Translation Performance</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="dark-card" style="padding:14px;">
        <div class="perf-row">
            <div class="perf-top">
                <span>🇬🇧 English → አማርኛ</span>
                <span class="perf-score">10.29 <small style="font-size:0.68rem;color:#93C5FD;">BLEU</small></span>
            </div>
            <div class="perf-bar-track">
                <div class="perf-bar-fill" style="width:82%;background:linear-gradient(90deg,#00D4FF,#22C55E);"></div>
            </div>
            <div style="font-size:0.7rem;color:#7CA0C8;margin-top:3px;">chrF 28.15 · chrF++ 27.35 · BP 0.983</div>
        </div>
        <div class="perf-row" style="margin-bottom:2px;">
            <div class="perf-top">
                <span>🇪🇹 አማርኛ → English</span>
                <span class="perf-score">19.43 <small style="font-size:0.68rem;color:#93C5FD;">BLEU</small></span>
            </div>
            <div class="perf-bar-track">
                <div class="perf-bar-fill" style="width:94%;background:linear-gradient(90deg,#8B5CF6,#EC4899);"></div>
            </div>
            <div style="font-size:0.7rem;color:#7CA0C8;margin-top:3px;">chrF 42.08 · chrF++ 41.29 · BP 1.000</div>
        </div>
        <div style="margin-top:10px;padding:8px;border-radius:10px;background:rgba(250,204,21,0.08);
                    border:1px solid rgba(250,204,21,0.25);font-size:0.76rem;color:#FDE047;font-weight:700;">
            🏆 Matches NLLB-600M on AM→EN (19.43 vs 19.52) with 13.6× fewer params
        </div>
    </div>
    """, unsafe_allow_html=True)

# ============================================================
# 9. DEMO + RECENT TRANSLATIONS
# ============================================================
demo_col, hist_col = st.columns([1.15, 1.25], gap="large")

with demo_col:
    st.markdown('<div class="card-title"><span class="dot"></span> Live Translation Demo</div>', unsafe_allow_html=True)
    st.markdown('<div class="dark-card">', unsafe_allow_html=True)

    sel_from_col, sel_to_col = st.columns(2, gap="small")
    with sel_from_col:
        st.selectbox(
            "FROM (Source)",
            ["🇬🇧 English", "🇪🇹 Amharic"],
            key="from_sel",
            on_change=on_from_change,
        )
    with sel_to_col:
        st.selectbox(
            "TO (Target)",
            ["🇪🇹 Amharic", "🇬🇧 English"],
            key="to_sel",
            on_change=on_to_change,
        )

    st.write("")

    src_is_en = st.session_state.src_lang == "en"
    placeholder_txt = "Type English sentence..." if src_is_en else "Type Amharic sentence..."
    user_input = st.text_area(
        "Source Text",
        key="input_box",
        height=95,
        placeholder=placeholder_txt,
    )

    go_translate = st.button("🌐 Translate", type="primary", use_container_width=True)

    if go_translate and user_input.strip():
        out, conf, dt = translate_with_confidence(user_input, to_amharic=src_is_en)
        st.session_state.output_text = out
        st.session_state.confidence = conf

        if not st.session_state.history or st.session_state.history[-1]["src"] != user_input:
            st.session_state.history.insert(0, {
                "src": user_input,
                "tgt": out,
                "lang": st.session_state.src_lang,
                "confidence": conf,
            })
        st.rerun()

    out_title = "Amharic Output" if src_is_en else "English Output"

    st.markdown(
        f'<div style="margin-top:10px;padding:14px;border-radius:12px;'
        f'background:linear-gradient(135deg, #073B63 0%, #182B6B 55%, #322270 100%);'
        f'border:1.5px solid rgba(56, 189, 248, 0.55);'
        f'box-shadow:0 0 22px rgba(0, 180, 255, 0.16);">'
        f'<div style="font-size:0.72rem;color:#7DD3FC;font-weight:800;text-transform:uppercase;letter-spacing:0.05em;">{out_title}</div>'
        f'<div style="font-size:1.12rem;font-weight:800;color:#FFFFFF;margin-top:5px;line-height:1.5;">{html.escape(st.session_state.output_text or "Translation appears here...")}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    if st.session_state.confidence is not None:
        conf_val = st.session_state.confidence
        bar_w = max(0.0, min(100.0, conf_val))
        st.markdown(
            f'<div style="margin-top:10px;padding:12px 14px;border-radius:12px;'
            f'background:rgba(16,185,129,0.12);border:1px solid rgba(34,197,94,0.40);">'
            f'  <div style="display:flex;justify-content:space-between;align-items:center;">'
            f'    <span style="font-size:0.72rem;color:#86EFAC;font-weight:800;text-transform:uppercase;letter-spacing:0.05em;">Model Confidence</span>'
            f'    <span style="font-size:1.05rem;color:#A7F3D0;font-weight:800;">{conf_val:.1f}%</span>'
            f'  </div>'
            f'  <div style="margin-top:8px;height:7px;border-radius:999px;background:rgba(255,255,255,0.08);overflow:hidden;">'
            f'    <div style="width:{bar_w:.1f}%;height:100%;border-radius:999px;background:linear-gradient(90deg,#22C55E,#00D4FF);"></div>'
            f'  </div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown('</div>', unsafe_allow_html=True)

with hist_col:
    st.markdown('<div class="card-title"><span class="dot"></span> Recent Translations</div>', unsafe_allow_html=True)

    hist = st.session_state.history
    if not hist:
        st.markdown(
            '<div class="dark-card" style="text-align:center;color:#7CA0C8;font-size:0.9rem;">'
            'No translations yet. Translate something to get started.'
            '</div>',
            unsafe_allow_html=True,
        )
    else:
        for i, item in enumerate(hist[:7]):
            src_html = html.escape(str(item["src"]))
            tgt_html = html.escape(str(item["tgt"]))
            row_left, row_right = st.columns([11, 1], vertical_alignment="center")
            with row_left:
                st.markdown(
                    f'<div class="tr-row" style="margin-bottom:2px;">'
                    f'  <div class="tr-src"><span class="tr-check">✔</span>{src_html}</div>'
                    f'  <div class="tr-tgt">→ {tgt_html}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            with row_right:
                st.button(
                    "↩",
                    key=f"reuse_hist_{i}",
                    on_click=reuse_history,
                    args=(i,),
                    help="Load this translation back into the input",
                    use_container_width=True,
                )

        # Small right-aligned Clear button
        _, clear_col = st.columns([4, 1.3])
        with clear_col:
            st.button(
                "🗑 Clear",
                key="clear_all_hist",
                on_click=clear_history,
                help="Clear all history",
                use_container_width=True,
            )
