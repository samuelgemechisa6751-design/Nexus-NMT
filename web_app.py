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
    initial_sidebar_state="expanded",
)

# ============================================================
# 2. DARK NEON CSS
# ============================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@600;800&family=Inter:wght@400;500;600;700;800&family=Noto+Sans+Ethiopic:wght@400;600;700&display=swap');

:root {
    --bg: #050B1A;
    --border: rgba(0, 180, 255, 0.22);
    --cyan: #00D4FF;
    --blue: #2563EB;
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
        radial-gradient(1200px 600px at 50% -10%, rgba(37, 99, 235, 0.22), transparent 60%),
        radial-gradient(800px 500px at 10% 20%, rgba(0, 212, 255, 0.10), transparent 60%),
        radial-gradient(800px 500px at 90% 20%, rgba(139, 92, 246, 0.12), transparent 60%),
        #050B1A !important;
    color: var(--ink);
}
header[data-testid="stHeader"] { background: transparent !important; }
#MainMenu, footer, [data-testid="stToolbar"] { visibility: hidden; }
.block-container { max-width: 1500px; padding-top: 1.2rem; padding-bottom: 2rem; }

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #071024 0%, #091A38 100%) !important;
    border-right: 1px solid var(--border);
}
.side-brand { text-align: center; padding: 10px 0 18px 0; border-bottom: 1px solid rgba(0,212,255,0.15); margin-bottom: 14px; }
.side-logo {
    width: 84px; height: 84px; margin: 0 auto 10px auto; border-radius: 50%;
    background: radial-gradient(circle at 35% 30%, #60A5FA, #2563EB 45%, #1E1B4B 90%);
    box-shadow: 0 0 35px rgba(0,212,255,0.55), inset 0 0 18px rgba(255,255,255,0.25);
    display: flex; align-items: center; justify-content: center; font-size: 2.1rem;
}
.side-title { font-family: 'Orbitron', sans-serif; font-size: 1.2rem; font-weight: 800; color: #fff; letter-spacing: 0.06em; }
.side-sub { font-size: 0.72rem; color: var(--muted); margin-top: 4px; }

.side-nav-item {
    padding: 10px 14px; border-radius: 10px; margin-bottom: 6px;
    font-size: 0.9rem; font-weight: 600; color: #A9C7EC;
    background: rgba(255,255,255,0.02); border: 1px solid transparent;
}
.side-nav-item.active {
    color: #fff;
    background: linear-gradient(90deg, rgba(0,212,255,0.25), rgba(37,99,235,0.35));
    border: 1px solid rgba(0,212,255,0.55);
    box-shadow: 0 0 18px rgba(0,212,255,0.25);
}
.side-trophy {
    margin-top: 18px; padding: 14px; border-radius: 14px; text-align: center;
    background: linear-gradient(180deg, rgba(250,204,21,0.14), rgba(2,8,23,0.9));
    border: 1px solid rgba(250,204,21,0.35);
}
.side-trophy .big { font-family: 'Orbitron', sans-serif; font-weight: 800; font-size: 1.1rem; color: #FDE047; }
.side-trophy .quote { font-size: 0.75rem; color: #EAB308; margin-top: 6px; font-style: italic; }
.side-trophy .author { font-size: 0.68rem; color: #94A3B8; margin-top: 6px; }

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
    color: #86EFAC; padding: 5px 14px; border-radius: 999px; font-size: 0.8rem; font-weight: 700;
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
    border-radius: 18px; padding: 26px 30px; margin-bottom: 18px;
    background:
        linear-gradient(90deg, rgba(4,12,30,0.96) 0%, rgba(7,22,52,0.88) 55%, rgba(16,24,58,0.82) 100%),
        radial-gradient(circle at 72% 45%, rgba(0,180,255,0.35), transparent 45%),
        linear-gradient(120deg, #07142E, #102A56);
    border: 1px solid rgba(0,212,255,0.35);
    box-shadow: 0 0 40px rgba(0,180,255,0.16);
}
.hero-title { font-family: 'Orbitron', sans-serif; font-size: 2.4rem; font-weight: 800; margin: 0; color: #fff; }
.hero-title span { color: #38BDF8; }
.hero-sub { font-size: 1rem; font-weight: 600; color: #E2F2FF; margin-top: 6px; }
.hero-tags { font-size: 0.82rem; color: #93C5FD; margin-top: 6px; }
.hero-right { text-align: right; color: #FACC15; font-family: 'Orbitron', sans-serif; font-weight: 800; font-size: 1.1rem; }
.hero-right small { display: block; color: #E0F2FE; font-family: 'Inter', sans-serif; font-size: 0.8rem; font-weight: 600; }

/* KPI */
.kpi-grid { display: grid; grid-template-columns: repeat(5, 1fr); gap: 14px; margin-bottom: 18px; }
.kpi-card {
    background: linear-gradient(180deg, rgba(11,28,60,0.95), rgba(7,18,42,0.95));
    border: 1px solid var(--border); border-radius: 14px; padding: 14px 16px;
    display: flex; align-items: center; gap: 12px;
}
.kpi-icon {
    width: 44px; height: 44px; border-radius: 12px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.3rem; background: rgba(0,212,255,0.12);
    border: 1px solid rgba(0,212,255,0.35);
}
.kpi-label { font-size: 0.7rem; text-transform: uppercase; color: var(--muted); font-weight: 700; }
.kpi-val { font-size: 1.15rem; font-weight: 800; color: #fff; }
.kpi-sub { font-size: 0.72rem; color: #7DD3FC; }

/* Dark Cards */
.dark-card {
    background: linear-gradient(180deg, rgba(10,24,52,0.95), rgba(6,16,38,0.96));
    border: 1px solid var(--border); border-radius: 16px; padding: 18px; margin-bottom: 16px;
}
.card-title {
    font-size: 0.95rem; font-weight: 800; color: #E0F2FE;
    display: flex; align-items: center; gap: 8px; margin-bottom: 10px;
}
.card-title .dot { width: 9px; height: 9px; border-radius: 50%; background: #00D4FF; box-shadow: 0 0 10px #00D4FF; }

/* Performance bars */
.perf-row { margin-bottom: 14px; }
.perf-top { display: flex; justify-content: space-between; font-size: 0.82rem; font-weight: 700; color: #DBEAFE; margin-bottom: 5px; }
.perf-score { font-size: 1.3rem; font-weight: 800; color: #fff; }
.perf-bar-track { height: 10px; border-radius: 999px; background: rgba(255,255,255,0.08); overflow: hidden; }
.perf-bar-fill { height: 100%; border-radius: 999px; }

/* Textarea */
.stTextArea label { display: none; }
div[data-testid="stTextArea"] textarea {
    background: rgba(5, 15, 36, 0.95) !important;
    border: 1.5px solid rgba(0,212,255,0.45) !important;
    border-radius: 12px !important;
    color: #E6F1FF !important;
    font-size: 1rem !important;
    padding: 14px !important;
}

/* Primary buttons */
.stButton > button[kind="primary"] {
    height: 46px; border-radius: 24px !important; border: none !important;
    font-weight: 800; color: #021026 !important;
    background: linear-gradient(90deg, #00D4FF 0%, #3B82F6 55%, #8B5CF6 100%) !important;
    box-shadow: 0 0 24px rgba(0,212,255,0.45) !important;
}

/* History rows */
.tr-row {
    display: grid; grid-template-columns: 1fr 1.2fr; gap: 12px;
    padding: 10px 12px; border-radius: 10px; margin-bottom: 6px;
    background: rgba(15, 35, 75, 0.55);
    border: 1px solid rgba(0,212,255,0.14);
    font-size: 0.85rem;
}
.tr-src { color: #93C5FD; }
.tr-tgt { color: #F8FAFC; font-weight: 600; }
.tr-check { color: #22C55E; font-weight: 800; margin-right: 6px; }

/* Delete buttons */
div[class*="st-key-del_hist_"] button {
    background: rgba(239,68,68,0.15) !important;
    border: 1px solid rgba(239,68,68,0.45) !important;
    color: #FCA5A5 !important;
    border-radius: 8px !important;
    height: 34px !important; min-height: 34px !important;
    padding: 0 !important; font-size: 0.85rem !important;
}
div[class*="st-key-del_hist_"] button:hover {
    background: rgba(239,68,68,0.30) !important;
    border-color: #EF4444 !important;
}
.st-key-clear_all_hist button {
    margin-top: 8px;
    background: rgba(239,68,68,0.12) !important;
    border: 1px solid rgba(239,68,68,0.40) !important;
    color: #FCA5A5 !important;
    border-radius: 10px !important; font-size: 0.8rem !important; font-weight: 700 !important;
}

/* Swap button */
.st-key-swap_btn button {
    height: 42px !important; border-radius: 50% !important;
    background: linear-gradient(135deg, #00D4FF 0%, #8B5CF6 100%) !important;
    color: #021026 !important; font-weight: 900 !important; font-size: 1.1rem !important;
    border: none !important; box-shadow: 0 0 18px rgba(0,212,255,0.45) !important;
}

/* Footer */
.footer-banner {
    margin-top: 18px; padding: 14px 22px; border-radius: 14px;
    background: linear-gradient(90deg, rgba(8,22,52,0.95), rgba(20,24,68,0.95));
    border: 1px solid rgba(0,212,255,0.25);
    display: flex; justify-content: space-between; align-items: center;
    font-size: 0.9rem; font-weight: 700; color: #E0F2FE;
}
.footer-banner em { color: #F472B6; font-style: italic; }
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
        if UNK_ID is not None: logits[UNK_ID] = -float("inf")
        logits[BOS_ID] = -float("inf")
        if TAG_2AM is not None: logits[TAG_2AM] = -float("inf")
        if TAG_2EN is not None: logits[TAG_2EN] = -float("inf")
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
# 5. STATE + SWAP LOGIC
# ============================================================
if "src_lang" not in st.session_state:
    st.session_state.src_lang = "en"       # "en" → EN→AM, "am" → AM→EN
if "text_en" not in st.session_state:
    st.session_state.text_en = "Hello, how are you?"
if "out_en" not in st.session_state:
    st.session_state.out_en = "ሰላም እንዴት ነህ?"
if "conf_en" not in st.session_state:
    st.session_state.conf_en = 92.3
if "history" not in st.session_state:
    st.session_state.history = [
        ("ኢትዮጵያ ውብ ሀገር ናት።", "Ethiopia is a beautiful country."),
        ("ዛሬ አየሩ በጣም ጥሩ ነው።", "The weather is very good today."),
        ("እባክህ ውሃ አምጣልኝ።", "Please bring me water."),
        ("ይህ መጽሐፍ በጣም ጥሩ ነው።", "This book is very good."),
        ("እናቴ ወደ ገበያ ሄደች።", "My mother went to the market."),
    ]

def swap_languages():
    """Swap source ↔ target, exchange text with translation."""
    prev_src_text = st.session_state.text_en
    prev_out_text = st.session_state.out_en

    if st.session_state.src_lang == "en":
        st.session_state.src_lang = "am"
        # Put previous Amharic output in source; old English source becomes new output placeholder
        st.session_state.text_en = prev_out_text if prev_out_text and prev_out_text != "[Empty]" else "ሰላም እንዴት ነህ?"
        st.session_state.out_en = prev_src_text
    else:
        st.session_state.src_lang = "en"
        st.session_state.text_en = prev_out_text if prev_out_text and prev_out_text != "[Empty]" else "Hello, how are you?"
        st.session_state.out_en = prev_src_text

    st.session_state.conf_en = 0.0

def delete_history(idx):
    if 0 <= idx < len(st.session_state.history):
        st.session_state.history.pop(idx)

def clear_history():
    st.session_state.history = []

# ============================================================
# 6. SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown("""
    <div class="side-brand">
        <div class="side-logo">🧠</div>
        <div class="side-title">NEXUS NMT</div>
        <div class="side-sub">Bridging Languages, Connecting People</div>
    </div>
    """, unsafe_allow_html=True)

    for item, active in [
        ("🏠  Dashboard", True),
        ("📈  Trainings", False),
        ("🌐  Translations", False),
        ("📊  Analytics", False),
        ("📘  Model Info", False),
        ("📦  Checkpoints", False),
        ("⚙️  Settings", False),
        ("ℹ️  About", False),
    ]:
        cls = "side-nav-item active" if active else "side-nav-item"
        st.markdown(f'<div class="{cls}">{item}</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="side-trophy">
        <div style="font-size:1.8rem;">🏆</div>
        <div class="big">Epoch 5<br>COMPLETED!</div>
        <div class="quote">“Dream Big,<br>Build Bigger!”</div>
        <div class="author">— Samuel Gemechisa</div>
    </div>
    """, unsafe_allow_html=True)

# ============================================================
# 7. TOPBAR + HERO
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
# 8. KPI ROW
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
# 9. CHARTS + PERFORMANCE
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
        height=240, margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#93C5FD", size=11),
        legend=dict(orientation="h", y=1.14, x=0, bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(gridcolor="rgba(255,255,255,0.06)", title=""),
        yaxis=dict(gridcolor="rgba(255,255,255,0.06)", title=""),
    )
    st.plotly_chart(fig, use_container_width=True)
    st.markdown(
        '<div style="display:flex;justify-content:space-between;align-items:center;margin-top:-8px;">'
        '<div style="font-size:0.8rem;color:#7CA0C8;">Epoch 5 converged cleanly · Final val loss ≈ 2.96</div>'
        '<div style="padding:6px 14px;border-radius:10px;background:rgba(34,197,94,0.15);'
        'border:1px solid rgba(34,197,94,0.4);color:#86EFAC;font-weight:800;font-size:0.85rem;">'
        '✅ Final Loss ≈ 2.96</div>'
        '</div>',
        unsafe_allow_html=True
    )

with perf_col:
    st.markdown('<div class="card-title"><span class="dot"></span> Translation Performance</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="dark-card" style="padding:16px;">
        <div class="perf-row">
            <div class="perf-top">
                <span>🇬🇧 English → አማርኛ</span>
                <span class="perf-score">10.29 <small style="font-size:0.7rem;color:#93C5FD;">BLEU</small></span>
            </div>
            <div class="perf-bar-track">
                <div class="perf-bar-fill" style="width:82%;background:linear-gradient(90deg,#00D4FF,#22C55E);"></div>
            </div>
            <div style="font-size:0.72rem;color:#7CA0C8;margin-top:4px;">chrF 28.15 · chrF++ 27.35 · BP 0.983</div>
        </div>
        <div class="perf-row" style="margin-bottom:4px;">
            <div class="perf-top">
                <span>🇪🇹 አማርኛ → English</span>
                <span class="perf-score">19.43 <small style="font-size:0.7rem;color:#93C5FD;">BLEU</small></span>
            </div>
            <div class="perf-bar-track">
                <div class="perf-bar-fill" style="width:94%;background:linear-gradient(90deg,#8B5CF6,#EC4899);"></div>
            </div>
            <div style="font-size:0.72rem;color:#7CA0C8;margin-top:4px;">chrF 42.08 · chrF++ 41.29 · BP 1.000</div>
        </div>
        <div style="margin-top:12px;padding:10px;border-radius:10px;background:rgba(250,204,21,0.08);
                    border:1px solid rgba(250,204,21,0.25);font-size:0.8rem;color:#FDE047;font-weight:700;">
            🏆 Matches NLLB-600M on AM→EN (19.43 vs 19.52) with 13.6× fewer parameters
        </div>
    </div>
    """, unsafe_allow_html=True)

# ============================================================
# 10. LIVE DEMO + HISTORY + PROJECT INFO
# ============================================================
demo_col, hist_col, info_col = st.columns([1.25, 1.35, 0.85], gap="medium")

with demo_col:
    st.markdown('<div class="card-title"><span class="dot"></span> Live Translation Demo</div>', unsafe_allow_html=True)
    st.markdown('<div class="dark-card">', unsafe_allow_html=True)

    # Direction bar with working swap button
    src_is_en = st.session_state.src_lang == "en"
    src_lbl = "🇬🇧 English" if src_is_en else "🇪🇹 አማርኛ"
    tgt_lbl = "🇪🇹 አማርኛ" if src_is_en else "🇬🇧 English"

    d1, d2, d3 = st.columns([4, 1, 4], vertical_alignment="center")
    with d1:
        st.markdown(
            f'<div style="text-align:center;padding:8px;border-radius:10px;'
            f'background:rgba(0,212,255,0.10);border:1px solid rgba(0,212,255,0.35);'
            f'color:#E0F2FE;font-weight:800;font-size:0.9rem;">{src_lbl} (Source)</div>',
            unsafe_allow_html=True
        )
    with d2:
        with st.container(key="swap_btn"):
            st.button("⇄", on_click=swap_languages, help="Swap English ⇄ Amharic")
    with d3:
        st.markdown(
            f'<div style="text-align:center;padding:8px;border-radius:10px;'
            f'background:rgba(139,92,246,0.12);border:1px solid rgba(139,92,246,0.40);'
            f'color:#E0F2FE;font-weight:800;font-size:0.9rem;">{tgt_lbl} (Target)</div>',
            unsafe_allow_html=True
        )

    st.write("")

    placeholder_txt = "Type English sentence..." if src_is_en else "Type Amharic sentence..."
    user_input = st.text_area(
        "Source Text",
        value=st.session_state.text_en,
        height=100,
        key="en_input_box",
        placeholder=placeholder_txt,
    )
    # Keep state synced with text box
    st.session_state.text_en = user_input

    go_translate = st.button(
        f"🌐 Translate {src_lbl.split()[1]} → {tgt_lbl.split()[1]}",
        type="primary",
        use_container_width=True,
    )

    if go_translate and user_input.strip():
        out, conf, dt = translate_with_confidence(user_input, to_amharic=src_is_en)
        st.session_state.out_en = out
        st.session_state.conf_en = conf
        if not st.session_state.history or st.session_state.history[-1][0] != user_input:
            st.session_state.history.insert(0, (user_input, out))
        st.rerun()

    out_title = "Amharic Output" if src_is_en else "English Output"
    st.markdown(
        f'<div style="margin-top:10px;padding:14px;border-radius:12px;'
        f'background:linear-gradient(135deg,rgba(0,212,255,0.18),rgba(139,92,246,0.18));'
        f'border:1px solid rgba(0,212,255,0.4);">'
        f'<div style="font-size:0.72rem;color:#7DD3FC;font-weight:700;text-transform:uppercase;">{out_title}</div>'
        f'<div style="font-size:1.05rem;font-weight:700;color:#fff;margin-top:4px;">{html.escape(st.session_state.out_en)}</div>'
        f'<div style="font-size:0.75rem;color:#86EFAC;margin-top:6px;font-weight:700;">'
        f'● Confidence: {st.session_state.conf_en:.1f}%</div>'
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
            'No translations yet. Translate something above.'
            '</div>',
            unsafe_allow_html=True,
        )
    else:
        for i, (src, tgt) in enumerate(hist[:6]):
            row_left, row_right = st.columns([11, 1], vertical_alignment="center")
            with row_left:
                src_html = html.escape(str(src))
                tgt_html = html.escape(str(tgt))
                st.markdown(
                    f'<div class="tr-row" style="margin-bottom:2px;">'
                    f'  <div class="tr-src"><span class="tr-check">✔</span>{src_html}</div>'
                    f'  <div class="tr-tgt">→ {tgt_html}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            with row_right:
                st.button(
                    "🗑",
                    key=f"del_hist_{i}",
                    on_click=delete_history,
                    args=(i,),
                    help="Delete this translation",
                    use_container_width=True,
                )

        st.button(
            "🗑 Clear all history",
            key="clear_all_hist",
            on_click=clear_history,
            use_container_width=True,
        )

with info_col:
    st.markdown('<div class="card-title"><span class="dot"></span> Project Info</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="dark-card">
        <div style="font-size:0.82rem;line-height:1.9;color:#CBD5E1;">
            ✅ <b>Checkpoint:</b> Step 543,278<br>
            ✅ <b>Final Epoch:</b> 5 / 5<br>
            ✅ <b>Training:</b> ~8 hours (T4)<br>
            ✅ <b>Core Params:</b> ~44M<br>
            ✅ <b>Total Params:</b> 105.6M<br>
            ✅ <b>Precision:</b> FP32<br>
            ✅ <b>Test BLEU:</b> 10.29 / 19.43
        </div>
    </div>
    """, unsafe_allow_html=True)

# ============================================================
# 11. FOOTER
# ============================================================
st.markdown("""
<div class="footer-banner">
    <div>⭐ NEXUS NMT — EPOCH 5: THE JOURNEY COMPLETE!</div>
    <div>Translate Today... <em>Connect Tomorrow...</em></div>
</div>
""", unsafe_allow_html=True)
