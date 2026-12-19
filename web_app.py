import os
import html
import time
import torch
import streamlit as st
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer
from model import NexusNMT

# ============================================================
# 1. PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="Nexus-NMT | English ⇄ Amharic",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# 2. EXACT DASHBOARD CSS (FIXED)
# ============================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&family=Noto+Sans+Ethiopic:wght@400;600;700;800&display=swap');

html, body, [class*="css"], .stApp, .stMarkdown, textarea, button, input, select {
    font-family: 'Inter', 'Noto Sans Ethiopic', sans-serif !important;
}

.stApp {
    background:
        radial-gradient(900px 480px at 88% 0%, rgba(56, 189, 248, 0.16), transparent 55%),
        radial-gradient(700px 420px at 8% 100%, rgba(124, 58, 237, 0.10), transparent 55%),
        #EDF4FC !important;
    color: #0F172A !important;
}
header[data-testid="stHeader"] { background: transparent !important; height: 0 !important; }
#MainMenu, footer, [data-testid="stToolbar"] { visibility: hidden !important; }

.block-container {
    max-width: 1380px !important;
    padding-top: 0.45rem !important;
    padding-bottom: 1.2rem !important;
    padding-left: 1rem !important;
    padding-right: 1rem !important;
}

/* ================= FORCE DARK SIDEBAR ================= */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #06132E 0%, #0A224D 48%, #07183B 100%) !important;
    border-right: 1px solid rgba(56, 189, 248, 0.25) !important;
    width: 225px !important;
    min-width: 225px !important;
    visibility: visible !important;
    display: block !important;
}
section[data-testid="stSidebar"] > div:first-child {
    padding-top: 0.7rem !important;
    padding-left: 0.65rem !important;
    padding-right: 0.65rem !important;
}
section[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: 6px !important;
}
section[data-testid="stSidebar"] div[role="radiogroup"] label {
    background: transparent !important;
    border-radius: 10px !important;
    padding: 7px 10px !important;
    color: #CBD5E1 !important;
    font-weight: 600 !important;
    font-size: 0.82rem !important;
    border: 1px solid transparent !important;
    transition: all 0.15s ease !important;
}
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background: rgba(56,189,248,0.14) !important;
    color: #FFFFFF !important;
}
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
    background: linear-gradient(90deg, #0284C7 0%, #2563EB 65%, #4F46E5 100%) !important;
    color: #FFFFFF !important;
    border: 1px solid rgba(125,211,252,0.65) !important;
    box-shadow: 0 6px 18px rgba(37,99,235,0.48) !important;
}
section[data-testid="stSidebar"] div[role="radiogroup"] label p {
    color: inherit !important;
    font-size: 0.82rem !important;
}

/* Sidebar brand */
.side-brand-wrap {
    text-align: center;
    padding-bottom: 10px;
    margin-bottom: 8px;
}
.side-brain {
    width: 66px; height: 66px; margin: 0 auto 6px auto;
    border-radius: 50%;
    background: radial-gradient(circle at 35% 30%, #38BDF8, #6366F1 55%, #1E1B4B 100%);
    display: flex; align-items: center; justify-content: center;
    font-size: 1.95rem;
    box-shadow: 0 0 24px rgba(56,189,248,0.65);
    border: 2px solid rgba(125,211,252,0.75);
}
.side-brand-name { font-size: 1.18rem; font-weight: 900; color: #FFFFFF; }
.side-brand-name span { color: #38BDF8; }
.side-brand-sub { font-size: 0.66rem; color: #93C5FD; font-weight: 600; line-height: 1.3; margin-top: 3px; }

/* Sidebar Ethiopian flag + star */
.side-flag-box {
    margin-top: 14px;
    text-align: center;
}
.eth-flag-big {
    width: 100%;
    height: 46px;
    border-radius: 10px;
    overflow: hidden;
    border: 1.5px solid rgba(255,255,255,0.4);
    box-shadow: 0 6px 16px rgba(0,0,0,0.28);
    position: relative;
    background: linear-gradient(180deg, #078930 33.3%, #FCDD09 33.3% 66.6%, #DA121A 66.6% 100%);
    display: flex;
    align-items: center;
    justify-content: center;
}
.eth-star {
    width: 24px; height: 24px;
    border-radius: 50%;
    background: #1D4ED8;
    color: #FDE047;
    display: flex; align-items: center; justify-content: center;
    font-size: 0.85rem; font-weight: 900;
    border: 1.5px solid #FDE047;
    box-shadow: 0 0 8px rgba(0,0,0,0.35);
}
.side-am {
    color: #FDE047;
    font-size: 0.74rem;
    font-weight: 800;
    margin-top: 7px;
}
.side-pride {
    color: #CBD5E1;
    font-size: 0.66rem;
    font-weight: 600;
    line-height: 1.25;
    margin-top: 2px;
}

/* ================= TOP STRIP ================= */
.top-strip {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 6px;
}
.status-pill {
    display: inline-flex; align-items: center; gap: 7px;
    background: rgba(34,197,94,0.15);
    border: 1px solid rgba(34,197,94,0.55);
    color: #15803D;
    padding: 5px 13px;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 800;
}
.user-chip {
    display: inline-flex; align-items: center; gap: 9px;
    background: #0A1838;
    color: #FFFFFF;
    padding: 5px 14px 5px 7px;
    border-radius: 999px;
    border: 1px solid rgba(56,189,248,0.5);
    box-shadow: 0 6px 18px rgba(6,14,36,0.25);
}
.user-chip .av {
    width: 28px; height: 28px; border-radius: 50%;
    background: linear-gradient(135deg, #38BDF8, #6366F1);
    display: flex; align-items: center; justify-content: center;
    font-weight: 800; font-size: 0.7rem; color: #fff;
}
.user-chip .nm { font-size: 0.76rem; font-weight: 800; line-height: 1.1; }
.user-chip .rl { font-size: 0.62rem; color: #93C5FD; }

/* ================= HERO BANNER ================= */
.hero-banner {
    border-radius: 18px;
    padding: 18px 24px;
    margin-bottom: 10px;
    background:
        linear-gradient(90deg, rgba(235,247,255,0.94) 0%, rgba(215,238,255,0.82) 42%, rgba(25,85,145,0.28) 74%, rgba(10,42,90,0.32) 100%),
        url('https://images.unsplash.com/photo-1523805009345-7448845a9e53?auto=format&fit=crop&w=1600&q=80') center/cover no-repeat;
    border: 2px solid #7DD3FC;
    box-shadow: 0 12px 28px rgba(12, 42, 90, 0.15);
    display: flex;
    justify-content: space-between;
    align-items: center;
    min-height: 132px;
}
.hero-left h1 {
    margin: 0;
    font-size: 2.15rem;
    font-weight: 900;
    color: #0A1838;
    letter-spacing: -0.03em;
}
.hero-left h1 span {
    color: #2563EB;
}
.hero-left .sub1 {
    margin: 2px 0 1px 0;
    font-size: 0.88rem;
    font-weight: 800;
    color: #0F172A;
}
.hero-left .sub2 {
    font-size: 0.76rem;
    font-weight: 600;
    color: #334155;
}
.hero-right {
    text-align: right;
    color: #0A1838;
    font-style: italic;
    font-weight: 800;
    font-size: 0.88rem;
    line-height: 1.25;
    text-shadow: 0 1px 6px rgba(255,255,255,0.95);
}
.hero-wave {
    width: 104px;
    height: 8px;
    margin-top: 6px;
    margin-left: auto;
    border-radius: 999px;
    background: linear-gradient(90deg, #078930 0% 33%, #FCDD09 33% 66%, #DA121A 66% 100%);
}

/* ================= 5 KPI CARDS ================= */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 9px;
    margin-bottom: 10px;
}
.kpi-card {
    background: #FFFFFF;
    border-radius: 13px;
    padding: 9px 11px;
    border: 1px solid #CFE1F5;
    box-shadow: 0 6px 16px rgba(15, 42, 70, 0.06);
    display: flex;
    align-items: center;
    gap: 9px;
}
.kpi-ic {
    width: 36px; height: 36px; border-radius: 10px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.05rem; flex-shrink: 0;
    background: #E0F2FE;
    border: 1px solid #BAE6FD;
}
.kpi-lbl { font-size: 0.58rem; color: #64748B; font-weight: 800; }
.kpi-val { font-size: 0.96rem; font-weight: 900; color: #0F172A; line-height: 1.12; }
.kpi-sub { font-size: 0.60rem; color: #0284C7; font-weight: 700; }

/* ================= WORKSPACE CARD ================= */
.ws-card {
    background: #FFFFFF;
    border-radius: 18px;
    padding: 12px 14px;
    border: 1.5px solid #CFE1F5;
    box-shadow: 0 10px 24px rgba(15, 42, 70, 0.08);
    margin-bottom: 10px;
}
.box-label {
    font-size: 0.78rem;
    font-weight: 800;
    color: #0F172A;
    margin-bottom: 4px;
}
div[data-testid="stTextArea"] label { display: none !important; }
div[data-testid="stTextArea"] textarea {
    background: #F8FAFC !important;
    border: 1.5px solid #CBD5E1 !important;
    border-radius: 12px !important;
    color: #0F172A !important;
    font-size: 0.90rem !important;
    padding: 9px 11px !important;
    min-height: 82px !important;
}
.out-box {
    min-height: 82px;
    padding: 10px 12px;
    border-radius: 12px;
    background: #F1F5F9;
    border: 1.5px solid #CBD5E1;
    color: #64748B;
    font-size: 0.90rem;
}
.out-box.has-text {
    background: linear-gradient(135deg, #E0F2FE 0%, #EDE9FE 100%);
    border-color: #93C5FD;
    color: #0F172A;
    font-weight: 700;
}
.char-count {
    font-size: 0.66rem;
    color: #94A3B8;
    font-weight: 700;
    text-align: right;
    margin-top: 2px;
}

.stButton > button[kind="primary"] {
    height: 38px !important;
    border-radius: 19px !important;
    border: none !important;
    font-weight: 800 !important;
    font-size: 0.84rem !important;
    color: #FFFFFF !important;
    background: linear-gradient(90deg, #0284C7 0%, #2563EB 50%, #7C3AED 100%) !important;
    box-shadow: 0 8px 18px rgba(37,99,235,0.35) !important;
}
.stButton > button:not([kind="primary"]) {
    height: 36px !important;
    border-radius: 11px !important;
    border: 1px solid #CBD5E1 !important;
    background: #FFFFFF !important;
    color: #1E293B !important;
    font-weight: 700 !important;
    font-size: 0.78rem !important;
}

/* ================= QUICK EXAMPLES ================= */
.qe-card {
    background: #FFFFFF;
    border-radius: 18px;
    padding: 11px 13px;
    border: 1.5px solid #CFE1F5;
    box-shadow: 0 10px 24px rgba(15, 42, 70, 0.08);
    margin-bottom: 10px;
}
.qe-box {
    padding: 7px 9px;
    border-radius: 10px;
    border: 1px solid #DBEAFE;
    background: #F8FBFF;
    margin-bottom: 6px;
    display: flex;
    justify-content: space-between;
    align-items: center;
}
.qe-en { font-size: 0.78rem; font-weight: 800; color: #0F172A; }
.qe-am { font-size: 0.72rem; color: #475569; margin-top: 1px; }
.qe-arrow { color: #0284C7; font-weight: 900; font-size: 0.85rem; }
.qe-more {
    text-align: center;
    font-size: 0.70rem;
    font-weight: 800;
    color: #2563EB;
    background: #EFF6FF;
    border: 1px solid #BFDBFE;
    border-radius: 9px;
    padding: 5px;
    margin-top: 3px;
}

/* ================= BOTTOM 3 PANELS (DARK BLUE HEADERS) ================= */
.bottom-card {
    background: #FFFFFF;
    border-radius: 16px;
    overflow: hidden;
    border: 1.5px solid #CFE1F5;
    box-shadow: 0 8px 20px rgba(15, 42, 70, 0.07);
    margin-bottom: 10px;
}
.bc-head {
    background: linear-gradient(90deg, #0A254F 0%, #0D3B7A 55%, #0A254F 100%);
    color: #FFFFFF;
    padding: 8px 13px;
    font-size: 0.80rem;
    font-weight: 800;
    display: flex;
    justify-content: space-between;
    align-items: center;
}
.bc-head span.link { font-size: 0.68rem; color: #7DD3FC; font-weight: 700; }
.bc-body { padding: 10px 12px; }

/* SVG Training Chart */
.svg-chart-box {
    background: #FFFFFF;
    border-radius: 10px;
    padding: 4px 4px 0 4px;
}

/* BLEU Rings */
.bleu-row {
    display: flex;
    justify-content: space-around;
    align-items: center;
    padding: 4px 0;
}
.bleu-ring {
    width: 92px; height: 92px;
    border-radius: 50%;
    display: flex; flex-direction: column;
    align-items: center; justify-content: center;
    background: conic-gradient(#0284C7 0% 78%, #E2E8F0 78% 100%);
    position: relative;
}
.bleu-ring.purple {
    background: conic-gradient(#7C3AED 0% 62%, #E2E8F0 62% 100%);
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
.bleu-ring .val { font-size: 1.1rem; font-weight: 900; color: #0F172A; }
.bleu-ring .lbl { font-size: 0.54rem; font-weight: 800; color: #64748B; }
.excellent-pill {
    margin-top: 6px;
    text-align: center;
    background: #DCFCE7;
    color: #15803D;
    border: 1px solid #86EFAC;
    border-radius: 12px;
    padding: 6px 8px;
    font-size: 0.68rem;
    font-weight: 800;
    line-height: 1.3;
}

/* Training details rows */
.det-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 5px 8px;
    border-radius: 8px;
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    margin-bottom: 5px;
    font-size: 0.73rem;
}
.det-k { color: #475569; font-weight: 700; }
.det-v { color: #0F172A; font-weight: 900; }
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
# 4. TRANSLATION ENGINE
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

def run_translation(text, to_amharic):
    out, conf = translate_text(text, to_amharic=to_amharic)
    st.session_state.input_text = text
    st.session_state.output_text = out
    st.session_state.confidence = conf

# ============================================================
# 6. SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown("""
    <div class="side-brand-wrap">
        <div class="side-brain">🧠</div>
        <div class="side-brand-name">Nexus-<span>NMT</span></div>
        <div class="side-brand-sub">Bridging Languages,<br>Connecting People</div>
    </div>
    """, unsafe_allow_html=True)

    nav = st.radio(
        "Nav",
        [
            "🏠  Dashboard",
            "⇄  Translate",
            "📊  Analytics",
            "🧠  Model Info",
            "💡  Examples",
            "🕘  History",
            "⚙️  Settings",
            "ℹ️  About",
        ],
        label_visibility="collapsed",
    )

    st.markdown("""
    <div class="side-flag-box">
        <div class="eth-flag-big">
            <div class="eth-star">★</div>
        </div>
        <div class="side-am">ኢትዮጵያ ትልቅ ናት</div>
        <div class="side-pride">Ethiopia<br>Our Pride ♡</div>
    </div>
    """, unsafe_allow_html=True)

# ============================================================
# 7. MAIN VIEW
# ============================================================
if "Dashboard" in nav or "Translate" in nav or "Examples" in nav:
    # Topbar
    st.markdown("""
    <div class="top-strip">
        <div class="status-pill">✔ Epoch 5 • Fully Trained</div>
        <div class="user-chip">
            <div class="av">SG</div>
            <div>
                <div class="nm">Samuel Gemechisa</div>
                <div class="rl">Project Owner</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Hero
    st.markdown("""
    <div class="hero-banner">
        <div class="hero-left">
            <h1>Nexus-<span>NMT</span></h1>
            <div class="sub1">English ⇄ Amharic Neural Machine Translation</div>
            <div class="sub2">A custom Transformer — trained from scratch</div>
        </div>
        <div class="hero-right">
            One Model.<br>
            Two Languages.<br>
            A Connected Ethiopia.
            <div class="hero-wave"></div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # 5 KPIs
    st.markdown("""
    <div class="kpi-grid">
        <div class="kpi-card">
            <div class="kpi-ic">📚</div>
            <div>
                <div class="kpi-lbl">Parameters</div>
                <div class="kpi-val">105.6M</div>
                <div class="kpi-sub">(44M core)</div>
            </div>
        </div>
        <div class="kpi-card">
            <div class="kpi-ic">🧩</div>
            <div>
                <div class="kpi-lbl">Model Dimension</div>
                <div class="kpi-val">512</div>
                <div class="kpi-sub">8 Attention Heads</div>
            </div>
        </div>
        <div class="kpi-card">
            <div class="kpi-ic">🗂️</div>
            <div>
                <div class="kpi-lbl">Vocabulary</div>
                <div class="kpi-val">40,000</div>
                <div class="kpi-sub">Shared Byte BPE</div>
            </div>
        </div>
        <div class="kpi-card">
            <div class="kpi-ic">🏆</div>
            <div>
                <div class="kpi-lbl">Training</div>
                <div class="kpi-val">5 / 5</div>
                <div class="kpi-sub">(Completed)</div>
            </div>
        </div>
        <div class="kpi-card">
            <div class="kpi-ic">⏱️</div>
            <div>
                <div class="kpi-lbl">Final Step</div>
                <div class="kpi-val">543,278</div>
                <div class="kpi-sub">Pure FP32</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Workspace + Quick Examples
    work_col, qe_col = st.columns([2.45, 1], gap="medium")

    with work_col:
        with st.container():
            st.markdown('<div class="ws-card">', unsafe_allow_html=True)

            d1, d2, _ = st.columns([1.1, 1.15, 1.75])
            with d1:
                if st.button("🌐 English → Amharic", type="primary" if st.session_state.src_lang == "en" else "secondary", use_container_width=True, key="dir_en_am"):
                    st.session_state.src_lang = "en"
                    st.rerun()
            with d2:
                if st.button("⇄ Amharic → English", type="primary" if st.session_state.src_lang == "am" else "secondary", use_container_width=True, key="dir_am_en"):
                    st.session_state.src_lang = "am"
                    st.rerun()

            in_c, swap_c, out_c = st.columns([1.1, 0.22, 1.1], vertical_alignment="center")

            with in_c:
                src_head = "🇬🇧 Enter English Text" if st.session_state.src_lang == "en" else "🇪🇹 የአማርኛ ጽሑፍ ያስገቡ"
                st.markdown(f'<div class="box-label">{src_head}</div>', unsafe_allow_html=True)
                user_in = st.text_area(
                    "Source",
                    value=st.session_state.input_text,
                    placeholder="Type your English sentence here..." if st.session_state.src_lang == "en" else "በአማርኛ ዓረፍተ ነገር ይጻፉ...",
                    max_chars=200,
                    label_visibility="collapsed",
                    key="ta_src_main",
                )
                st.markdown(f'<div class="char-count">{len(user_in)}/200</div>', unsafe_allow_html=True)

            with swap_c:
                if st.button("⇄", key="swap_center_btn", use_container_width=True):
                    st.session_state.src_lang = "am" if st.session_state.src_lang == "en" else "en"
                    st.session_state.input_text, st.session_state.output_text = (
                        st.session_state.output_text,
                        st.session_state.input_text,
                    )
                    st.rerun()

            with out_c:
                tgt_head = "🇪🇹 አማርኛ ውጤት" if st.session_state.src_lang == "en" else "🇬🇧 English Result"
                st.markdown(f'<div class="box-label">{tgt_head}</div>', unsafe_allow_html=True)
                out_cls = "out-box has-text" if st.session_state.output_text else "out-box"
                st.markdown(
                    f'<div class="{out_cls}">{html.escape(st.session_state.output_text or "Translation will appear here...")}</div>',
                    unsafe_allow_html=True,
                )

            a1, a2, a3 = st.columns([1.2, 1.4, 0.8])
            with a1:
                st.markdown('<div style="font-size:0.74rem;color:#2563EB;font-weight:700;padding-top:6px;">💡 Try: <b>Hello, how are you?</b></div>', unsafe_allow_html=True)
            with a2:
                go = st.button("🚀 Translate", type="primary", use_container_width=True, key="btn_translate_go")
            with a3:
                if st.button("🗑 Clear", use_container_width=True, key="btn_clear_ws"):
                    st.session_state.input_text = ""
                    st.session_state.output_text = ""
                    st.session_state.confidence = None
                    st.rerun()

            if go and user_in.strip():
                run_translation(user_in, to_amharic=(st.session_state.src_lang == "en"))
                st.rerun()

            st.markdown('</div>', unsafe_allow_html=True)

    with qe_col:
        st.markdown("""
        <div class="qe-card">
            <div style="font-size:0.86rem;font-weight:900;color:#0F172A;margin-bottom:7px;">⭐ Quick Examples</div>
            <div class="qe-box">
                <div>
                    <div class="qe-en">Hello, how are you?</div>
                    <div class="qe-am">ሰላም፣ እንዴት ነህ?</div>
                </div>
                <div class="qe-arrow">→</div>
            </div>
            <div class="qe-box">
                <div>
                    <div class="qe-en">Ethiopia is a beautiful country.</div>
                    <div class="qe-am">ኢትዮጵያ ውብ ሀገር ናት።</div>
                </div>
                <div class="qe-arrow">→</div>
            </div>
            <div class="qe-box">
                <div>
                    <div class="qe-en">This book is very good.</div>
                    <div class="qe-am">ይህ መጽሐፍ በጣም ጥሩ ነው።</div>
                </div>
                <div class="qe-arrow">→</div>
            </div>
            <div class="qe-box">
                <div>
                    <div class="qe-en">Thank you very much!</div>
                    <div class="qe-am">እጅግ አመሰግናለሁ!</div>
                </div>
                <div class="qe-arrow">→</div>
            </div>
            <div class="qe-more">View More Examples →</div>
        </div>
        """, unsafe_allow_html=True)

    # ========================================================
    # BOTTOM 3 PANELS (PURE HTML/SVG — NO BLACK PLOTLY BOX)
    # ========================================================
    c1, c2, c3 = st.columns([1.15, 1.0, 1.15], gap="medium")

    with c1:
        st.markdown("""
        <div class="bottom-card">
            <div class="bc-head">
                <span>📊 Training Progress</span>
                <span class="link">View Details →</span>
            </div>
            <div class="bc-body">
                <div class="svg-chart-box">
                    <svg viewBox="0 0 340 150" width="100%" height="150">
                        <!-- Legend -->
                        <line x1="110" y1="12" x2="130" y2="12" stroke="#0284C7" stroke-width="3"/>
                        <circle cx="120" cy="12" r="3.5" fill="#0284C7"/>
                        <text x="136" y="15" font-size="9" fill="#475569" font-weight="700">Train Loss</text>
                        <line x1="205" y1="12" x2="225" y2="12" stroke="#9333EA" stroke-width="3"/>
                        <circle cx="215" cy="12" r="3.5" fill="#9333EA"/>
                        <text x="231" y="15" font-size="9" fill="#475569" font-weight="700">Val Loss</text>

                        <!-- Grid -->
                        <line x1="30" y1="30" x2="325" y2="30" stroke="#E2E8F0"/>
                        <line x1="30" y1="58" x2="325" y2="58" stroke="#E2E8F0"/>
                        <line x1="30" y1="86" x2="325" y2="86" stroke="#E2E8F0"/>
                        <line x1="30" y1="114" x2="325" y2="114" stroke="#E2E8F0"/>
                        <line x1="30" y1="132" x2="325" y2="132" stroke="#CBD5E1"/>

                        <!-- Y labels -->
                        <text x="22" y="34" font-size="8" fill="#64748B" text-anchor="end">4</text>
                        <text x="22" y="62" font-size="8" fill="#64748B" text-anchor="end">3</text>
                        <text x="22" y="90" font-size="8" fill="#64748B" text-anchor="end">2</text>
                        <text x="22" y="118" font-size="8" fill="#64748B" text-anchor="end">1</text>
                        <text x="22" y="136" font-size="8" fill="#64748B" text-anchor="end">0</text>

                        <!-- Train Loss line: [3.58, 2.85, 2.52, 2.38, 2.29] mapped y=132 - val*26 -->
                        <polyline fill="none" stroke="#0284C7" stroke-width="2.5"
                            points="50,39 118,58 186,67 254,70 322,73"/>
                        <circle cx="50" cy="39" r="3.5" fill="#0284C7"/>
                        <circle cx="118" cy="58" r="3.5" fill="#0284C7"/>
                        <circle cx="186" cy="67" r="3.5" fill="#0284C7"/>
                        <circle cx="254" cy="70" r="3.5" fill="#0284C7"/>
                        <circle cx="322" cy="73" r="3.5" fill="#0284C7"/>

                        <!-- Val Loss line: [3.27, 3.10, 3.02, 2.99, 2.96] -->
                        <polyline fill="none" stroke="#9333EA" stroke-width="2.5"
                            points="50,47 118,51 186,53 254,54 322,55"/>
                        <circle cx="50" cy="47" r="3.5" fill="#9333EA"/>
                        <circle cx="118" cy="51" r="3.5" fill="#9333EA"/>
                        <circle cx="186" cy="53" r="3.5" fill="#9333EA"/>
                        <circle cx="254" cy="54" r="3.5" fill="#9333EA"/>
                        <circle cx="322" cy="55" r="3.5" fill="#9333EA"/>

                        <!-- X labels -->
                        <text x="50" y="145" font-size="7.5" fill="#475569" text-anchor="middle" font-weight="700">Epoch 1</text>
                        <text x="118" y="145" font-size="7.5" fill="#475569" text-anchor="middle" font-weight="700">Epoch 2</text>
                        <text x="186" y="145" font-size="7.5" fill="#475569" text-anchor="middle" font-weight="700">Epoch 3</text>
                        <text x="254" y="145" font-size="7.5" fill="#475569" text-anchor="middle" font-weight="700">Epoch 4</text>
                        <text x="322" y="145" font-size="7.5" fill="#475569" text-anchor="middle" font-weight="700">Epoch 5</text>
                    </svg>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="bottom-card">
            <div class="bc-head">
                <span>🏆 Model Performance</span>
            </div>
            <div class="bc-body">
                <div class="bleu-row">
                    <div class="bleu-ring">
                        <span>
                            <div class="val">19.43</div>
                            <div class="lbl">BLEU</div>
                            <div class="lbl">(AM → EN)</div>
                        </span>
                    </div>
                    <div class="bleu-ring purple">
                        <span>
                            <div class="val">10.29</div>
                            <div class="lbl">BLEU</div>
                            <div class="lbl">(EN → AM)</div>
                        </span>
                    </div>
                </div>
                <div class="excellent-pill">✔ Results from 10,000 test sentences<br>(sacredBLEU 13m)</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="bottom-card">
            <div class="bc-head">
                <span>📋 Training Details</span>
            </div>
            <div class="bc-body">
                <div class="det-row"><span class="det-k">📅 Epochs Completed</span><span class="det-v">5 / 5</span></div>
                <div class="det-row"><span class="det-k">⏱ Final Step</span><span class="det-v">543,278</span></div>
                <div class="det-row"><span class="det-k">🎯 Precision</span><span class="det-v">FP32</span></div>
                <div class="det-row"><span class="det-k">📉 Final Validation Loss</span><span class="det-v">2.96</span></div>
                <div class="det-row"><span class="det-k">📈 Final Training Loss</span><span class="det-v">3.58</span></div>
                <div class="det-row"><span class="det-k">⚙️ Optimizer</span><span class="det-v">AdamW (β₁=0.9, β₂=0.98)</span></div>
                <div class="det-row"><span class="det-k">📊 LR Schedule</span><span class="det-v">4K warmup + cosine decay</span></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

elif "Model Info" in nav or "Analytics" in nav or "About" in nav:
    st.markdown("## 🧠 Nexus-NMT — Verified Training Summary")
    st.markdown("""
    - **Epochs Completed**: 5 / 5 (Fully Trained)
    - **Final Step**: 543,278
    - **Precision**: Pure FP32
    - **Final Validation Loss**: ≈ 2.96 (`3.27 → 3.10 → 3.02 → 2.99 → 2.96`)
    - **Final Training Loss**: ≈ 3.58
    - **Optimizer**: AdamW (β₁=0.9, β₂=0.98, ε=1e-9, weight_decay=0.01)
    - **LR Schedule**: 4,000-step linear warmup + cosine decay (peak 1e-4 → min 1e-5)
    - **Batch Size**: 32 × 2 gradient accumulation (effective 64)
    - **Max Sequence Length**: 128 tokens
    - **Gradient Clipping**: 1.0
    - **Hardware**: Google Colab T4 GPU (15 GB VRAM)
    - **Duration**: >1 week wall-clock across intermittent runs (6+ disconnects survived via 1,000-step checkpointing)
    - **Training Data**: 2,897,258 cleaned EN–AM pairs (filtered from 16.67M raw OPUS lines)
    - **Model Size**: ~44M core / 105.6M total trainable parameters
    - **BLEU**: 19.43 (AM→EN), 10.29 (EN→AM) on 10,000 test sentences
    """)
