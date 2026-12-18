import os
import re
import html
import time
import torch
import streamlit as st
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer
from model import NexusNMT

# ==========================================
# 1. PAGE CONFIG
# ==========================================
st.set_page_config(
    page_title="Nexus-NMT | English ⇄ Amharic",
    page_icon="🌐",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==========================================
# 2. DESIGN SYSTEM (UPGRADED DASHBOARD)
# ==========================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;500;600;700;800&family=Noto+Sans+Ethiopic:wght@400;500;600;700&display=swap');

:root {
    --ink: #0F2A2E;
    --muted: #5A7076;
    --mist: #EAF1F2;
    --card: rgba(255, 255, 255, 0.88);
    --grad-start: #00B4D8;
    --grad-mid: #0077B6;
    --grad-end: #023047;
    --accent: #7B61FF;
    --pink: #FF6FB5;
}

html, body, [class*="css"], .stApp, .stMarkdown, textarea, button, input {
    font-family: 'Sora', 'Noto Sans Ethiopic', sans-serif !important;
}

.stApp {
    background:
        radial-gradient(900px 520px at 8% -8%, rgba(0,180,216,0.12), transparent 60%),
        radial-gradient(760px 480px at 100% 0%, rgba(123,97,255,0.10), transparent 60%),
        var(--mist) !important;
    color: var(--ink);
}

header[data-testid="stHeader"] { background: transparent !important; }
#MainMenu, footer, [data-testid="stToolbar"] { visibility: hidden; }
.block-container { max-width: 1320px; padding-top: 2.2rem; padding-bottom: 3rem; }

/* Brand header */
.brand-wrap { text-align: center; margin-bottom: 1.8rem; }
.brand-mark {
    width: 72px; height: 72px; margin: 0 auto 10px auto;
    border-radius: 24px;
    background: linear-gradient(135deg, #00B4D8 0%, #0077B6 50%, #023047 100%);
    box-shadow: 0 15px 35px -10px rgba(0,119,182,0.45);
    display: flex; align-items: center; justify-content: center;
}
.brand-mark::after {
    content: ""; width: 28px; height: 28px; border-radius: 50%; background: #fff;
}
.brand-name {
    font-weight: 800; font-size: 2.2rem; letter-spacing: -0.04em;
    color: #023047; margin: 0;
}
.brand-sub {
    font-size: 0.95rem; color: var(--muted); margin-top: 4px;
}

/* Status KPI strip */
.kpi-row {
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px;
    margin-bottom: 1.5rem;
}
.kpi-card {
    background: var(--card);
    border: 1px solid rgba(15,42,46,0.08);
    border-radius: 16px;
    padding: 14px 18px;
    box-shadow: 0 8px 24px -12px rgba(2,48,71,0.18);
    backdrop-filter: blur(8px);
}
.kpi-label {
    font-size: 0.72rem; font-weight: 700; letter-spacing: 0.08em;
    text-transform: uppercase; color: var(--muted); margin-bottom: 4px;
}
.kpi-value {
    font-size: 1.15rem; font-weight: 800; color: #023047;
}
.kpi-sub {
    font-size: 0.78rem; color: var(--muted); margin-top: 2px;
}

/* Language pills */
.lang-pill {
    display: flex; align-items: center; justify-content: center; gap: 10px;
    height: 58px; border-radius: 18px; font-weight: 700; font-size: 1.05rem;
    border: 2.5px solid transparent;
    background: linear-gradient(#fff,#fff) padding-box,
                linear-gradient(90deg,#00B4D8 0%,#7B61FF 55%,#FF6FB5 100%) border-box !important;
    color: var(--ink);
    box-shadow: 0 10px 24px -10px rgba(123,97,255,0.30);
}
.lang-pill .dot { width: 12px; height: 12px; border-radius: 50%; background: #00B4D8 !important; }
.lang-pill.target .dot { background: #7B61FF !important; }

/* Swap button */
.st-key-swap button {
    width: 58px !important; height: 58px !important; min-height: 58px !important;
    padding: 0 !important; margin: 0 auto !important;
    border-radius: 50% !important; font-size: 1.5rem !important;
    color: #fff !important;
    background: linear-gradient(135deg,#00B4D8 0%,#7B61FF 55%,#FF6FB5 100%) !important;
    border: 3px solid #fff !important;
    box-shadow: 0 12px 26px -6px rgba(123,97,255,0.50) !important;
}

/* Text area */
.stTextArea label { display: none; }
div[data-testid="stTextArea"] textarea {
    background: linear-gradient(135deg,#F7FCFF 0%,#F2F6FF 50%,#FAF5FF 100%) padding-box,
                linear-gradient(135deg,#00B4D8 0%,#7B61FF 55%,#FF6FB5 100%) border-box !important;
    border: 2.5px solid transparent !important;
    border-radius: 22px !important;
    box-shadow: 0 14px 34px -14px rgba(123,97,255,0.30) !important;
    font-size: 1.15rem !important;
    color: #141A46 !important;
    padding: 22px !important;
    line-height: 1.6 !important;
}

/* Output panel */
.out-panel {
    min-height: 230px; padding: 24px; border-radius: 22px;
    background: linear-gradient(135deg,#00B4D8 0%,#4361EE 50%,#7B2FF7 100%) !important;
    border: 2.5px solid rgba(255,255,255,0.35);
    color: #FFFFFF !important;
    box-shadow: 0 18px 38px -12px rgba(67,97,238,0.50);
    font-size: 1.15rem; line-height: 1.7; font-weight: 500;
    overflow-wrap: anywhere;
}
.out-panel.empty {
    background: linear-gradient(135deg,#F7FCFF 0%,#F2F6FF 50%,#FAF5FF 100%) !important;
    color: #7C86C4 !important;
    border: 2.5px dashed #A99BFF !important;
    box-shadow: none !important;
    display: flex; align-items: center; justify-content: center;
}

/* Primary button */
.stButton > button[kind="primary"] {
    height: 58px; border-radius: 29px !important; border: none !important;
    font-weight: 700; font-size: 1.05rem; color: #fff !important;
    background: linear-gradient(90deg,#00B4D8 0%,#023047 100%) !important;
    box-shadow: 0 14px 28px -6px rgba(2,48,71,0.35) !important;
}
.panel-label {
    font-size: 0.82rem; color: var(--muted);
    margin: 0 0 8px 4px; font-weight: 700;
    text-transform: uppercase; letter-spacing: 0.06em;
}

/* Character counter */
.char-count {
    font-size: 0.8rem; color: var(--muted);
    text-align: right; margin-top: 4px; margin-right: 6px;
}

/* History */
.hist-title {
    display: inline-block; margin: 2rem 0 0.8rem 4px;
    font-size: 1.05rem; font-weight: 800; letter-spacing: 0.06em;
    text-transform: uppercase;
    background: linear-gradient(90deg,#00B4D8 0%,#7B61FF 55%,#FF6FB5 100%);
    -webkit-background-clip: text; background-clip: text;
    color: transparent; -webkit-text-fill-color: transparent;
}
.hist-card {
    padding: 14px 18px; border-radius: 18px;
    border: 2px solid transparent;
    background: linear-gradient(135deg,#F7FCFF 0%,#F2F6FF 50%,#FAF5FF 100%) padding-box,
                linear-gradient(135deg,#00B4D8 0%,#7B61FF 55%,#FF6FB5 100%) border-box;
    box-shadow: 0 10px 24px -12px rgba(123,97,255,0.35);
    margin-bottom: 8px;
}
.hist-meta {
    font-size: 0.75rem; color: #7B61FF; font-weight: 700;
    margin-bottom: 4px; text-transform: uppercase; letter-spacing: 0.04em;
}
.hist-src {
    font-size: 0.92rem; color: #5B659E; margin-bottom: 4px; overflow-wrap: anywhere;
}
.hist-tgt {
    font-size: 1.05rem; font-weight: 700; color: #141A46; overflow-wrap: anywhere;
}
.hist-empty {
    text-align: center; padding: 24px; color: #7C86C4; font-weight: 500;
    background: rgba(255,255,255,0.65) !important;
    border: 2px dashed #A99BFF !important;
    border-radius: 18px;
}

/* Sidebar cards */
.side-card {
    background: rgba(255,255,255,0.82);
    border: 1px solid rgba(15,42,46,0.08);
    border-radius: 16px;
    padding: 16px;
    margin-bottom: 14px;
    box-shadow: 0 8px 20px -12px rgba(2,48,71,0.18);
}
.side-title {
    font-size: 0.85rem; font-weight: 800; color: #023047;
    margin-bottom: 10px;
}
.side-text {
    font-size: 0.85rem; color: var(--muted); margin-bottom: 6px;
    display: flex; justify-content: space-between;
}
.side-val { font-weight: 700; color: #023047; }

/* Clear buttons */
.st-key-clearbtn .stButton > button:not([kind="primary"]),
.st-key-clrside .stButton > button:not([kind="primary"]),
.st-key-clrhist .stButton > button:not([kind="primary"]) {
    border: none !important; color: #fff !important; font-weight: 700 !important;
    background: linear-gradient(135deg,#FF9E6D 0%,#FF6FB5 55%,#7B61FF 100%) !important;
    box-shadow: 0 12px 24px -8px rgba(255,111,181,0.45) !important;
}
.st-key-clearbtn button *, .st-key-clrside button *,
.st-key-clrhist button * { color: #fff !important; }
.st-key-clearbtn .stButton > button:not([kind="primary"]) {
    height: 58px !important; border-radius: 29px !important;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# 3. MODEL LOADING (matches your exact model.py)
# ==========================================
hf_token = st.secrets.get("HF_TOKEN", os.environ.get("HF_TOKEN", None))

@st.cache_resource
def load_model():
    device = torch.device("cpu")
    repo_id = "samuel-nexus/nexus-nmt-en-am"

    tokenizer_path = hf_hub_download(repo_id=repo_id, filename="tokenizer.json", token=hf_token)
    tokenizer = Tokenizer.from_file(tokenizer_path)

    vocab_size = tokenizer.get_vocab_size()

    # Uses src_vocab_size / tgt_vocab_size — matches your model.py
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

    weights_path = hf_hub_download(repo_id=repo_id, filename="pytorch_model.bin", token=hf_token)
    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=False)
    state = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, tokenizer, device

try:
    with st.spinner("Loading Nexus-NMT weights..."):
        model, tokenizer, device = load_model()
except Exception as e:
    st.error(f"Could not load the model: {e}")
    st.stop()

# ==========================================
# 4. INFERENCE (Greedy decode, exact eval match)
# ==========================================
BOS_ID = tokenizer.token_to_id("<s>")
EOS_ID = tokenizer.token_to_id("</s>")
PAD_ID = tokenizer.token_to_id("<pad>")
UNK_ID = tokenizer.token_to_id("<unk>")
TAG_2AM = tokenizer.token_to_id("<2am>")
TAG_2EN = tokenizer.token_to_id("<2en>")

@torch.no_grad()
def translate(text, to_amharic=True, max_len=128):
    t0 = time.time()
    prefix = "<2am> " if to_amharic else "<2en> "

    # EXACT string prefix format used during training
    src_ids = tokenizer.encode(prefix + text).ids
    src = torch.tensor([src_ids], dtype=torch.long, device=device)

    tgt_ids = [BOS_ID]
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

        nxt = int(logits.argmax().item())
        tgt_ids.append(nxt)
        if nxt == EOS_ID:
            break

    out = tokenizer.decode(tgt_ids[1:])
    for tag in ["<s>", "</s>", "<pad>", "<unk>", "<2am>", "<2en>"]:
        out = out.replace(tag, "")
    out = out.replace("Ġ", " ").strip()
    elapsed = time.time() - t0
    return (out if out else "[Empty response]"), elapsed

# ==========================================
# 5. SESSION STATE
# ==========================================
SAMPLES = {
    "en": "Good morning. I am a student.",
    "am": "መልካም ጠዋት። እኔ ተማሪ ነኝ።",
}

if "src" not in st.session_state: st.session_state.src = "en"
if "text" not in st.session_state: st.session_state.text = SAMPLES["en"]
if "result" not in st.session_state: st.session_state.result = None
if "latency" not in st.session_state: st.session_state.latency = None
if "history" not in st.session_state: st.session_state.history = []

def swap_languages():
    prev = st.session_state.result
    st.session_state.src = "am" if st.session_state.src == "en" else "en"
    st.session_state.text = prev if prev else SAMPLES[st.session_state.src]
    st.session_state.result = None
    st.session_state.latency = None

def clear_input():
    st.session_state.text = ""
    st.session_state.result = None
    st.session_state.latency = None

def load_history(i):
    item = st.session_state.history[i]
    st.session_state.src = item["dir_src"]
    st.session_state.text = item["src"]
    st.session_state.result = item["tgt"]
    st.session_state.latency = item.get("latency")

def clear_history():
    st.session_state.history = []

# ==========================================
# 6. SIDEBAR
# ==========================================
with st.sidebar:
    st.markdown("""
    <div class="side-card">
        <div class="side-title">⚡ Model Status</div>
        <div class="side-text">Architecture <span class="side-val">NexusNMT</span></div>
        <div class="side-text">Core Params <span class="side-val">~44M</span></div>
        <div class="side-text">Total Params <span class="side-val">105.6M</span></div>
        <div class="side-text">Vocabulary <span class="side-val">40,000 BPE</span></div>
        <div class="side-text">Epoch <span class="side-val">5 / 5</span></div>
        <div class="side-text">Engine <span class="side-val" style="color:#00B4D8;">Active (CPU)</span></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="side-card">
        <div class="side-title">📊 Benchmark (10k test)</div>
        <div class="side-text">EN → AM BLEU <span class="side-val">10.29</span></div>
        <div class="side-text">AM → EN BLEU <span class="side-val">19.43</span></div>
        <div class="side-text">Decode <span class="side-val">Greedy (beam=1)</span></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="side-card">', unsafe_allow_html=True)
    st.markdown('<div class="side-title">🛠 Tools</div>', unsafe_allow_html=True)
    if st.session_state.result:
        st.download_button(
            "📥 Download translation",
            data=str(st.session_state.result),
            file_name="nexus_nmt_translation.txt",
            mime="text/plain",
            use_container_width=True,
        )
    with st.container(key="clrside"):
        st.button("🗑 Clear input", on_click=clear_input, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

# ==========================================
# 7. MAIN DASHBOARD
# ==========================================
col1, col2, col3 = st.columns([1, 8, 1])
with col2:
    st.markdown("""
    <div class="brand-wrap">
        <div class="brand-mark"></div>
        <div class="brand-name">Nexus-NMT</div>
        <div class="brand-sub">From-scratch Transformer · English ⇄ Amharic · 5 epochs</div>
    </div>
    """, unsafe_allow_html=True)

    # KPI strip
    src_is_en = st.session_state.src == "en"
    src_name = "English" if src_is_en else "Amharic"
    tgt_name = "Amharic" if src_is_en else "English"
    lat_txt = f"{st.session_state.latency:.2f}s" if st.session_state.latency else "—"
    hist_cnt = len(st.session_state.history)

    st.markdown(f"""
    <div class="kpi-row">
        <div class="kpi-card">
            <div class="kpi-label">Direction</div>
            <div class="kpi-value">{src_name} → {tgt_name}</div>
            <div class="kpi-sub">Tag: {"&lt;2am&gt;" if src_is_en else "&lt;2en&gt;"}</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Last Latency</div>
            <div class="kpi-value">{lat_txt}</div>
            <div class="kpi-sub">CPU greedy decode</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Translations</div>
            <div class="kpi-value">{hist_cnt}</div>
            <div class="kpi-sub">In this session</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Max Length</div>
            <div class="kpi-value">128 tokens</div>
            <div class="kpi-sub">40k shared BPE</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Language bar
    src_label = '<span class="dot"></span>English' if src_is_en else '<span class="dot"></span>አማርኛ'
    tgt_label = '<span class="dot"></span>አማርኛ' if src_is_en else '<span class="dot"></span>English'

    c1, c2, c3 = st.columns([4, 1.4, 4], vertical_alignment="center")
    with c1:
        st.markdown(f'<div class="lang-pill">{src_label}</div>', unsafe_allow_html=True)
    with c2:
        with st.container(key="swap"):
            st.button("⇄", on_click=swap_languages, help="Swap direction")
    with c3:
        st.markdown(f'<div class="lang-pill target">{tgt_label}</div>', unsafe_allow_html=True)

    st.write("")

    # Input / Output panels
    left, right = st.columns(2, gap="large")

    with left:
        st.markdown('<p class="panel-label">Source Text</p>', unsafe_allow_html=True)
        user_input = st.text_area(
            "Source",
            key="text",
            height=230,
            label_visibility="collapsed",
            placeholder="Type English or Amharic here...",
        )
        wc = len(user_input.split()) if user_input.strip() else 0
        cc = len(user_input)
        st.markdown(
            f'<div class="char-count">{wc} words · {cc} chars</div>',
            unsafe_allow_html=True,
        )

    with right:
        st.markdown('<p class="panel-label">Translation</p>', unsafe_allow_html=True)
        if st.session_state.result:
            st.markdown(
                f'<div class="out-panel">{html.escape(st.session_state.result)}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="out-panel empty">Translation appears here…</div>',
                unsafe_allow_html=True,
            )

    st.write("")
    _, mid, clr, _ = st.columns([0.9, 2.2, 1.1, 0.9])
    with mid:
        go = st.button("Translate", type="primary", use_container_width=True)
    with clr:
        with st.container(key="clearbtn"):
            st.button("🗑 Clear", key="main_clear", on_click=clear_input, use_container_width=True)

    # ==========================================
    # 8. TRANSLATE ACTION (FIXED INDENTATION)
    # ==========================================
    if go and user_input.strip():
        with st.spinner("Translating..."):
            result, elapsed = translate(user_input, to_amharic=src_is_en)

            st.session_state.result = result
            st.session_state.latency = elapsed

            # ✅ Duplicate guard
            if not st.session_state.history or st.session_state.history[-1]["src"] != user_input:
                st.session_state.history.append({
                    "src": user_input,
                    "tgt": result,
                    "dir_src": st.session_state.src,
                    "latency": elapsed,
                })
                if len(st.session_state.history) > 20:
                    st.session_state.history = st.session_state.history[-20:]

            st.rerun()

    # ==========================================
    # 9. RECENT TRANSLATIONS
    # ==========================================
    st.markdown('<div class="hist-title">🕘 Recent Translations</div>', unsafe_allow_html=True)
    hist = st.session_state.history

    if not hist:
        st.markdown(
            '<div class="hist-card hist-empty">✨ Your translations will appear here. Translate something to get started!</div>',
            unsafe_allow_html=True,
        )
    else:
        for i in reversed(range(max(0, len(hist) - 5), len(hist))):
            item = hist[i]
            arrow = "EN → AM" if item["dir_src"] == "en" else "AM → EN"
            lat = f"{item['latency']:.2f}s" if item.get("latency") else ""
            h_left, h_right = st.columns([9, 1], vertical_alignment="center")
            with h_left:
                st.markdown(
                    f'<div class="hist-card">'
                    f'<div class="hist-meta">{arrow} · {lat}</div>'
                    f'<div class="hist-src">{html.escape(item["src"])}</div>'
                    f'<div class="hist-tgt">{html.escape(str(item["tgt"]))}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            with h_right:
                with st.container(key=f"hist_{i}"):
                    st.button("↺", key=f"rebtn_{i}", on_click=load_history, args=(i,), help="Load again")

        _, h_mid, _ = st.columns([2, 1, 2])
        with h_mid:
            with st.container(key="clrhist"):
                st.button("Clear history", key="clear_hist", on_click=clear_history, use_container_width=True)
