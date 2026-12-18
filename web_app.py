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
)

# ==========================================
# 2. DESIGN SYSTEM
# ==========================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;500;600;700;800&family=Noto+Sans+Ethiopic:wght@400;500;600;700&display=swap');

:root {
    --ink: #0F2A2E;
    --muted: #6A7F84;
    --mist: #EAF1F2;
    --grad-start: #00B4D8;
    --grad-mid: #0077B6;
    --grad-end: #023047;
}

html, body, [class*="css"], .stApp, .stMarkdown, textarea, button {
    font-family: 'Sora', 'Noto Sans Ethiopic', sans-serif !important;
}
.stApp {
    background:
        radial-gradient(900px 520px at 8% -8%, rgba(0,180,216,0.1), transparent 60%),
        radial-gradient(760px 480px at 100% 0%, rgba(2,48,71,0.08), transparent 60%),
        var(--mist) !important;
    color: var(--ink);
}
header[data-testid="stHeader"] { background: transparent !important; }
#MainMenu, footer, [data-testid="stToolbar"] { visibility: hidden; }
.block-container { max-width: 1300px; padding-top: 2.5rem; padding-bottom: 3rem; }

.brand { display: flex; align-items: center; justify-content: center; gap: 16px; margin-bottom: 2.2rem; flex-direction: column; }
.brand-mark { width: 80px; height: 80px; border-radius: 26px; background: linear-gradient(135deg, var(--grad-start) 0%, var(--grad-mid) 50%, var(--grad-end) 100%) !important; box-shadow: 0 15px 40px -10px rgba(0, 119, 182, 0.4); position: relative; display: flex; align-items: center; justify-content: center; }
.brand-mark::after { content: ""; width: 32px; height: 32px; border-radius: 50%; background: #ffffff !important; }
.brand-name { font-weight: 800; font-size: 2.3rem; letter-spacing: -0.05em; color: #023047 !important; margin-top: 8px; }

.lang-pill { display: flex; align-items: center; justify-content: center; gap: 10px; height: 60px; border-radius: 20px; font-weight: 700; font-size: 1.05rem; border: 3px solid transparent; background: linear-gradient(#ffffff, #ffffff) padding-box, linear-gradient(90deg, #00B4D8 0%, #7B61FF 55%, #FF6FB5 100%) border-box !important; color: var(--ink); box-shadow: 0 12px 30px -10px rgba(123, 97, 255, 0.30); }
.lang-pill .dot { width: 14px; height: 14px; border-radius: 50%; background: #00B4D8 !important; }
.lang-pill.target .dot { background: #7B61FF !important; }

.st-key-swap button { width: 60px !important; height: 60px !important; min-height: 60px !important; padding: 0 !important; margin: 0 auto !important; display: flex !important; align-items: center !important; justify-content: center !important; border-radius: 50% !important; font-size: 1.5rem !important; color: #ffffff !important; background: linear-gradient(135deg, #00B4D8 0%, #7B61FF 55%, #FF6FB5 100%) !important; border: 3px solid #ffffff !important; box-shadow: 0 15px 30px -5px rgba(123, 97, 255, 0.45) !important; }

.stTextArea label { display: none; }
div[data-testid="stTextArea"] textarea {
    background: linear-gradient(135deg, #DDF6FB 0%, #E4EBFF 50%, #F4E6FF 100%) padding-box, linear-gradient(135deg, #00B4D8 0%, #7B61FF 55%, #FF6FB5 100%) border-box !important;
    border: 3px solid transparent !important; border-radius: 24px !important; box-shadow: 0 18px 40px -12px rgba(123, 97, 255, 0.35) !important;
    font-size: 1.15rem !important; color: #1B1F5E !important; padding: 24px !important;
}

.out-panel { min-height: 230px; padding: 26px; border-radius: 24px; background: linear-gradient(135deg, #00B4D8 0%, #4361EE 50%, #7B2FF7 100%) !important; border: 3px solid rgba(255, 255, 255, 0.35); color: #FFFFFF !important; box-shadow: 0 18px 40px -10px rgba(67, 97, 238, 0.55); font-size: 1.15rem; line-height: 1.7; font-weight: 500; }
.out-panel.empty { background: linear-gradient(135deg, #DDF6FB 0%, #E4EBFF 50%, #F4E6FF 100%) !important; color: #7C86C4 !important; border: 3px dashed #A99BFF !important; box-shadow: none !important; }

.stButton > button[kind="primary"] { height: 60px; border-radius: 30px !important; border: none !important; font-weight: 700; color: #ffffff !important; background: linear-gradient(90deg, var(--grad-start) 0%, var(--grad-end) 100%) !important; box-shadow: 0 15px 30px -5px rgba(2, 48, 71, 0.3) !important; }
.panel-label { font-size: 0.88rem; color: var(--muted); margin: 0 0 10px 6px; font-weight: 600; text-transform: uppercase; }

.hist-title { display: inline-block; margin: 2.2rem 0 0.9rem 6px; font-size: 1.1rem; font-weight: 800; letter-spacing: 0.05em; text-transform: uppercase; background: linear-gradient(90deg, #00B4D8 0%, #7B61FF 55%, #FF6FB5 100%); -webkit-background-clip: text; background-clip: text; color: transparent; -webkit-text-fill-color: transparent; }
.hist-card { padding: 15px 20px; border-radius: 20px; border: 3px solid transparent; background: linear-gradient(135deg, #DDF6FB 0%, #E4EBFF 50%, #F4E6FF 100%) padding-box, linear-gradient(135deg, #00B4D8 0%, #7B61FF 55%, #FF6FB5 100%) border-box; box-shadow: 0 12px 28px -12px rgba(123, 97, 255, 0.40); margin-bottom: 8px; }
.hist-meta { font-size: 0.72rem; color: #7B61FF; font-weight: 700; margin-bottom: 4px; text-transform: uppercase; letter-spacing: 0.04em; }
.hist-src { font-size: 0.92rem; color: #6A74B8; margin-bottom: 5px; overflow-wrap: anywhere; }
.hist-tgt { font-size: 1.05rem; font-weight: 700; color: #1B1F5E; overflow-wrap: anywhere; }
.hist-empty { text-align: center; padding: 26px; color: #7C86C4; font-weight: 500; background: linear-gradient(135deg, #DDF6FB 0%, #E4EBFF 50%, #F4E6FF 100%) !important; border: 3px dashed #A99BFF !important; border-radius: 20px; }

.side-card { background: rgba(255,255,255,0.82); border: 1px solid rgba(15,42,46,0.08); border-radius: 16px; padding: 14px; margin-bottom: 12px; box-shadow: 0 8px 20px -12px rgba(2,48,71,0.18); }
.side-title { font-size: 0.85rem; font-weight: 800; color: #023047; margin-bottom: 8px; }
.side-text { font-size: 0.84rem; color: var(--muted); margin-bottom: 5px; display: flex; justify-content: space-between; }
.side-val { font-weight: 700; color: #023047; }

div[class*="st-key-hist_"] .stButton > button:not([kind="primary"]) { width: 52px !important; height: 52px !important; min-height: 52px !important; padding: 0 !important; border-radius: 50% !important; border: none !important; font-size: 1.3rem !important; color: #ffffff !important; background: linear-gradient(135deg, #00B4D8 0%, #7B61FF 55%, #FF6FB5 100%) !important; box-shadow: 0 10px 22px -6px rgba(123, 97, 255, 0.55) !important; }

.st-key-clearbtn .stButton > button:not([kind="primary"]), .st-key-clrside .stButton > button:not([kind="primary"]), .st-key-clrhist .stButton > button:not([kind="primary"]) {
    border: none !important; color: #ffffff !important; font-weight: 700 !important; background: linear-gradient(135deg, #FF9E6D 0%, #FF6FB5 55%, #7B61FF 100%) !important; box-shadow: 0 14px 28px -8px rgba(255, 111, 181, 0.55) !important;
}
.st-key-clearbtn button *, .st-key-clrside button *, .st-key-clrhist button * { color: #ffffff !important; }
.st-key-clearbtn .stButton > button:not([kind="primary"]) { height: 60px !important; border-radius: 30px !important; font-size: 1.05rem !important; }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 3. MODEL LOADING
# ==========================================
hf_token = st.secrets.get("HF_TOKEN", os.environ.get("HF_TOKEN", None))

@st.cache_resource
def load_model():
    device = torch.device("cpu")
    repo_id = "samuel-nexus/nexus-nmt-en-am"

    tokenizer_path = hf_hub_download(repo_id=repo_id, filename="tokenizer.json", token=hf_token)
    tokenizer = Tokenizer.from_file(tokenizer_path)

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

    weights_path = hf_hub_download(repo_id=repo_id, filename="pytorch_model.bin", token=hf_token)
    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=False)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    else:
        model.load_state_dict(checkpoint, strict=True)

    model.eval()
    return model, tokenizer, device

try:
    with st.spinner("Loading the model..."):
        model, tokenizer, device = load_model()
except Exception as e:
    st.error(f"Could not load the model: {e}")
    st.stop()

# ==========================================
# 4. TRANSLATION LOGIC (Greedy, matches 10k eval)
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

    src_ids = tokenizer.encode(prefix + text).ids
    src_tensor = torch.tensor([src_ids], dtype=torch.long, device=device)

    tgt_ids = [BOS_ID]
    for _ in range(max_len):
        tgt_tensor = torch.tensor([tgt_ids], dtype=torch.long, device=device)
        logits = model(src_tensor, tgt_tensor)[0, -1, :].clone()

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

        next_token = int(logits.argmax().item())
        tgt_ids.append(next_token)
        if next_token == EOS_ID:
            break

    clean = tokenizer.decode(tgt_ids[1:])
    for tag in ["<s>", "</s>", "<pad>", "<unk>", "<2am>", "<2en>"]:
        clean = clean.replace(tag, "")
    clean = clean.replace("Ġ", " ").strip()
    elapsed = time.time() - t0
    return (clean if clean else "[Empty response]"), elapsed

# ==========================================
# 5. STATE & HELPERS
# ==========================================
SAMPLES = {"en": "Good morning.", "am": "መልካም ጠዋት።"}

if "src" not in st.session_state: st.session_state.src = "en"
if "text" not in st.session_state: st.session_state.text = SAMPLES["en"]
if "result" not in st.session_state: st.session_state.result = None
if "latency" not in st.session_state: st.session_state.latency = None
if "history" not in st.session_state: st.session_state.history = []

def _infer_dir(item):
    if item.get("dir_src") in ("en", "am"):
        return item["dir_src"]
    return "am" if re.search(r'[\u1200-\u137F]', item.get("src", "")) else "en"

def swap_languages():
    previous = st.session_state.result
    st.session_state.src = "am" if st.session_state.src == "en" else "en"
    st.session_state.text = previous if previous else SAMPLES[st.session_state.src]
    st.session_state.result = None
    st.session_state.latency = None

def clear_input():
    st.session_state.text = ""
    st.session_state.result = None
    st.session_state.latency = None

def load_history(i):
    item = st.session_state.history[i]
    st.session_state.src = _infer_dir(item)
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
        <div class="side-title">⚡️ Model Status</div>
        <div class="side-text">Model <span class="side-val">Nexus-NMT</span></div>
        <div class="side-text">Engine <span class="side-val" style="color: #00B4D8;">Active</span></div>
        <div class="side-text">Languages <span class="side-val">2</span></div>
        <div class="side-text">Core Params <span class="side-val">~44M</span></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="side-card">', unsafe_allow_html=True)
    st.markdown('<div class="side-title">🛠 Tools</div>', unsafe_allow_html=True)
    if st.session_state.result:
        st.download_button(
            "📥 Download TXT",
            data=str(st.session_state.result),
            file_name="translation.txt",
            mime="text/plain",
            use_container_width=True,
        )
    with st.container(key="clrside"):
        st.button("🗑 Clear Input", on_click=clear_input, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

# ==========================================
# 7. MAIN DASHBOARD
# ==========================================
col1, col2, col3 = st.columns([1, 8, 1])
with col2:
    st.markdown('<div class="brand"><div class="brand-mark"></div><div class="brand-name">Nexus-NMT</div></div>', unsafe_allow_html=True)

    src_is_en = st.session_state.src == "en"
    src_label = '<span class="dot"></span>English' if src_is_en else '<span class="dot"></span>አማርኛ'
    tgt_label = '<span class="dot"></span>አማርኛ' if src_is_en else '<span class="dot"></span>English'

    c1, c2, c3 = st.columns([4, 1.5, 4], vertical_alignment="center")
    with c1:
        st.markdown(f'<div class="lang-pill">{src_label}</div>', unsafe_allow_html=True)
    with c2:
        with st.container(key="swap"):
            st.button("⇄", on_click=swap_languages)
    with c3:
        st.markdown(f'<div class="lang-pill target">{tgt_label}</div>', unsafe_allow_html=True)

    st.write("")
    left, right = st.columns(2, gap="large")

    with left:
        st.markdown('<p class="panel-label">Source Text</p>', unsafe_allow_html=True)
        user_input = st.text_area("Input", key="text", height=230, label_visibility="collapsed")
        wc = len(user_input.split()) if user_input.strip() else 0
        cc = len(user_input)
        st.markdown(f'<div style="text-align:right;font-size:0.8rem;color:#6A7F84;margin-top:4px;">{wc} words · {cc} chars</div>', unsafe_allow_html=True)

    with right:
        st.markdown('<p class="panel-label">Translation</p>', unsafe_allow_html=True)
        out_slot = st.empty()
        if st.session_state.result:
            out_slot.markdown(f'<div class="out-panel">{html.escape(st.session_state.result)}</div>', unsafe_allow_html=True)
        else:
            out_slot.markdown('<div class="out-panel empty">Translation appears here...</div>', unsafe_allow_html=True)

    st.write("")
    _, mid, clr, _ = st.columns([0.9, 2, 1, 0.9])
    with mid:
        go = st.button("Translate", type="primary", use_container_width=True)
    with clr:
        with st.container(key="clearbtn"):
            st.button("🗑 Clear", key="main_clear", on_click=clear_input, use_container_width=True)

    if go and user_input.strip():
        with st.spinner("Translating..."):
            result, elapsed = translate(user_input, to_amharic=src_is_en)
            st.session_state.result = result
            st.session_state.latency = elapsed

            if not st.session_state.history or st.session_state.history[-1]["src"] != user_input:
                st.session_state.history.append({
                    "src": user_input,
                    "tgt": result,
                    "dir_src": st.session_state.src,
                    "latency": elapsed,
                })
                st.session_state.history = st.session_state.history[-20:]
            st.rerun()

    # ==========================================
    # 8. HISTORY (KeyError-safe)
    # ==========================================
    st.markdown('<div class="hist-title">🕘 Recent Translations</div>', unsafe_allow_html=True)
    hist = st.session_state.history
    if not hist:
        st.markdown('<div class="hist-card hist-empty">✨ Your translations will appear here. Translate something to get started!</div>', unsafe_allow_html=True)
    else:
        for i in reversed(range(max(0, len(hist) - 5), len(hist))):
            item = hist[i]
            dir_val = _infer_dir(item)
            arrow = "EN → AM" if dir_val == "en" else "AM → EN"
            lat = f"{item['latency']:.2f}s" if item.get("latency") else ""
            meta = arrow + (f" · {lat}" if lat else "")

            h_left, h_right = st.columns([9, 1], vertical_alignment="center")
            with h_left:
                st.markdown(
                    f'<div class="hist-card">'
                    f'<div class="hist-meta">{meta}</div>'
                    f'<div class="hist-src">{html.escape(item["src"])}</div>'
                    f'<div class="hist-tgt">{html.escape(str(item["tgt"]))}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            with h_right:
                with st.container(key=f"hist_{i}"):
                    st.button("↺", key=f"rebtn_{i}", on_click=load_history, args=(i,), help="Use again")

        _, h_mid, _ = st.columns([2, 1, 2])
        with h_mid:
            with st.container(key="clrhist"):
                st.button("Clear history", key="clear_hist", on_click=clear_history, use_container_width=True)
