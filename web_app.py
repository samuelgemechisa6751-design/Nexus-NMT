import os
from datetime import datetime

import pandas as pd
import streamlit as st
import torch
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer
from model import NexusNMT

# =====================================================
# NEXUS NMT — MODERN DASHBOARD
# =====================================================

st.set_page_config(
    page_title="Nexus NMT | English ⇄ Amharic",
    page_icon="🌐",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =====================================================
# MODERN CSS DESIGN
# =====================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&family=Noto+Sans+Ethiopic:wght@400;500;600;700;800&display=swap');

:root {
    --navy: #07172f;
    --blue: #1677e8;
    --cyan: #20c4df;
    --violet: #7955ed;
    --ink: #14233b;
    --muted: #687991;
    --line: #dce6f2;
}

html, body, [class*="css"], .stApp {
    font-family: Inter, "Noto Sans Ethiopic", sans-serif !important;
}

.stApp {
    background:
        radial-gradient(850px 420px at 90% 0%, rgba(32,196,223,.10), transparent 60%),
        radial-gradient(700px 420px at 5% 95%, rgba(121,85,237,.08), transparent 58%),
        #f3f7fc;
    color: var(--ink);
}

header[data-testid="stHeader"] {
    background: transparent;
}

#MainMenu, footer {
    visibility: hidden;
}

.block-container {
    max-width: 1500px;
    padding-top: 1.2rem;
    padding-bottom: 2.2rem;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #07172f, #0b2850 60%, #07172f);
    border-right: 1px solid rgba(32,196,223,.2);
}

section[data-testid="stSidebar"] > div {
    padding-top: 1.2rem;
}

section[data-testid="stSidebar"] * {
    color: #eaf4ff;
}

.side-logo {
    width: 58px;
    height: 58px;
    border-radius: 18px;
    margin: 0 auto 10px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 30px;
    background: linear-gradient(135deg, #0ea5e9, #7655ed);
    box-shadow: 0 10px 30px #20c4df40;
}

.side-brand {
    text-align: center;
    font-size: 1.25rem;
    font-weight: 900;
}

.side-brand span {
    color: #42d7ed;
}

.side-tag {
    text-align: center;
    color: #a9c5e7;
    font-size: .68rem;
    line-height: 1.5;
    margin: 4px 0 18px;
}

.side-note {
    background: #ffffff12;
    border: 1px solid #7dd3fc33;
    border-radius: 14px;
    padding: 12px;
    margin-top: 16px;
    font-size: .76rem;
}

.hero {
    border-radius: 22px;
    padding: 24px 28px;
    margin-bottom: 16px;
    color: white;
    background:
        radial-gradient(circle at 84% 18%, #22d3ee44, transparent 24%),
        radial-gradient(circle at 72% 100%, #7c3aed55, transparent 35%),
        linear-gradient(115deg, #07172f, #10396c 58%, #174c91);
    border: 1px solid #7dd3fc55;
    box-shadow: 0 14px 34px #0e284f24;
}

.hero-kicker {
    color: #8deafa;
    font-size: .72rem;
    font-weight: 800;
    letter-spacing: .12em;
    text-transform: uppercase;
}

.hero h1 {
    color: #fff;
    font-size: clamp(2rem, 4vw, 3.2rem);
    line-height: 1.05;
    margin: 5px 0 8px;
    letter-spacing: -.055em;
    font-weight: 900;
}

.hero h1 span {
    color: #51d9ee;
}

.hero-sub {
    color: #e0edff;
    font-size: .94rem;
    font-weight: 600;
}

.hero-meta {
    color: #b9d2f2;
    font-size: .76rem;
    margin-top: 8px;
}

.section-title {
    font-size: 1.05rem;
    font-weight: 850;
    color: #102440;
    margin: 12px 0 4px;
}

.section-caption {
    color: var(--muted);
    font-size: .78rem;
    margin: 0 0 12px;
}

.metric-card {
    min-height: 110px;
    background: #fff;
    border: 1px solid var(--line);
    border-radius: 16px;
    padding: 13px;
    box-shadow: 0 5px 16px #122c4e0b;
}

.metric-icon {
    font-size: 1.1rem;
}

.metric-label {
    color: #6b7a90;
    font-size: .66rem;
    font-weight: 750;
    text-transform: uppercase;
    letter-spacing: .04em;
}

.metric-value {
    color: #102440;
    font-size: 1.32rem;
    font-weight: 900;
    letter-spacing: -.03em;
}

.metric-help {
    color: #2580bf;
    font-size: .67rem;
    font-weight: 650;
}

div[data-testid="stTextArea"] textarea {
    background: #f8fbff !important;
    border: 1px solid #cbd9e9 !important;
    border-radius: 13px !important;
    color: #102440 !important;
    font-size: 1rem !important;
    min-height: 145px !important;
    padding: 13px !important;
}

.stButton > button {
    border-radius: 11px !important;
    font-weight: 750 !important;
    border: 1px solid #d4dfed !important;
    min-height: 40px;
}

.stButton > button[kind="primary"] {
    background: linear-gradient(
        100deg,
        #087fc8,
        #2869e8 55%,
        #7955ed
    ) !important;
    border: 0 !important;
    color: white !important;
    box-shadow: 0 7px 18px #2869e833;
}

div[data-testid="stMetric"] {
    background: white;
    border: 1px solid var(--line);
    border-radius: 14px;
    padding: 12px;
}

.footer {
    text-align: center;
    color: #718096;
    font-size: .72rem;
    padding: 16px 0 4px;
}

@media(max-width: 900px) {
    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }

    .hero {
        padding: 20px;
    }
}
</style>
""", unsafe_allow_html=True)

# =====================================================
# MODEL LOADING
# =====================================================

HF_TOKEN = st.secrets.get(
    "HF_TOKEN",
    os.environ.get("HF_TOKEN")
)

REPO_ID = "samuel-nexus/nexus-nmt-en-am"


@st.cache_resource(show_spinner=False)
def load_model():

    device = torch.device("cpu")

    tok_path = hf_hub_download(
        REPO_ID,
        "tokenizer.json",
        token=HF_TOKEN
    )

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

    weights_path = hf_hub_download(
        REPO_ID,
        "pytorch_model.bin",
        token=HF_TOKEN
    )

    checkpoint = torch.load(
        weights_path,
        map_location="cpu",
        weights_only=False
    )

    if (
        isinstance(checkpoint, dict)
        and "model_state_dict" in checkpoint
    ):
        state = checkpoint["model_state_dict"]
    else:
        state = checkpoint

    model.load_state_dict(state, strict=True)
    model.eval()

    return model, tokenizer, device


try:
    with st.spinner("Loading Nexus NMT Epoch 5..."):
        model, tokenizer, device = load_model()

except Exception as exc:
    st.error(f"Could not load Nexus NMT: {exc}")
    st.info(
        "Check model.py and the Hugging Face model files. "
        "The model constructor and checkpoint format must "
        "match your original training code."
    )
    st.stop()


# =====================================================
# TOKENIZER SPECIAL TOKENS
# =====================================================

BOS_ID = tokenizer.token_to_id("<s>")
EOS_ID = tokenizer.token_to_id("</s>")
PAD_ID = tokenizer.token_to_id("<pad>")
UNK_ID = tokenizer.token_to_id("<unk>")
TAG_2AM = tokenizer.token_to_id("<2am>")
TAG_2EN = tokenizer.token_to_id("<2en>")


# =====================================================
# TRANSLATION FUNCTION
# =====================================================

@torch.no_grad()
def translate_text(text, to_amharic=True, max_len=128):

    prefix = "<2am> " if to_amharic else "<2en> "

    src_ids = tokenizer.encode(prefix + text).ids

    src = torch.tensor(
        [src_ids],
        dtype=torch.long,
        device=device
    )

    tgt_ids = [BOS_ID]

    for _ in range(max_len):

        tgt = torch.tensor(
            [tgt_ids],
            dtype=torch.long,
            device=device
        )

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

        next_id = int(logits.argmax().item())

        tgt_ids.append(next_id)

        if next_id == EOS_ID:
            break

    output = tokenizer.decode(tgt_ids[1:])

    for tag in [
        "<s>",
        "</s>",
        "<pad>",
        "<unk>",
        "<2am>",
        "<2en>"
    ]:
        output = output.replace(tag, "")

    output = output.replace("Ġ", " ").strip()

    return output if output else "[Empty]"


# =====================================================
# VERIFIED PROJECT RESULTS
# =====================================================

VAL_LOSS = [
    3.27,
    3.10,
    3.02,
    2.99,
    2.96
]

BLEU_AM_EN = 19.43
BLEU_EN_AM = 10.29

CHRF_AM_EN = 42.08
CHRF_EN_AM = 28.15

CHRFPP_AM_EN = 41.29
CHRFPP_EN_AM = 27.35

EXAMPLES = [
    (
        "Hello, how are you?",
        "ሰላም፣ እንዴት ነህ?"
    ),
    (
        "Ethiopia is a beautiful country.",
        "ኢትዮጵያ ውብ ሀገር ናት።"
    ),
    (
        "This book is very good.",
        "ይህ መጽሐፍ በጣም ጥሩ ነው።"
    ),
    (
        "Thank you very much!",
        "እጅግ አመሰግናለሁ!"
    ),
]


# =====================================================
# SESSION STATE
# =====================================================

defaults = {
    "page": "Dashboard",
    "direction": "EN → AM",
    "source": "",
    "output": "",
    "history": [],
}

for key, default in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = default


# =====================================================
# REUSABLE COMPONENTS
# =====================================================

def hero():

    st.markdown("""
    <div class="hero">

        <div class="hero-kicker">
            BIDIRECTIONAL NEURAL MACHINE TRANSLATION
        </div>

        <h1>
            Nexus <span>NMT</span>
        </h1>

        <div class="hero-sub">
            English ⇄ Amharic · A custom Transformer
            trained from scratch
        </div>

        <div class="hero-meta">
            One model. Two languages. Connecting people. 🇪🇹
        </div>

    </div>
    """, unsafe_allow_html=True)


def metric(icon, label, value, detail):

    st.markdown(f"""
    <div class="metric-card">

        <div class="metric-icon">{icon}</div>

        <div class="metric-label">
            {label}
        </div>

        <div class="metric-value">
            {value}
        </div>

        <div class="metric-help">
            {detail}
        </div>

    </div>
    """, unsafe_allow_html=True)


def do_translate(source_text):

    if not source_text.strip():
        st.warning("Enter a sentence before translating.")
        return

    to_am = st.session_state.direction == "EN → AM"

    with st.spinner("Nexus NMT is translating..."):

        result = translate_text(
            source_text.strip(),
            to_amharic=to_am
        )

    st.session_state.output = result

    st.session_state.history.insert(
        0,
        {
            "Time": datetime.now().strftime(
                "%Y-%m-%d %H:%M"
            ),
            "Direction": st.session_state.direction,
            "Source": source_text.strip(),
            "Translation": result,
        }
    )

    st.session_state.history = (
        st.session_state.history[:50]
    )


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown("""
    <div class="side-logo">🧠</div>

    <div class="side-brand">
        Nexus <span>NMT</span>
    </div>

    <div class="side-tag">
        Bridging languages,<br>
        connecting people
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    st.radio(
        "Navigation",
        [
            "Dashboard",
            "Translate",
            "Analytics",
            "Model details",
            "Examples",
            "History",
            "About"
        ],
        key="page",
        label_visibility="collapsed"
    )

    st.markdown("""
    <div class="side-note">

        <b style="color:#8deafa">
            ● MODEL STATUS
        </b>

        <br>

        <b style="font-size:1rem">
            Epoch 5 complete
        </b>

        <br>

        <span style="color:#b8cbe4">
            Final checkpoint · Step 543,278
        </span>

    </div>

    <div style="
        text-align:center;
        font-size:1.7rem;
        margin-top:18px;
    ">
        🇪🇹
    </div>

    <div style="
        text-align:center;
        color:#a9c5e7;
        font-size:.68rem;
    ">
        Built for multilingual Ethiopia
    </div>
    """, unsafe_allow_html=True)


page = st.session_state.page


# =====================================================
# DASHBOARD PAGE
# =====================================================

if page == "Dashboard":

    hero()

    cols = st.columns(5)

    items = [
        (
            "🧠",
            "Total parameters",
            "105.6M",
            "44M Transformer core"
        ),
        (
            "⚙️",
            "Model dimension",
            "512",
            "8 heads · 6 + 6 layers"
        ),
        (
            "🗂️",
            "Vocabulary",
            "40,000",
            "Shared BPE tokenizer"
        ),
        (
            "🏁",
            "Training",
            "5 / 5",
            "Fully trained"
        ),
        (
            "🔢",
            "Final step",
            "543,278",
            "Pure FP32"
        ),
    ]

    for col, item in zip(cols, items):

        with col:
            metric(*item)

    st.markdown(
        '<div class="section-title">'
        'Translation workspace</div>'
        '<div class="section-caption">'
        'Translate in either direction with your '
        'trained Epoch 5 checkpoint.'
        '</div>',
        unsafe_allow_html=True
    )

    cdir1, cdir2, _ = st.columns([1, 1, 3])

    with cdir1:

        if st.button(
            "🇬🇧 English → Amharic",
            use_container_width=True,
            type=(
                "primary"
                if st.session_state.direction == "EN → AM"
                else "secondary"
            )
        ):

            st.session_state.direction = "EN → AM"
            st.session_state.output = ""
            st.rerun()

    with cdir2:

        if st.button(
            "🇪🇹 Amharic → English",
            use_container_width=True,
            type=(
                "primary"
                if st.session_state.direction == "AM → EN"
                else "secondary"
            )
        ):

            st.session_state.direction = "AM → EN"
            st.session_state.output = ""
            st.rerun()

    left, right = st.columns(2, gap="large")

    with left:

        if st.session_state.direction == "EN → AM":
            st.markdown("**🇬🇧 English source**")
        else:
            st.markdown("**🇪🇹 Amharic source**")

        source = st.text_area(
            "Source text",
            key="source",
            height=155,
            placeholder="Type or paste your sentence...",
            label_visibility="collapsed"
        )

    with right:

        if st.session_state.direction == "EN → AM":
            st.markdown("**🇪🇹 Amharic translation**")
        else:
            st.markdown("**🇬🇧 English translation**")

        if st.session_state.output:

            st.text_area(
                "Translation output",
                value=st.session_state.output,
                height=155,
                disabled=True,
                label_visibility="collapsed"
            )

        else:

            st.markdown("""
            <div style="
                height:155px;
                border:1px dashed #b9cbe0;
                border-radius:13px;
                background:white;
                display:flex;
                align-items:center;
                justify-content:center;
                color:#8392a8;
            ">
                Your translation will appear here
            </div>
            """, unsafe_allow_html=True)

    b1, b2, b3 = st.columns([1.5, 1, 4])

    with b1:

        if st.button(
            "🚀 Translate",
            type="primary",
            use_container_width=True
        ):

            do_translate(source)
            st.rerun()

    with b2:

        if st.button(
            "Clear",
            use_container_width=True
        ):

            st.session_state.source = ""
            st.session_state.output = ""
            st.rerun()

    with b3:

        if st.session_state.output:

            st.download_button(
                "Download translation",
                st.session_state.output,
                "nexus_translation.txt",
                "text/plain"
            )

    # PERFORMANCE SECTION

    st.markdown(
        '<div class="section-title">'
        'Verified model performance</div>',
        unsafe_allow_html=True
    )

    m1, m2, m3 = st.columns(3)

    with m1:

        st.metric(
            "Amharic → English BLEU",
            "19.43"
        )

        st.caption(
            "chrF 42.08 · chrF++ 41.29"
        )

    with m2:

        st.metric(
            "English → Amharic BLEU",
            "10.29"
        )

        st.caption(
            "chrF 28.15 · chrF++ 27.35"
        )

    with m3:

        st.metric(
            "Final validation loss",
            "2.96",
            delta="-0.31 from Epoch 1"
        )

        st.caption(
            "3.27 at Epoch 1 → 2.96 at Epoch 5"
        )

    st.caption(
        "BLEU is a score, not a percentage. "
        "Evaluation: 10,000 held-out sentences, "
        "greedy decoding (beam=1), sacreBLEU 13a."
    )


# =====================================================
# TRANSLATION PAGE
# =====================================================

elif page == "Translate":

    hero()

    st.markdown(
        '<div class="section-title">'
        'Translation studio</div>',
        unsafe_allow_html=True
    )

    direction = st.radio(
        "Direction",
        ["EN → AM", "AM → EN"],
        horizontal=True,
        index=(
            0
            if st.session_state.direction == "EN → AM"
            else 1
        )
    )

    st.session_state.direction = direction

    a, b = st.columns(2)

    with a:

        source = st.text_area(
            "Source text",
            height=230,
            placeholder="Enter text to translate..."
        )

    with b:

        st.text_area(
            "Translation",
            value=st.session_state.output,
            height=230,
            disabled=True
        )

    if st.button(
        "🚀 Translate text",
        type="primary"
    ):

        do_translate(source)
        st.rerun()

    if st.session_state.output:

        st.download_button(
            "Download result",
            st.session_state.output,
            "nexus_translation.txt",
            "text/plain"
        )


# =====================================================
# ANALYTICS PAGE
# =====================================================

elif page == "Analytics":

    hero()

    st.markdown(
        '<div class="section-title">'
        'Evaluation and training analytics</div>',
        unsafe_allow_html=True
    )

    st.info(
        "Only supplied measurements are plotted. "
        "Per-epoch training-loss values were not provided, "
        "so this page does not invent them."
    )

    loss = pd.DataFrame(
        {
            "Validation loss": VAL_LOSS
        },
        index=[
            f"Epoch {i}"
            for i in range(1, 6)
        ]
    )

    st.markdown("**Validation loss by epoch**")

    st.line_chart(
        loss,
        height=260
    )

    comparison = pd.DataFrame(
        {
            "Nexus NMT": [19.43, 10.29],
            "NLLB-600M": [19.52, 13.65]
        },
        index=["AM → EN", "EN → AM"]
    )

    st.markdown(
        "**BLEU comparison against "
        "NLLB-200-distilled-600M**"
    )

    st.bar_chart(
        comparison,
        height=260
    )

    st.dataframe(
        comparison,
        use_container_width=True
    )

    st.markdown("**Full evaluation metrics**")

    st.dataframe(
        pd.DataFrame({
            "Direction": ["AM → EN", "EN → AM"],
            "BLEU": [19.43, 10.29],
            "chrF": [42.08, 28.15],
            "chrF++": [41.29, 27.35],
            "BP": [1.000, 0.983],
        }),
        hide_index=True,
        use_container_width=True
    )


# =====================================================
# MODEL DETAILS PAGE
# =====================================================

elif page == "Model details":

    hero()

    st.markdown(
        '<div class="section-title">'
        'Architecture and training configuration</div>',
        unsafe_allow_html=True
    )

    a, b = st.columns(2)

    with a:

        st.markdown("#### Architecture")

        st.write({
            "Architecture": "Encoder–decoder Transformer",
            "Encoder / decoder layers": "6 / 6",
            "Model dimension": 512,
            "Attention heads": 8,
            "Feed-forward dimension": 2048,
            "Tokenizer": "40,000-token shared BPE",
            "Core parameters": "≈44M",
            "Total trainable parameters": "105.6M",
        })

    with b:

        st.markdown("#### Training")

        st.write({
            "Epochs": "5 / 5",
            "Final step": "543,278",
            "Precision": "FP32",
            "Validation loss": 2.96,
            "Training loss": 3.58,
            "Optimizer": "AdamW",
            "Betas": "(0.9, 0.98)",
            "Epsilon": "1e-9",
            "Weight decay": 0.01,
            "LR schedule": "4K warmup + cosine decay",
            "Peak / minimum LR": "1e-4 / 1e-5",
            "Effective batch size": 64,
            "Max sequence length": 128,
            "Gradient clipping": 1.0,
            "Hardware": "Colab T4 · 15 GB VRAM",
        })

    st.markdown("#### Dataset and evaluation")

    st.write("""
    - 2,897,258 cleaned English–Amharic sentence pairs,
      filtered from 16.67M raw OPUS lines.
    - 10,000-sentence held-out test set (seed 42).
    - Greedy decoding (beam=1), sacreBLEU 13a.
    - Epoch 5 selected after Epoch 6 did not improve
      validation loss or 10k BLEU.
    """)


# =====================================================
# EXAMPLES PAGE
# =====================================================

elif page == "Examples":

    hero()

    st.markdown(
        '<div class="section-title">'
        'Quick examples</div>',
        unsafe_allow_html=True
    )

    for i, (en, am) in enumerate(EXAMPLES):

        with st.container():

            ca, cb, cc = st.columns([1, 1, 0.8])

            with ca:

                st.markdown("**🇬🇧 English**")
                st.write(en)

            with cb:

                st.markdown("**🇪🇹 Amharic**")
                st.write(am)

            with cc:

                if st.button(
                    "Use English text",
                    key=f"example_{i}"
                ):

                    st.session_state.direction = "EN → AM"
                    st.session_state.source = en
                    st.session_state.output = ""
                    st.session_state.page = "Dashboard"
                    st.rerun()


# =====================================================
# HISTORY PAGE
# =====================================================

elif page == "History":

    hero()

    st.markdown(
        '<div class="section-title">'
        'Recent translations</div>',
        unsafe_allow_html=True
    )

    if st.session_state.history:

        frame = pd.DataFrame(
            st.session_state.history
        )

        st.dataframe(
            frame,
            hide_index=True,
            use_container_width=True
        )

        st.download_button(
            "Download history CSV",
            frame.to_csv(index=False).encode("utf-8-sig"),
            "nexus_history.csv",
            "text/csv"
        )

        if st.button("Clear history"):

            st.session_state.history = []
            st.rerun()

    else:

        st.info(
            "Translations you run in this session "
            "will appear here."
        )


# =====================================================
# ABOUT PAGE
# =====================================================

elif page == "About":

    hero()

    st.markdown("""
    ### About Nexus NMT

    Nexus NMT is a bidirectional English–Amharic
    neural machine translation model.

    It uses a custom encoder–decoder Transformer
    implemented in PyTorch and trained from scratch,
    rather than fine-tuning pretrained weights.

    - **105.6M** total trainable parameters
    - **2.9M** cleaned parallel sentence pairs
    - **5** completed epochs
    - Final checkpoint at step **543,278**
    - Public evaluation on **10,000** held-out sentences

    [Hugging Face model](https://huggingface.co/samuel-nexus/nexus-nmt-en-am)

    [GitHub](https://github.com/samuelgemechisa6751-design/Nexus-NMT)

    [Live demo](https://nexus-nmt-app.streamlit.app)
    """)


# =====================================================
# FOOTER
# =====================================================

st.markdown("""
<div class="footer">
    NEXUS NMT · English ⇄ Amharic · Epoch 5
    · Step 543,278 · Built with PyTorch and Streamlit · 🇪🇹
</div>
""", unsafe_allow_html=True)
