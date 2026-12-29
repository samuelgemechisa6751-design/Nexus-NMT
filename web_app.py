import base64
import html
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Nexus-NMT | AI Translation Platform", page_icon="🌐",
                   layout="wide", initial_sidebar_state="expanded")

ROOT = Path(__file__).resolve().parent


# ---------- model ----------
REPO = "samuel-nexus/nexus-nmt-en-am"
REVISION = "61235d3f9a9ac3394922d5d8545ebea02e40cf0b"  # fixed version of weights and model code


@st.cache_resource(show_spinner="Loading the model. The first run downloads about 436 MB.")
def load_nmt_resources():
    try:
        import importlib.util
        import torch
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        def get(name):
            return hf_hub_download(REPO, name, revision=REVISION)

        spec = importlib.util.spec_from_file_location("modeling_nexus", get("modeling_nexus.py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        tok = Tokenizer.from_file(get("tokenizer.json"))
        model = module.NexusNMT()
        ckpt = torch.load(get("pytorch_model.bin"), map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt)))
        model.eval()
        return (model, tok), ""
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


RESOURCES, LOAD_ERROR = load_nmt_resources()


def translate_text(text, direction):
    text = text.strip()
    if not text:
        return "Please enter text to translate."
    if RESOURCES is None:
        return "The model did not load, so no translation was made. Open Settings to see why."
    import torch
    model, tok = RESOURCES
    try:
        tag = "<2am>" if direction == "en-am" else "<2en>"
        ids = tok.encode(f"{tag} {text}").ids  # the tokenizer adds <s> and </s>
        if len(ids) > 128:
            return "This text is too long. Please enter a shorter passage."
        src, tgt = torch.tensor([ids]), [tok.token_to_id("<s>")]
        eos = tok.token_to_id("</s>")
        with torch.inference_mode():
            for _ in range(st.session_state.get("max_len", 64)):
                nxt = int(model(src, torch.tensor([tgt]))[0, -1].argmax())
                if nxt == eos:
                    break
                tgt.append(nxt)
        return tok.decode(tgt[1:], skip_special_tokens=True).strip() or "No translation produced."
    except Exception as e:
        return f"Translation failed: {e}"


def img(svg, style):
    data = base64.b64encode(svg.encode()).decode()
    return f'<img src="data:image/svg+xml;base64,{data}" style="{style}">'


LOGO = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" fill="none" stroke-width="11" stroke-linejoin="round" stroke-linecap="round">
<defs><linearGradient id="g" x1="0" y1="0" x2="64" y2="64" gradientUnits="userSpaceOnUse"><stop stop-color="#2dd4bf"/><stop offset="1" stop-color="#2563eb"/></linearGradient></defs>
<path d="M10 54V10L54 54V10" stroke="url(#g)"/></svg>"""

MAP = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 90">
<defs><clipPath id="c"><path d="M38 6L62 10 74 8 82 22 92 34 116 42 94 66 76 72 64 84 46 80 30 84 20 66 4 52 16 40 24 18Z"/></clipPath></defs>
<g clip-path="url(#c)"><rect width="120" height="34" fill="#16a34a"/><rect y="34" width="120" height="24" fill="#facc15"/><rect y="58" width="120" height="32" fill="#dc2626"/></g>
<circle cx="58" cy="46" r="15" fill="#1d4ed8"/><path d="M58 34L65 55 47 42H69L51 55Z" fill="none" stroke="#facc15" stroke-width="1.8"/></svg>"""

BANNER = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 480 130">
<g fill="none" stroke="#fff" stroke-width="1.6">
<path d="M45 30C30 22 45 6 62 16C70 0 98 4 100 18C120 8 142 26 130 42C152 48 148 76 128 78C128 96 102 102 92 90C78 104 52 96 54 82C30 88 14 66 30 54C16 44 26 28 45 30Z"/>
<path d="M92 90V122M76 46H52V30M76 62H42M92 40V16M100 58H136M96 74H116V92M70 74V108H50"/></g>
<g fill="#fff"><circle cx="52" cy="30" r="3"/><circle cx="42" cy="62" r="3"/><circle cx="92" cy="16" r="3"/><circle cx="136" cy="58" r="3"/><circle cx="116" cy="92" r="3"/><circle cx="50" cy="108" r="3"/></g>
<rect x="66" y="40" width="40" height="34" rx="6" fill="#fff" opacity=".85"/><text x="86" y="63" font-family="Arial" font-size="17" font-weight="bold" text-anchor="middle" fill="#0284c7">AI</text>
<path d="M300 130Q380 70 480 100V130Z" fill="#0f766e" opacity=".35"/>
<g fill="#075985" opacity=".85">
<path d="M340 122V90H404V122H394V98H386V122H376V98H368V122H358V98H350V122ZM336 90H408V84H336ZM346 84Q372 46 398 84ZM370 60H374V48H370Z"/>
<path d="M430 122L434 22 440 8 446 22 450 122Z"/><path d="M458 122L468 70 478 122ZM318 122L328 86 338 122Z"/><rect x="300" y="120" width="180" height="6"/></g></svg>"""

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');
html,body,.stApp,.stApp p,.stApp button,.stApp textarea{font-family:'Inter',sans-serif}
#MainMenu,footer,[data-testid="stToolbarActions"],[data-testid="stDecoration"]{display:none}
[data-testid="stExpandSidebarButton"],[data-testid="stSidebarCollapsedControl"]{display:flex!important;visibility:visible!important;background:#063474;color:#fff;border-radius:8px}
[data-testid="stExpandSidebarButton"] *,[data-testid="stSidebarCollapsedControl"] *{color:#fff!important}
header[data-testid="stHeader"]{background:transparent}
.stApp{background:#eef5fd;color:#0f172a}
.block-container{padding:.8rem 1.1rem!important;max-width:1500px}
section[data-testid="stSidebar"]{background:linear-gradient(180deg,#05285c,#063474 55%,#021c45);}
section[data-testid="stSidebar"][aria-expanded="true"]{min-width:230px!important;max-width:230px!important}
.brand{text-align:center;color:#fff;margin:-1.5rem 0 14px}
.brand b{display:block;font-size:22px}.brand span{font-size:11px;color:#bfdbfe}
section[data-testid="stSidebar"] button{justify-content:flex-start;background:transparent;border:0;color:#e2e8f0;border-radius:10px}
section[data-testid="stSidebar"] button>div{justify-content:flex-start}
section[data-testid="stSidebar"] button:hover{background:#ffffff18;color:#fff}
section[data-testid="stSidebar"] button[kind="primary"]{background:linear-gradient(90deg,#0ea5e9,#2563eb);color:#fff}
.foot{text-align:center;color:#e0f2fe;font-size:12px;font-style:italic;font-weight:600;margin-top:28px}
.top{display:flex;justify-content:space-between;align-items:center}
.pill{background:#dcfce7;border:1px solid #86efac;color:#166534;border-radius:10px;padding:6px 14px;font-size:12px;font-weight:800}
.owner{display:flex;gap:9px;align-items:center;font-size:12px;font-weight:800;line-height:1.2}
.owner i{width:34px;height:34px;border-radius:50%;background:#2563eb;color:#fff;display:grid;place-items:center;font-style:normal}
.owner small{display:block;color:#64748b;font-weight:500}
.hero{position:relative;overflow:hidden;height:136px;border-radius:14px;padding:18px 26px;background:linear-gradient(100deg,#e0f7fa,#a5e3f5 35%,#22b8cf 65%,#10b981)}
.hero h1{margin:0;padding:0;font-size:36px;font-weight:900;color:#0b4fc4}
.hero b{display:block;font-size:16px;color:#0b1f4d}.hero em{font-size:12.5px;font-weight:600;color:#0b1f4d}
.tag{position:absolute;right:200px;top:42px;color:#fff;font-size:13px;font-weight:800;font-style:italic;line-height:1.45;text-shadow:0 1px 4px #0006}
.kpis{display:grid;grid-template-columns:repeat(6,1fr);gap:9px}
.kpi{display:flex;gap:9px;align-items:center;background:#fff;border:1px solid #cfe0fa;border-radius:11px;padding:10px;font-size:24px}
.kpi b{display:block;font-size:15px;line-height:1.2}.kpi small{display:block;font-size:9.5px;color:#475569}
.st-key-studio,.st-key-perf,.st-key-train,.st-key-arch,.st-key-hist{background:#fff;border:1px solid #d6e4fb;border-radius:13px;padding:12px 14px;box-shadow:0 3px 10px #0f172a0a}
.st-key-studio,.st-key-perf{min-height:372px}.st-key-train,.st-key-arch,.st-key-hist{min-height:238px}
.title{font-size:14.5px;font-weight:800;display:flex;justify-content:space-between}
.title span{font-size:11px;color:#2563eb}
.lbl{font-size:12px;font-weight:800}.dot{color:#2563eb}.dot.g{color:#10b981}
.stApp textarea{font-size:13px;background:#fff!important;color:#0f172a!important}
.out{height:128px;overflow:auto;border:1px solid #99e6c8;background:#ecfdf5;border-radius:9px;padding:11px;font-size:13px;white-space:pre-wrap}
.st-key-go button{background:linear-gradient(90deg,#0284f7,#22d37e);border:0;color:#fff;font-weight:800}
.arch{display:flex;align-items:center;justify-content:center;gap:6px;text-align:center;font-size:11px;font-weight:800;margin:22px 0}
.arch div{padding:14px 9px;border-radius:9px;background:#dbeafe;border:1px solid #93c5fd}
.arch .core{background:#0b2a6b;color:#fff;border:0;padding:20px 12px}.arch .dec{background:#ede9fe;border-color:#c4b5fd}
.card{background:#fff;border:1px solid #d6e4fb;border-radius:13px;padding:6px 18px 14px;margin-bottom:12px;font-size:13px;line-height:1.6;overflow-x:auto}
.card h3{font-size:15px;color:#0b4fc4;margin:0}.card table{width:100%;border-collapse:collapse}
.card td,.card th{padding:6px 8px;border:0;border-bottom:1px solid #e2e8f0;text-align:left;color:#0f172a}
.badge{background:#d1fae5;color:#047857;border-radius:9px;padding:9px;font-size:10px;font-weight:800;text-align:center}
.row{display:flex;gap:8px;align-items:center;font-size:11.5px;padding:8px 0;border-bottom:1px solid #eef2f7}
.row b{font-size:9.5px;border-radius:6px;padding:3px 7px;background:#dbeafe;color:#1d4ed8;white-space:nowrap}
.row b.am{background:#dcfce7;color:#166534}
.row span{flex:1;overflow:hidden;white-space:nowrap;text-overflow:ellipsis}.row small{color:#64748b}
@media(max-width:1100px){.kpis{grid-template-columns:repeat(3,1fr)}.tag{display:none}}
.stApp [data-testid="stMain"] button[kind="secondary"]{background:#f8fafc;color:#0f172a;border:1px solid #cbd5e1}
.stApp [data-testid="stMain"] button[kind="primary"]{background:#2563eb;color:#fff;border:0}
.stApp .st-key-go button{background:linear-gradient(90deg,#0284f7,#22d37e)!important;color:#fff!important;border:0!important}
.stApp [data-testid="stRadio"] label p{color:#0f172a!important}
.stApp [data-testid="stMain"] [data-testid="stWidgetLabel"] p{color:#0f172a!important}
.stApp textarea::placeholder{color:#64748b!important;-webkit-text-fill-color:#64748b}
</style>""", unsafe_allow_html=True)


def md(content):
    st.markdown(content, unsafe_allow_html=True)


def title(text, link=""):
    md(f'<div class="title">{text}</div>')


state = st.session_state
state.setdefault("page", "Overview")
state.setdefault("direction", "en-am")
state.setdefault("translation", "Translation will appear here...")
state.setdefault("history", [("en-am", "Hello, how are you?"), ("am-en", "ሰላም እንዴት ነህ?"),
                             ("en-am", "This is a test sentence."), ("am-en", "ኢትዮጵያ ውብ አገር ናት")])


def set_direction(value):
    state.direction = value
    state.translation = "Translation will appear here..."


def swap():
    set_direction("am-en" if state.direction == "en-am" else "en-am")


def run_translation():
    text = state.get("studio_input", "").strip()
    state.translation = translate_text(text, state.direction)
    if text:
        state.history = [(state.direction, text), *state.history][:4]


# ---------- sidebar ----------
with st.sidebar:
    md(f'<div class="brand">{img(LOGO, "width:56px")}<b>Nexus-NMT</b><span>AI Translation Platform</span></div>')
    for name, icon in [("Overview", "home"), ("Translation Studio", "swap_horiz"),
                       ("Model Analytics", "bar_chart"), ("Training Progress", "school"),
                       ("Architecture", "memory"), ("Model Comparison", "balance"),
                       ("History", "history"), ("Settings", "settings")]:
        st.button(name, key=f"nav_{name}", icon=f":material/{icon}:", use_container_width=True,
                  type="primary" if state.page == name else "secondary",
                  on_click=state.update, kwargs={"page": name})
    md(f'<div class="foot">{img(MAP, "width:105px")}<br>Bridging Languages<br>Empowering Ethiopia</div>')

# ---------- header, banner, KPIs ----------
status = "Ready" if RESOURCES else "UI Preview"
md(f'<div class="top"><div class="pill">✓ Model Status: {status}</div><div class="owner"><i>SG</i><div>Samuel Gemechisa<small>Project Owner</small></div></div></div>')
md(f'<div class="hero"><h1>Nexus-NMT</h1><b>English ⇄ Amharic Neural Machine Translation</b><em>A custom Transformer, trained from scratch</em><div class="tag">One Model.<br>Two Languages.<br>A Connected World.</div>{img(BANNER, "position:absolute;right:0;bottom:0;height:130px")}</div>')
def chart(fig, height, **yaxis):
    fig.update_layout(height=height, margin=dict(l=32, r=5, t=5, b=28),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(size=10, color="#334155"),
                      legend=dict(orientation="h", y=1.04, yanchor="bottom", x=0.15),
                      xaxis=dict(tickfont=dict(color="#334155")),
                      yaxis=dict(gridcolor="#e2e8f0", tickfont=dict(color="#334155"), **yaxis))
    st.plotly_chart(fig, use_container_width=True, theme=None, config={"displayModeBar": False})


def card(heading, body):
    md(f'<div class="card"><h3>{heading}</h3>{body}</div>')


def table(rows):
    head, *body = rows
    return ("<table><tr>" + "".join(f"<th>{c}</th>" for c in head) + "</tr>"
            + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in body)
            + "</table>")


def overview_info():
    card("What is Nexus-NMT?",
         "<p>A machine translation model for English and Amharic, in both directions. Every Transformer layer "
         "was written from scratch in PyTorch, with no pretrained weights and no fine-tuning.</p>"
         "<p><b>Research question:</b> can a small model trained from scratch compete with a large pretrained "
         "model on a low-resource language pair? On Amharic → English it scores 19.43 BLEU against 19.52 for "
         "NLLB-200-distilled-600M. On English → Amharic, NLLB is ahead (13.65 against 10.29).</p>")
    a, b = st.columns(2)
    with a:
        card("Model", table([("Item", "Value"), ("Transformer core", "~44M parameters"),
             ("Total trainable", "105.6M parameters"), ("Layers", "6 encoder, 6 decoder"),
             ("Tokenizer", "Custom 40,000-token BPE"), ("Training pairs", "2,897,258"),
             ("Epochs", "5 of 5"), ("Final validation loss", "~2.96")]))
    with b:
        card("Project", table([("Item", "Value"), ("Hardware", "Google Colab T4 GPU"),
             ("Test set", "10,000 held-out sentences, seed 42"), ("Decoding", "Greedy"),
             ("BLEU tokenizer", "sacreBLEU 13a"), ("License", "Apache 2.0"),
             ("Weights", '<a href="https://huggingface.co/samuel-nexus/nexus-nmt-en-am">Hugging Face</a>'),
             ("Code", '<a href="https://github.com/samuelgemechisa6751-design/Nexus-NMT">GitHub</a>')]))


def studio():
    en = state.direction == "en-am"
    with st.container(key="studio"):
        title("⇄ Translation Studio", "⚡ Quick Translate")
        a, b, c = st.columns([6, 1, 6])
        a.button("English → Amharic", type="primary" if en else "secondary",
                 use_container_width=True, on_click=set_direction, args=("en-am",))
        b.button("⇄", use_container_width=True, on_click=swap)
        c.button("Amharic → English", type="secondary" if en else "primary",
                 use_container_width=True, on_click=set_direction, args=("am-en",))
        a, b = st.columns(2)
        with a:
            md(f'<div class="lbl"><span class="dot">●</span> {"English" if en else "Amharic"} Text</div>')
            st.text_area("Input", key="studio_input", height=128, max_chars=1000,
                         placeholder=f"Type your {'English' if en else 'Amharic'} sentence here...",
                         label_visibility="collapsed")
        with b:
            md(f'<div class="lbl"><span class="dot g">●</span> {"Amharic" if en else "English"} Translation</div>')
            md(f'<div class="out">{html.escape(state.translation)}</div>')
        with st.container(key="go"):
            st.button("Translate", icon=":material/send:", use_container_width=True,
                      on_click=run_translation)


def kpi_cards():
    kpis = [("🧊", "105.6M", "Total Parameters"), ("📚", "5 / 5", "Training Epochs"),
            ("🏆", "19.43", "BLEU (AM → EN)"), ("🏆", "10.29", "BLEU (EN → AM)"),
            ("⚡", "2.96", "Final Val. Loss"), ("⏱️", "1 week+", "Training Time")]
    md('<div class="kpis">' + "".join(
        f'<div class="kpi">{i}<div><b>{v}</b><small>{l}</small></div></div>' for i, v, l in kpis) + "</div>")


def performance():
    with st.container(key="perf"):
        title("📊 Model Performance", "View Details →")
        metric = st.radio("Metric", ["BLEU", "chrF", "chrF++"], horizontal=True,
                          label_visibility="collapsed")
        ours, nllb = {"BLEU": ([10.29, 19.43], [13.65, 19.52]),
                      "chrF": ([28.15, 42.08], [36.41, 42.52]),
                      "chrF++": ([27.35, 41.29], [34.23, 41.70])}[metric]
        fig = go.Figure([go.Bar(name=n, x=["EN → AM", "AM → EN"], y=y, text=y,
                                textposition="outside", marker_color=col)
                         for n, y, col in [("Nexus-NMT", ours, "#1283f0"), ("NLLB-600M", nllb, "#9b6cf3")]])
        chart(fig, 265, range=[0, max(ours + nllb) * 1.2])


def training():
    with st.container(key="train"):
        title("🎓 Training Progress", "View Full Logs →")
        epochs = [f"Epoch {i}" for i in range(1, 6)]
        fig = go.Figure(go.Scatter(x=epochs, y=[3.27, 3.10, 3.02, 2.99, 2.96], name="Validation Loss",
                                   mode="lines+markers", line=dict(color="#10b981", width=2)))
        chart(fig, 180, range=[2.8, 3.4])


def architecture():
    with st.container(key="arch"):
        title("🧠 Transformer Architecture", "Learn More →")
        md('<div class="arch"><div>Encoder<br>(6 Layers)</div>→<div class="core">Nexus-NMT<br>Transformer<br>(44M Core)</div>←<div class="dec">Decoder<br>(6 Layers)</div></div><div class="badge">✓ From Scratch &nbsp; ✓ 40K BPE &nbsp; ✓ 2.9M Training Pairs</div>')


def history():
    with st.container(key="hist"):
        title("🕘 Recent Translation History", "View All →")
        md("".join(
            f'<div class="row"><b class="{"" if d == "en-am" else "am"}">{"EN → AM" if d == "en-am" else "AM → EN"}</b><span>{html.escape(t)}</span></div>'
            for d, t in state.history))


def training_details():
    card("Training details", table([("Setting", "Value"), ("Final step", "543,278"), ("Final training loss", "~3.58"),
         ("Precision", "FP32"), ("Optimizer", "AdamW (β₁ 0.9, β₂ 0.98, ε 1e-9, weight decay 0.01)"),
         ("Learning rate", "4,000-step warmup, cosine decay from 1e-4 to 1e-5"),
         ("Batch size", "32 × 2 accumulation (64 effective)"), ("Max length", "128 tokens"), ("Gradient clipping", "1.0"),
         ("Duration", "Over 1 week wall-clock, 6+ disconnects, resumed from checkpoints"),
         ("Data", "2,897,258 pairs filtered from 16.67M raw OPUS lines"),
         ("Stopping point", "Epoch 6 did not improve validation loss or BLEU")]))


def comparison():
    card("Official results", table([("Model", "Direction", "BLEU", "chrF", "chrF++", "BP"),
         ("Nexus-NMT", "EN → AM", "10.29", "28.15", "27.35", "0.983"),
         ("Nexus-NMT", "AM → EN", "19.43", "42.08", "41.29", "1.000"),
         ("NLLB-600M", "EN → AM", "13.65", "36.41", "34.23", "0.927"),
         ("NLLB-600M", "AM → EN", "19.52", "42.52", "41.70", "1.000")]))
    performance()


def settings():
    with st.container(key="hist"):
        title("⚙ Settings")
        if RESOURCES:
            st.success("The model is loaded and running on CPU.")
        else:
            st.error("The model did not load.")
            st.code(LOAD_ERROR)
        st.button("Reload model", on_click=load_nmt_resources.clear)
        st.slider("Longest translation (tokens)", 16, 128, state.get("max_len", 64), key="len_slider",
                  on_change=lambda: state.update(max_len=state.len_slider))
        st.button("Clear translation history", on_click=state.update, kwargs={"history": []})
    card("About", "<p>Project owner: Samuel Gemechisa<br>Model: Nexus-NMT, epoch 5 (step 543,278)<br>"
         "License: Apache 2.0</p>")


PAGES = {"Overview": [studio, overview_info], "Translation Studio": [studio],
         "Model Analytics": [kpi_cards, performance], "Training Progress": [training, training_details],
         "Architecture": [architecture], "Model Comparison": [comparison],
         "History": [history], "Settings": [settings]}
for section in PAGES[state.page]:
    section()
