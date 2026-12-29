import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="Nexus-NMT | AI Translation Platform",
    page_icon="N",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    .stApp {
        background: #f0f6fc;
    }

    .block-container {
        padding: 1rem 1.5rem !important;
        max-width: 1600px;
    }

    /* ---------------- LEFT SIDEBAR ---------------- */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #031b3d 0%, #042a5c 50%, #021938 100%) !important;
        border-right: 1px solid rgba(255,255,255,0.08);
        min-width: 280px !important;
        max-width: 280px !important;
    }

    section[data-testid="stSidebar"] > div:first-child {
        padding: 1rem 0.85rem !important;
    }

    .side-brand {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 4px 6px 14px 6px;
        border-bottom: 1px solid rgba(255,255,255,0.1);
        margin-bottom: 12px;
    }
    .side-logo {
        width: 48px;
        height: 48px;
        border-radius: 12px;
        background: linear-gradient(135deg, #22d3ee, #2563eb);
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 26px;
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

    /* Sidebar Navigation */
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

    /* Model Information Box in Sidebar (moved from dashboard face) */
    .sidebar-model-info {
        margin-top: 16px;
        padding: 12px;
        border-radius: 12px;
        background: rgba(15, 23, 42, 0.72);
        border: 1px solid rgba(56, 189, 248, 0.3);
    }
    .sidebar-model-title {
        font-size: 11px;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        color: #38bdf8 !important;
        margin-bottom: 8px;
        text-align: center;
    }
    .sidebar-metric-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 6px 0;
        border-bottom: 1px solid rgba(255,255,255,0.08);
        font-size: 12px;
    }
    .sidebar-metric-row:last-child {
        border-bottom: none;
    }
    .sidebar-metric-label {
        color: #94a3b8 !important;
        font-weight: 600;
    }
    .sidebar-metric-val {
        color: #f8fafc !important;
        font-weight: 800;
    }

    .sidebar-footer {
        margin-top: 16px;
        padding: 10px;
        border-radius: 10px;
        background: rgba(30, 64, 175, 0.35);
        border: 1px solid rgba(59, 130, 246, 0.35);
        text-align: center;
        font-size: 11px;
        font-weight: 700;
        color: #bae6fd !important;
        line-height: 1.4;
    }

    /* ---------------- TOP HEADER BAR ---------------- */
    .top-bar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 8px 16px;
        border-radius: 12px;
        background: #e0f2fe;
        border: 1px solid #bae6fd;
        margin-bottom: 12px;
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
        background: #0f172a;
        color: #ffffff !important;
        padding: 4px 12px 4px 6px;
        border-radius: 999px;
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
        color: #ffffff !important;
    }
    .owner-role {
        font-size: 10px;
        color: #94a3b8 !important;
    }

    /* ---------------- BANNER ---------------- */
    .nexus-banner {
        position: relative;
        overflow: hidden;
        border-radius: 16px;
        padding: 20px 26px;
        background: linear-gradient(110deg, #dbeafe 0%, #bfdbfe 45%, #38bdf8 75%, #0284c7 100%);
        border: 1px solid #93c5fd;
        box-shadow: 0 6px 20px rgba(37, 99, 235, 0.12);
        margin-bottom: 14px;
        min-height: 135px;
    }
    .nexus-banner h1 {
        font-size: 28px;
        font-weight: 900;
        color: #1d4ed8;
        margin: 0 0 6px 0;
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
        top: 45%;
        transform: translateY(-50%);
        text-align: right;
        font-size: 13px;
        font-weight: 800;
        font-style: italic;
        color: #ffffff;
        text-shadow: 0 2px 6px rgba(0,0,0,0.3);
        line-height: 1.35;
    }

    /* ---------------- CARDS & PANELS ---------------- */
    .panel-card {
        background: #ffffff;
        border-radius: 16px;
        padding: 16px 18px;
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
        font-size: 14px;
        padding: 10px 16px;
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
        padding: 14px 8px;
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
</style>
""", unsafe_allow_html=True)

# ================= LEFT SIDEBAR =================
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

    nav_items = [
        ("Overview", True),
        ("Translation Studio", False),
        ("Model Analytics", False),
        ("Training Progress", False),
        ("Architecture", False),
        ("Model Comparison", False),
        ("History", False),
        ("Settings", False),
    ]
    for label, active in nav_items:
        st.button(
            label,
            key=f"side_{label}",
            use_container_width=True,
            type="primary" if active else "secondary"
        )

    # All model info moved from dashboard face to under left sidebar
    st.markdown("""
    <div class="sidebar-model-info">
        <div class="sidebar-model-title">Model Information</div>
        <div class="sidebar-metric-row">
            <span class="sidebar-metric-label">Total Parameters</span>
            <span class="sidebar-metric-val">105.6M</span>
        </div>
        <div class="sidebar-metric-row">
            <span class="sidebar-metric-label">Training Epochs</span>
            <span class="sidebar-metric-val">5 / 5</span>
        </div>
        <div class="sidebar-metric-row">
            <span class="sidebar-metric-label">BLEU (AM → EN)</span>
            <span class="sidebar-metric-val">19.43</span>
        </div>
        <div class="sidebar-metric-row">
            <span class="sidebar-metric-label">BLEU (EN → AM)</span>
            <span class="sidebar-metric-val">10.29</span>
        </div>
        <div class="sidebar-metric-row">
            <span class="sidebar-metric-label">Final Val. Loss</span>
            <span class="sidebar-metric-val">2.96</span>
        </div>
        <div class="sidebar-metric-row">
            <span class="sidebar-metric-label">Training Time</span>
            <span class="sidebar-metric-val">8h+</span>
        </div>
    </div>

    <div class="sidebar-footer">
        Bridging Languages<br>Empowering Ethiopia
    </div>
    """, unsafe_allow_html=True)

# ================= MAIN DASHBOARD =================

# 1. Top Header Bar
st.markdown("""
<div class="top-bar">
    <div class="status-pill">✓ Model Status: Ready</div>
    <div class="owner-box">
        <div class="owner-avatar">SG</div>
        <div>
            <div class="owner-name">Samuel Gemechisa</div>
            <div class="owner-role">Project Owner</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# 2. Banner (Metric cards removed from face of dashboard and moved to sidebar)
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
</div>
""", unsafe_allow_html=True)

# 3. Main Row: Translation Studio (left) + Model Performance (right)
col_studio, col_perf = st.columns([1.35, 1])

with col_studio:
    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.markdown('<div class="panel-title">Translation Studio <span style="font-size:12px;color:#2563eb;">Quick Translate</span></div>', unsafe_allow_html=True)

    if "direction" not in st.session_state:
        st.session_state.direction = "en-am"

    d1, d2 = st.columns(2)
    with d1:
        if st.button("English → Amharic", use_container_width=True,
                     type="primary" if st.session_state.direction == "en-am" else "secondary"):
            st.session_state.direction = "en-am"
    with d2:
        if st.button("Amharic → English", use_container_width=True,
                     type="primary" if st.session_state.direction == "am-en" else "secondary"):
            st.session_state.direction = "am-en"

    in_col, swap_col, out_col = st.columns([5, 1, 5])

    with in_col:
        in_label = "English Text" if st.session_state.direction == "en-am" else "Amharic Text"
        st.markdown(f'<div class="box-label">{in_label}</div>', unsafe_allow_html=True)
        input_text = st.text_area(
            "",
            placeholder="Type your English sentence here...",
            max_chars=1000,
            height=115,
            key="studio_input",
            label_visibility="collapsed"
        )

    with swap_col:
        st.markdown("<div style='height:24px;'></div>", unsafe_allow_html=True)
        if st.button("⇄", use_container_width=True):
            st.session_state.direction = "am-en" if st.session_state.direction == "en-am" else "en-am"
            st.rerun()

    with out_col:
        out_label = "Amharic Translation" if st.session_state.direction == "en-am" else "English Translation"
        st.markdown(f'<div class="box-label">{out_label}</div>', unsafe_allow_html=True)
        if "translation" not in st.session_state:
            st.session_state.translation = "Translation will appear here..."
        st.markdown(f'<div class="output-box">{st.session_state.translation}</div>', unsafe_allow_html=True)

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
    b1, b2, b3 = st.columns([3, 1, 1])
    with b1:
        translate_clicked = st.button("Translate", use_container_width=True, type="primary")
    with b2:
        clear_clicked = st.button("Clear", use_container_width=True)
    with b3:
        download_clicked = st.button("Download", use_container_width=True)

    if clear_clicked:
        st.session_state.translation = "Translation will appear here..."
        st.rerun()

    if translate_clicked:
        if input_text.strip():
            st.session_state.translation = (
                f"[Amharic Translation]: {input_text.strip()}"
                if st.session_state.direction == "en-am"
                else f"[English Translation]: {input_text.strip()}"
            )
        else:
            st.session_state.translation = "Please enter text to translate."
        st.rerun()

    if download_clicked and st.session_state.translation:
        st.download_button(
            "Save Translation",
            data=st.session_state.translation,
            file_name="nexus-nmt-translation.txt",
            mime="text/plain"
        )
    st.markdown('</div>', unsafe_allow_html=True)

with col_perf:
    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.markdown('<div class="panel-title">Model Performance <span style="font-size:12px;color:#2563eb;">View Details →</span></div>', unsafe_allow_html=True)

    perf_df = pd.DataFrame({
        "Direction": ["EN → AM", "AM → EN"],
        "Nexus-NMT": [10.29, 19.43],
        "NLLB-600M": [13.65, 19.52]
    }).set_index("Direction")

    st.bar_chart(perf_df, height=220)
    st.markdown('</div>', unsafe_allow_html=True)

# 4. Bottom Row: Training Progress + Transformer Architecture + Recent Translations
col_train, col_arch, col_hist = st.columns([1, 1.1, 1])

with col_train:
    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.markdown('<div class="panel-title">Training Progress <span style="font-size:12px;color:#2563eb;">View Full Logs →</span></div>', unsafe_allow_html=True)

    train_df = pd.DataFrame({
        "Epoch": ["Epoch 1", "Epoch 2", "Epoch 3", "Epoch 4", "Epoch 5"],
        "Training Loss": [4.6, 3.5, 3.3, 3.25, 3.2],
        "Validation Loss": [3.5, 3.2, 2.9, 2.8, 2.7]
    }).set_index("Epoch")

    st.line_chart(train_df, height=170)
    st.markdown('</div>', unsafe_allow_html=True)

with col_arch:
    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.markdown('<div class="panel-title">Transformer Architecture <span style="font-size:12px;color:#2563eb;">Learn More →</span></div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="arch-box">
        <div class="arch-node">Encoder<br>(6 Layers)</div>
        <div class="arch-core">Nexus-NMT<br>Transformer<br>(4M+ Core)</div>
        <div class="arch-node">Decoder<br>(6 Layers)</div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

with col_hist:
    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.markdown('<div class="panel-title">Recent Translation History <span style="font-size:12px;color:#2563eb;">View All →</span></div>', unsafe_allow_html=True)

    st.markdown("""
    <div style="font-size:13px;line-height:1.9;color:#0f172a;">
        <div><strong>EN → AM</strong> · Hello, how are you? <span style="float:right;color:#64748b;font-size:11px;">2m ago</span></div>
        <div><strong>AM → EN</strong> · ሰላም ነህ? <span style="float:right;color:#64748b;font-size:11px;">5m ago</span></div>
        <div><strong>EN → AM</strong> · This is a test sentence. <span style="float:right;color:#64748b;font-size:11px;">7m ago</span></div>
        <div><strong>AM → EN</strong> · ኢትዮጵያ ውብ አገር ናት <span style="float:right;color:#64748b;font-size:11px;">9m ago</span></div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)
