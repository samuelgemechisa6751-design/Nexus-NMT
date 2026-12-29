import streamlit as st

st.set_page_config(
    page_title="Nexus NMT | English ⇄ Amharic",
    page_icoimport streamlit as st

st.set_page_config(
    page_title="Nexus NMT | English ⇄ Amharic",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Keep sidebar visible; only hide default top padding/menu
st.markdown("""
<style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    .stApp {
        background: linear-gradient(180deg, #eef6ff 0%, #f8fbff 60%, #e6f2ff 100%);
    }

    .block-container {
        padding-top: 1rem !important;
        padding-bottom: 1rem !important;
        max-width: 1450px;
    }

    /* Make sure sidebar is always visible and styled */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #071936 0%, #0a254d 60%, #06152c 100%) !important;
        color: #ffffff !important;
        border-right: 1px solid rgba(255,255,255,0.12);
        min-width: 270px !important;
        max-width: 270px !important;
        visibility: visible !important;
        transform: none !important;
        left: 0 !important;
    }

    [data-testid="stSidebar"] > div:first-child {
        padding: 0.5rem 0.9rem !important;
    }

    /* Brand / Brain Symbol */
    .brand-box {
        text-align: center;
        padding: 12px 0 18px 0;
    }
    .brand-circle {
        width: 82px;
        height: 82px;
        margin: 0 auto 12px;
        border-radius: 50%;
        background: radial-gradient(circle at 30% 30%, #60a5fa, #1d4ed8 65%, #1e1b4b);
        display: flex;
        align-items: center;
        justify-content: center;
        box-shadow: 0 0 26px rgba(59, 130, 246, 0.65);
        font-size: 40px;
    }
    .brand-title {
        font-size: 22px;
        font-weight: 800;
        color: #ffffff !important;
        margin: 0;
    }
    .brand-title span {
        color: #38bdf8 !important;
    }
    .brand-sub {
        font-size: 11px;
        color: #cbd5e1 !important;
        margin-top: 6px;
        line-height: 1.45;
    }

    /* Sidebar Navigation */
    .nav-item {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 11px 15px;
        border-radius: 12px;
        color: #cbd5e1 !important;
        font-size: 14px;
        font-weight: 600;
        margin-bottom: 7px;
    }
    .nav-item.active {
        background: linear-gradient(90deg, #2563eb, #7c3aed);
        color: #ffffff !important;
        box-shadow: 0 4px 14px rgba(37, 99, 235, 0.35);
    }
    .dot {
        width: 10px;
        height: 10px;
        border-radius: 50%;
        background: #475569;
        display: inline-block;
    }
    .nav-item.active .dot {
        background: #ffffff;
    }

    /* Epoch Info Card */
    .epoch-card {
        margin-top: 22px;
        padding: 14px;
        border-radius: 14px;
        background: rgba(15, 23, 42, 0.75);
        border: 1px solid rgba(250, 204, 21, 0.4);
        text-align: center;
    }
    .epoch-status {
        color: #facc15 !important;
        font-weight: 800;
        font-size: 13px;
    }
    .epoch-step {
        color: #e2e8f0 !important;
        font-size: 12px;
        margin-top: 4px;
        line-height: 1.35;
    }
    .flag-bar {
        margin-top: 16px;
        height: 11px;
        border-radius: 6px;
        background: linear-gradient(90deg, #078930 33%, #fcdd09 33% 66%, #da121a 66%);
    }

    /* ---------------- TOP STATUS BAR ---------------- */
    .top-bar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 10px 18px;
        border-radius: 14px;
        background: linear-gradient(90deg, #e0f2fe 0%, #f0f9ff 50%, #dbeafe 100%);
        border: 1px solid #bae6fd;
        box-shadow: 0 3px 10px rgba(37, 99, 235, 0.08);
        margin-bottom: 16px;
    }
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 6px 14px;
        border-radius: 999px;
        background: linear-gradient(90deg, #dcfce7, #bbf7d0);
        color: #166534 !important;
        font-weight: 800;
        font-size: 13px;
        border: 1px solid #86efac;
    }
    .owner-box {
        display: flex;
        align-items: center;
        gap: 10px;
        background: #0f172a;
        color: #ffffff !important;
        padding: 6px 14px 6px 8px;
        border-radius: 999px;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.18);
    }
    .owner-avatar {
        width: 32px;
        height: 32px;
        border-radius: 50%;
        background: linear-gradient(135deg, #38bdf8, #6366f1);
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 12px;
        font-weight: 800;
        color: #ffffff;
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

    /* ---------------- MAIN BANNER ---------------- */
    .nexus-banner {
        position: relative;
        overflow: hidden;
        border-radius: 18px;
        padding: 26px 30px;
        background:
            radial-gradient(circle at 62% 32%, #ffffff 0%, #ffffff 4%, transparent 5%),
            linear-gradient(180deg, #bae6fd 0%, #dbeafe 42%, #86efac 43%, #22c55e 100%);
        border: 1px solid #93c5fd;
        box-shadow: 0 8px 24px rgba(37, 99, 235, 0.12);
        min-height: 175px;
        margin-bottom: 18px;
    }
    .nexus-banner h1 {
        font-size: 34px;
        font-weight: 900;
        background: linear-gradient(90deg, #1d4ed8, #7c3aed);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0 0 10px 0;
    }
    .banner-sub1 {
        font-size: 17px;
        font-weight: 800;
        color: #0f172a;
    }
    .banner-sub2 {
        font-size: 13px;
        font-weight: 600;
        color: #1e293b;
        margin-top: 4px;
    }
    .banner-tagline {
        position: absolute;
        right: 26px;
        top: 46%;
        transform: translateY(-50%);
        text-align: right;
        font-size: 13px;
        font-weight: 800;
        font-style: italic;
        color: #ffffff;
        text-shadow: 0 2px 6px rgba(0,0,0,0.35);
        line-height: 1.35;
    }
    .banner-flag {
        position: absolute;
        right: 20px;
        bottom: 14px;
        width: 130px;
        height: 12px;
        border-radius: 6px;
        background: linear-gradient(90deg, #078930 33%, #fcdd09 33% 66%, #da121a 66%);
        box-shadow: 0 2px 6px rgba(0,0,0,0.2);
    }

    /* ---------------- BUTTONS & INPUTS ---------------- */
    div.stButton > button {
        border-radius: 14px;
        font-weight: 700;
        font-size: 15px;
        padding: 12px 20px;
        border: 1px solid #cbd5e1;
        background: #f8fafc;
        color: #0f172a;
        transition: all 0.2s;
    }
    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #0284c7, #6366f1) !important;
        color: #ffffff !important;
        border: none !important;
        box-shadow: 0 6px 18px rgba(59, 130, 246, 0.35) !important;
    }
    .box-label {
        font-weight: 800;
        font-size: 14px;
        color: #0f172a;
        margin-bottom: 6px;
    }
    .stTextArea textarea {
        border-radius: 14px !important;
        border: 1.5px solid #cbd5e1 !important;
        background: #f8fafc !important;
        font-size: 15px !important;
        padding: 14px !important;
        color: #0f172a !important;
    }
    .output-box {
        min-height: 140px;
        border-radius: 14px;
        border: 1.5px solid #cbd5e1;
        padding: 14px;
        font-size: 15px;
        background: #f1f5f9;
        color: #0f172a;
        white-space: pre-wrap;
    }
</style>
""", unsafe_allow_html=True)

# ================= LEFT SIDEBAR =================
with st.sidebar:
    st.markdown("""
    <div class="brand-box">
        <div class="brand-circle">🧠</div>
        <div class="brand-title">Nexus <span>NMT</span></div>
        <div class="brand-sub">Bridging Languages,<br>Connecting People</div>
    </div>
    """, unsafe_allow_html=True)

    nav_items = [
        ("Dashboard", True),
        ("⇄ Translate", False),
        ("Analytics", False),
        ("Model Info", False),
        ("Examples", False),
        ("History", False),
        ("Settings", False),
        ("About", False),
    ]
    nav_html = ""
    for label, active in nav_items:
        cls = "nav-item active" if active else "nav-item"
        nav_html += f'<div class="{cls}"><span class="dot"></span>{label}</div>'
    st.markdown(nav_html, unsafe_allow_html=True)

    st.markdown("""
    <div class="epoch-card">
        <div class="epoch-status">Epoch 5 Completed ✓</div>
        <div class="epoch-step">Step: 543,278<br>Fully Trained</div>
    </div>
    <div class="flag-bar"></div>
    """, unsafe_allow_html=True)

# ================= MAIN AREA =================

# 1. Top Status Bar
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

# 2. Main Banner
st.markdown("""
<div class="nexus-banner">
    <h1>Nexus NMT</h1>
    <div class="banner-sub1">English ⇄ Amharic Neural Machine Translation</div>
    <div class="banner-sub2">A custom Transformer, trained from scratch</div>
    <div class="banner-tagline">
        One Model.<br>
        Two Languages.<br>
        A Connected World.
    </div>
    <div class="banner-flag"></div>
</div>
""", unsafe_allow_html=True)

# 3. Direction Toggle
if "direction" not in st.session_state:
    st.session_state.direction = "en-am"

col_dir1, col_dir2 = st.columns(2)
with col_dir1:
    if st.button("🌐 English → Amharic", use_container_width=True,
                 type="primary" if st.session_state.direction == "en-am" else "secondary"):
        st.session_state.direction = "en-am"
with col_dir2:
    if st.button("⇄ Amharic → English", use_container_width=True,
                 type="primary" if st.session_state.direction == "am-en" else "secondary"):
        st.session_state.direction = "am-en"

# 4. Translation Grid
col_in, col_swap, col_out = st.columns([5, 1, 5])

with col_in:
    in_label = "GB English Text" if st.session_state.direction == "en-am" else "ET Amharic Text"
    placeholder = "Type your English sentence here..." if st.session_state.direction == "en-am" else "Type your Amharic sentence here..."
    st.markdown(f'<div class="box-label">{in_label}</div>', unsafe_allow_html=True)
    input_text = st.text_area("", placeholder=placeholder, max_chars=200, height=140, key="input_text", label_visibility="collapsed")
    st.caption(f"{len(input_text)}/200")

with col_swap:
    st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
    if st.button("⇄", use_container_width=True):
        st.session_state.direction = "am-en" if st.session_state.direction == "en-am" else "en-am"
        st.rerun()

with col_out:
    out_label = "ET Amharic Translation" if st.session_state.direction == "en-am" else "GB English Translation"
    st.markdown(f'<div class="box-label">{out_label}</div>', unsafe_allow_html=True)
    if "translation" not in st.session_state:
        st.session_state.translation = "Translation will appear here..."
    st.markdown(f'<div class="output-box">{st.session_state.translation}</div>', unsafe_allow_html=True)

# 5. Action Row (No "Try: Hello, how are you?")
st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)
col_a, col_b, col_c, col_d = st.columns([1.5, 2.5, 1.5, 1.5])

with col_b:
    translate_clicked = st.button("Translate", use_container_width=True, type="primary")

with col_c:
    clear_clicked = st.button("🗑 Clear", use_container_width=True)

with col_d:
    download_clicked = st.button("⬇ Download", use_container_width=True)

if clear_clicked:
    st.session_state.translation = "Translation will appear here..."
    st.rerun()

if translate_clicked:
    if input_text.strip():
        if st.session_state.direction == "en-am":
            st.session_state.translation = f"[Amharic Translation]: {input_text.strip()}"
        else:
            st.session_state.translation = f"[English Translation]: {input_text.strip()}"
    else:
        st.session_state.translation = "Please enter text to translate."
    st.rerun()

if download_clicked and st.session_state.translation:
    st.download_button(
        label="Click to save file",
        data=st.session_state.translation,
        file_name="nexus-nmt-translation.txt",
        mime="text/plain"
    )n="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    .stApp {
        background: linear-gradient(180deg, #eef6ff 0%, #f8fbff 60%, #e6f2ff 100%);
    }

    .block-container {
        padding-top: 1rem !important;
        padding-bottom: 1rem !important;
        max-width: 1450px;
    }

    /* ---------------- FORCE SIDEBAR VISIBLE & STYLED ---------------- */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #071936 0%, #0a254d 60%, #06152c 100%) !important;
        color: #ffffff !important;
        border-right: 1px solid rgba(255,255,255,0.12);
        min-width: 270px !important;
        max-width: 270px !important;
        display: block !important;
        visibility: visible !important;
        padding-top: 1rem !important;
    }

    section[data-testid="stSidebar"] > div {
        padding: 0.5rem 0.8rem !important;
    }

    /* Brand / Brain Symbol */
    .brand-box {
        text-align: center;
        padding: 12px 0 18px 0;
    }
    .brand-circle {
        width: 82px;
        height: 82px;
        margin: 0 auto 12px;
        border-radius: 50%;
        background: radial-gradient(circle at 30% 30%, #60a5fa, #1d4ed8 65%, #1e1b4b);
        display: flex;
        align-items: center;
        justify-content: center;
        box-shadow: 0 0 26px rgba(59, 130, 246, 0.65);
        font-size: 40px;
    }
    .brand-title {
        font-size: 22px;
        font-weight: 800;
        color: #ffffff !important;
        margin: 0;
    }
    .brand-title span {
        color: #38bdf8 !important;
    }
    .brand-sub {
        font-size: 11px;
        color: #cbd5e1 !important;
        margin-top: 6px;
        line-height: 1.45;
    }

    /* Sidebar Navigation */
    .nav-item {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 11px 15px;
        border-radius: 12px;
        color: #cbd5e1 !important;
        font-size: 14px;
        font-weight: 600;
        margin-bottom: 7px;
    }
    .nav-item.active {
        background: linear-gradient(90deg, #2563eb, #7c3aed);
        color: #ffffff !important;
        box-shadow: 0 4px 14px rgba(37, 99, 235, 0.35);
    }
    .dot {
        width: 10px;
        height: 10px;
        border-radius: 50%;
        background: #475569;
        display: inline-block;
    }
    .nav-item.active .dot {
        background: #ffffff;
    }

    /* Epoch Info Card */
    .epoch-card {
        margin-top: 22px;
        padding: 14px;
        border-radius: 14px;
        background: rgba(15, 23, 42, 0.75);
        border: 1px solid rgba(250, 204, 21, 0.4);
        text-align: center;
    }
    .epoch-status {
        color: #facc15 !important;
        font-weight: 800;
        font-size: 13px;
    }
    .epoch-step {
        color: #e2e8f0 !important;
        font-size: 12px;
        margin-top: 4px;
        line-height: 1.35;
    }
    .flag-bar {
        margin-top: 16px;
        height: 11px;
        border-radius: 6px;
        background: linear-gradient(90deg, #078930 33%, #fcdd09 33% 66%, #da121a 66%);
    }

    /* ---------------- TOP STATUS BAR ---------------- */
    .top-bar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 10px 18px;
        border-radius: 14px;
        background: linear-gradient(90deg, #e0f2fe 0%, #f0f9ff 50%, #dbeafe 100%);
        border: 1px solid #bae6fd;
        box-shadow: 0 3px 10px rgba(37, 99, 235, 0.08);
        margin-bottom: 16px;
    }
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 6px 14px;
        border-radius: 999px;
        background: linear-gradient(90deg, #dcfce7, #bbf7d0);
        color: #166534 !important;
        font-weight: 800;
        font-size: 13px;
        border: 1px solid #86efac;
    }
    .owner-box {
        display: flex;
        align-items: center;
        gap: 10px;
        background: #0f172a;
        color: #ffffff !important;
        padding: 6px 14px 6px 8px;
        border-radius: 999px;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.18);
    }
    .owner-avatar {
        width: 32px;
        height: 32px;
        border-radius: 50%;
        background: linear-gradient(135deg, #38bdf8, #6366f1);
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 12px;
        font-weight: 800;
        color: #ffffff;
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

    /* ---------------- MAIN BANNER ---------------- */
    .nexus-banner {
        position: relative;
        overflow: hidden;
        border-radius: 18px;
        padding: 26px 30px;
        background:
            radial-gradient(circle at 62% 32%, #ffffff 0%, #ffffff 4%, transparent 5%),
            linear-gradient(180deg, #bae6fd 0%, #dbeafe 42%, #86efac 43%, #22c55e 100%);
        border: 1px solid #93c5fd;
        box-shadow: 0 8px 24px rgba(37, 99, 235, 0.12);
        min-height: 175px;
        margin-bottom: 18px;
    }
    .nexus-banner h1 {
        font-size: 34px;
        font-weight: 900;
        background: linear-gradient(90deg, #1d4ed8, #7c3aed);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0 0 10px 0;
    }
    .banner-sub1 {
        font-size: 17px;
        font-weight: 800;
        color: #0f172a;
    }
    .banner-sub2 {
        font-size: 13px;
        font-weight: 600;
        color: #1e293b;
        margin-top: 4px;
    }
    .banner-tagline {
        position: absolute;
        right: 26px;
        top: 46%;
        transform: translateY(-50%);
        text-align: right;
        font-size: 13px;
        font-weight: 800;
        font-style: italic;
        color: #ffffff;
        text-shadow: 0 2px 6px rgba(0,0,0,0.35);
        line-height: 1.35;
    }
    .banner-flag {
        position: absolute;
        right: 20px;
        bottom: 14px;
        width: 130px;
        height: 12px;
        border-radius: 6px;
        background: linear-gradient(90deg, #078930 33%, #fcdd09 33% 66%, #da121a 66%);
        box-shadow: 0 2px 6px rgba(0,0,0,0.2);
    }

    /* ---------------- BUTTONS & INPUTS ---------------- */
    div.stButton > button {
        border-radius: 14px;
        font-weight: 700;
        font-size: 15px;
        padding: 12px 20px;
        border: 1px solid #cbd5e1;
        background: #f8fafc;
        color: #0f172a;
        transition: all 0.2s;
    }
    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #0284c7, #6366f1) !important;
        color: #ffffff !important;
        border: none !important;
        box-shadow: 0 6px 18px rgba(59, 130, 246, 0.35) !important;
    }
    .box-label {
        font-weight: 800;
        font-size: 14px;
        color: #0f172a;
        margin-bottom: 6px;
    }
    .stTextArea textarea {
        border-radius: 14px !important;
        border: 1.5px solid #cbd5e1 !important;
        background: #f8fafc !important;
        font-size: 15px !important;
        padding: 14px !important;
        color: #0f172a !important;
    }
    .output-box {
        min-height: 140px;
        border-radius: 14px;
        border: 1.5px solid #cbd5e1;
        padding: 14px;
        font-size: 15px;
        background: #f1f5f9;
        color: #0f172a;
        white-space: pre-wrap;
    }
</style>
""", unsafe_allow_html=True)

# ================= LEFT SIDEBAR (FULL INFO) =================
with st.sidebar:
    st.markdown("""
    <div class="brand-box">
        <div class="brand-circle">🧠</div>
        <div class="brand-title">Nexus <span>NMT</span></div>
        <div class="brand-sub">Bridging Languages,<br>Connecting People</div>
    </div>
    """, unsafe_allow_html=True)

    nav_items = [
        ("Dashboard", True),
        ("⇄ Translate", False),
        ("Analytics", False),
        ("Model Info", False),
        ("Examples", False),
        ("History", False),
        ("Settings", False),
        ("About", False),
    ]
    nav_html = ""
    for label, active in nav_items:
        cls = "nav-item active" if active else "nav-item"
        nav_html += f'<div class="{cls}"><span class="dot"></span>{label}</div>'
    st.markdown(nav_html, unsafe_allow_html=True)

    st.markdown("""
    <div class="epoch-card">
        <div class="epoch-status">Epoch 5 Completed ✓</div>
        <div class="epoch-step">Step: 543,278<br>Fully Trained</div>
    </div>
    <div class="flag-bar"></div>
    """, unsafe_allow_html=True)

# ================= MAIN AREA =================

# 1. Top Status Bar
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

# 2. Main Banner
st.markdown("""
<div class="nexus-banner">
    <h1>Nexus NMT</h1>
    <div class="banner-sub1">English ⇄ Amharic Neural Machine Translation</div>
    <div class="banner-sub2">A custom Transformer, trained from scratch</div>
    <div class="banner-tagline">
        One Model.<br>
        Two Languages.<br>
        A Connected World.
    </div>
    <div class="banner-flag"></div>
</div>
""", unsafe_allow_html=True)

# 3. Direction Toggle
if "direction" not in st.session_state:
    st.session_state.direction = "en-am"

col_dir1, col_dir2 = st.columns(2)
with col_dir1:
    if st.button("🌐 English → Amharic", use_container_width=True,
                 type="primary" if st.session_state.direction == "en-am" else "secondary"):
        st.session_state.direction = "en-am"
with col_dir2:
    if st.button("⇄ Amharic → English", use_container_width=True,
                 type="primary" if st.session_state.direction == "am-en" else "secondary"):
        st.session_state.direction = "am-en"

# 4. Translation Grid
col_in, col_swap, col_out = st.columns([5, 1, 5])

with col_in:
    in_label = "🇬🇧 English Text" if st.session_state.direction == "en-am" else "🇪🇹 Amharic Text"
    placeholder = "Type your English sentence here..." if st.session_state.direction == "en-am" else "Type your Amharic sentence here..."
    st.markdown(f'<div class="box-label">{in_label}</div>', unsafe_allow_html=True)
    input_text = st.text_area("", placeholder=placeholder, max_chars=200, height=140, key="input_text", label_visibility="collapsed")
    st.caption(f"{len(input_text)}/200")

with col_swap:
    st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
    if st.button("⇄", use_container_width=True):
        st.session_state.direction = "am-en" if st.session_state.direction == "en-am" else "en-am"
        st.rerun()

with col_out:
    out_label = "🇪🇹 Amharic Translation" if st.session_state.direction == "en-am" else "🇬🇧 English Translation"
    st.markdown(f'<div class="box-label">{out_label}</div>', unsafe_allow_html=True)
    if "translation" not in st.session_state:
        st.session_state.translation = "Translation will appear here..."
    st.markdown(f'<div class="output-box">{st.session_state.translation}</div>', unsafe_allow_html=True)

# 5. Action Row (No "Try: Hello, how are you?")
st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)
col_a, col_b, col_c, col_d = st.columns([1.5, 2.5, 1.5, 1.5])

with col_b:
    translate_clicked = st.button("Translate", use_container_width=True, type="primary")

with col_c:
    clear_clicked = st.button("🗑 Clear", use_container_width=True)

with col_d:
    download_clicked = st.button("⬇ Download", use_container_width=True)

if clear_clicked:
    st.session_state.translation = "Translation will appear here..."
    st.rerun()

if translate_clicked:
    if input_text.strip():
        if st.session_state.direction == "en-am":
            st.session_state.translation = f"[Amharic Translation]: {input_text.strip()}"
        else:
            st.session_state.translation = f"[English Translation]: {input_text.strip()}"
    else:
        st.session_state.translation = "Please enter text to translate."
    st.rerun()

if download_clicked and st.session_state.translation:
    st.download_button(
        label="Click to save file",
        data=st.session_state.translation,
        file_name="nexus-nmt-translation.txt",
        mime="text/plain"
    )
