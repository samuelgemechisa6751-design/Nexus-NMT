import os
from datetime import datetime

import pandas as pd
import streamlit as st
import torch
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer
from model import NexusNMT

# ============================================================
# NEXUS NMT — MODERN STREAMLIT DASHBOARD
# Keeps the existing Hugging Face model, tokenizer and greedy
# translation approach. Requires model.py in the same project.
# ============================================================

st.set_page_config(
    page_title="Nexus NMT | English ⇄ Amharic",
    page_icon="🌐",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&family=Noto+Sans+Ethiopic:wght@400;500;600;700;800&display=swap');
:root{--navy:#07172f;--blue:#1677e8;--cyan:#20c4df;--violet:#7955ed;--ink:#14233b;--muted:#687991;--line:#dce6f2}
html,body,[class*="css"],.stApp,textarea,button{font-family:Inter,"Noto Sans Ethiopic",sans-serif!important}
.stApp{background:radial-gradient(850px 420px at 90% 0%,rgba(32,196,223,.10),transparent 60%),radial-gradient(700px 420px at 5% 95%,rgba(121,85,237,.08),transparent 58%),#f3f7fc;color:var(--ink)}
header[data-testid="stHeader"]{background:transparent}#MainMenu,footer{visibility:hidden}
.block-container{max-width:1500px;padding-top:1.2rem;padding-bottom:2.2rem}
section[data-testid="stSidebar"]{background:linear-gradient(180deg,#07172f,#0b2850 60%,#07172f);border-right:1px solid rgba(32,196,223,.2)}
