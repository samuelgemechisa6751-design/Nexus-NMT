import os
import html
import urllib.parse
import torch
import streamlit as st
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer
from model import NexusNMT

# ============================================================
# 1. PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="Nexus NMT | English ⇄ Amharic",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# 2. RICH DAYTIME ADDIS ABABA + MESKEL SQUARE MONUMENT SVG HERO
# ============================================================
HERO_SVG = """
<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1600 260' preserveAspectRatio='xMidYMid slice'>
  <defs>
    <linearGradient id='sky' x1='0' y1='0' x2='0' y2='1'>
      <stop offset='0%' stop-color='#1E90FF'/>
      <stop offset='45%' stop-color='#6EC6FF'/>
      <stop offset='100%' stop-color='#E8F7FF'/>
    </linearGradient>
    <linearGradient id='mtn' x1='0' y1='0' x2='1' y2='1'>
      <stop offset='0%' stop-color='#3B7EA8'/>
      <stop offset='100%' stop-color='#76B5D8'/>
    </linearGradient>
    <linearGradient id='mtn2' x1='0' y1='0' x2='1' y2='1'>
      <stop offset='0%' stop-color='#2E6B94'/>
      <stop offset='100%' stop-color='#64A4CA'/>
    </linearGradient>
    <linearGradient id='grass' x1='0' y1='0' x2='0' y2='1'>
      <stop offset='0%' stop-color='#43A047'/>
      <stop offset='100%' stop-color='#1B5E20'/>
    </linearGradient>
    <linearGradient id='mon' x1='0' y1='0' x2='1' y2='0'>
      <stop offset='0%' stop-color='#CBD5E1'/>
      <stop offset='50%' stop-color='#F8FAFC'/>
      <stop offset='100%' stop-color='#94A3B8'/>
    </linearGradient>
  </defs>
  <rect width='1600' height='260' fill='url(#sky)'/>
  <!-- fluffy clouds -->
  <ellipse cx='260' cy='42' rx='105' ry='22' fill='#FFFFFF' opacity='0.90'/>
  <ellipse cx='335' cy='32' rx='75' ry='18' fill='#FFFFFF' opacity='0.94'/>
  <ellipse cx='515' cy='58' rx='85' ry='17' fill='#FFFFFF' opacity='0.80'/>
  <ellipse cx='1150' cy='38' rx='120' ry='24' fill='#FFFFFF' opacity='0.90'/>
  <ellipse cx='1245' cy='28' rx='80' ry='18' fill='#FFFFFF' opacity='0.95'/>
  <!-- Entoto mountain range -->
  <polygon points='360,185 620,62 890,185' fill='url(#mtn)' opacity='0.90'/>
  <polygon points='700,190 1040,48 1360,190' fill='url(#mtn2)' opacity='0.94'/>
  <polygon points='1080,195 1340,92 1600,195' fill='url(#mtn)' opacity='0.78'/>
  <!-- Addis Ababa buildings -->
  <rect x='780' y='120' width='24' height='60' fill='#CBD5E1'/>
  <rect x='808' y='104' width='32' height='76' fill='#F1F5F9'/>
  <rect x='844' y='114' width='26' height='66' fill='#E2E8F0'/>
  <rect x='874' y='92' width='36' height='88' fill='#F8FAFC'/>
  <rect x='914' y='124' width='28' height='56' fill='#CBD5E1'/>
  <rect x='1040' y='106' width='30' height='74' fill='#E2E8F0'/>
  <rect x='1074' y='86' width='40' height='94' fill='#F1F5F9'/>
  <rect x='1118' y='112' width='26' height='68' fill='#CBD5E1'/>
  <rect x='1150' y='98' width='34' height='82' fill='#F8FAFC'/>
  <!-- Meskel Square Obelisk Monument -->
  <rect x='978' y='52' width='20' height='128' fill='url(#mon)'/>
  <polygon points='988,18 974,60 1002,60' fill='#94A3B8'/>
  <rect x='958' y='166' width='60' height='16' fill='#94A3B8'/>
  <rect x='966' y='160' width='44' height='8' fill='#CBD5E1'/>
  <!-- Greenery park -->
  <path d='M0,182 Q380,148 780,176 T1600,170 L1600,260 L0,260 Z' fill='url(#grass)'/>
  <!-- trees -->
  <circle cx='700' cy='168' r='20' fill='#2E7D32'/>
  <circle cx='728' cy='174' r='15' fill='#388E3C'/>
  <circle cx='1018' cy='170' r='18' fill='#2E7D32'/>
  <circle cx='1042' cy='176' r='14' fill='#388E3C'/>
</svg>
"""
HERO_BG_URL = "data:image/svg+xml;utf8," + urllib.parse.quote(HERO_SVG)

# ============================================================
# 3. BOTTOM SKYLINE + WAVE SILHOUETTE SVG
# ============================================================
BOTTOM_SVG = """
<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1600 60' preserveAspectRatio='none'>
  <defs>
    <linearGradient id='fw' x1='0' y1='0' x2='1' y2='0'>
      <stop offset='0%' stop-color='#06163A'/>
      <stop offset='45%' stop-color='#0A3B82'/>
      <stop offset='80%' stop-color='#0E4DA4'/>
      <stop offset='100%' stop-color='#3B82F6'/>
    </linearGradient>
  </defs>
  <path d='M0,34 C260,16 520,46 820,26 C1120,8 1380,42 1600,20 L1600,60 L0,60 Z' fill='url(#fw)'/>
  <g fill='#06163A' opacity='0.85'>
    <rect x='1080' y='22' width='16' height='30'/>
    <rect x='1100' y='14' width='20' height='38'/>
    <rect x='1124' y='26' width='14' height='26'/>
    <rect x='1142' y='10' width='18' height='42'/>
    <rect x='1164' y='24' width='16' height='28'/>
    <rect x='1200' y='16' width='22' height='36'/>
    <rect x='1226' y='28' width='14' height='24'/>
    <rect x='1260' y='12' width='18' height='40'/>
    <polygon points='1269,0 1263,12 1275,12'/>
  </g>
</svg>
"""
BOTTOM_SVG_URL = "data:image/svg+xml;utf8," + urllib.parse.quote(BOTTOM_SVG)

# ============================================================
# 4. FINAL CSS
# ============================================================
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&family=Noto+Sans+Ethiopic:wght@400;600;700;800&display=swap');

html, body, [class*="css"], .stApp, .stMarkdown, textarea, button, input, select {{
    font-family: 'Inter', 'Noto Sans Ethiopic', sans-serif !important;
}}
.stApp {{
    background:
        radial-gradient(900px 480px at 90% 0%, rgba(56, 189, 248, 0.15), transparent 55%),
        radial-gradient(700px 420px at 8% 100%, rgba(124, 58, 237, 0.10), transparent 55%),
        #EAF3FC !important;
    color: #0F172A !important;
}}
header[data-testid="stHeader"] {{ background: transparent !important; height: 0 !important; }}
#MainMenu, footer, [data-testid="stToolbar"] {{ visibility: hidden !important; }}
.block-container {{
    max-width: 100% !important;
    padding-top: 0.3rem !important;
    padding-bottom: 0.3rem !important;
    padding-left: 0.8rem !important;
    padding-right: 0.8rem !important;
}}

/* ================= SIDEBAR ================= */
section[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, #06163A 0%, #082456 52%, #051432 100%) !important;
    border-right: 1px solid rgba(56, 189, 248, 0.28) !important;
    width: 212px !important;
    min-width: 212px !important;
    display: block !important;
    visibility: visible !important;
    transform: none !important;
}}
section[data-testid="stSidebar"] > div:first-child {{
    padding-top: 0.45rem !important;
    padding-left: 0.5rem !important;
    padding-right: 0.5rem !important;
}}
.side-brand-wrap {{ text-align: center; padding-bottom: 4px; margin-bottom: 3px; }}
.side-brain {{
    width: 62px; height: 62px; margin: 0 auto 4px auto;
    border-radius: 50%;
    background: radial-gradient(circle at 35% 30%, #38BDF8, #6366F1 55%, #1E1B4B 100%);
    display: flex; align-items: center; justify-content: center;
    font-size: 1.8rem;
    box-shadow: 0 0 24px rgba(56, 189, 248, 0.85);
    border: 2px solid rgba(125, 211, 252, 0.90);
}}
.side-brand-name {{ font-size: 1.06rem; font-weight: 900; color: #FFFFFF; }}
.side-brand-name span {{ color: #38BDF8; }}
.side-brand-sub {{ font-size: 0.56rem; color: #93C5FD; font-weight: 600; line-height: 1.18; margin-top: 2px; }}

/* COMPLETELY HIDE SIDEBAR RADIO CIRCLES (ALL STREAMLIT CLOUD DOM VARIANTS) */
section[data-testid="stSidebar"] input[type="radio"] {{ display: none !important; }}
section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child {{ display: none !important; }}
section[data-testid="stSidebar"] div[data-baseweb="radio"] > div:first-child {{ display: none !important; }}
section[data-testid="stSidebar"] div[data-testid="stRadio"] label > div:first-child {{ display: none !important; }}
section[data-testid="stSidebar"] div[role="radiogroup"] > label::before {{ display: none !important; }}
section[data-testid="stSidebar"] div[role="radiogroup"] > label > span:first-child {{ display: none !important; }}

section[data-testid="stSidebar"] div[role="radiogroup"] {{ gap: 3px !important; }}
section[data-testid="stSidebar"] div[role="radiogroup"] label {{
    background: transparent !important;
    border-radius: 9px !important;
    padding: 5px 8px !important;
    color: #CBD5E1 !important;
    font-weight: 600 !important;
    font-size: 0.73rem !important;
    border: 1px solid transparent !important;
    margin-left: 0 !important;
}}
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {{
    background: linear-gradient(90deg, #0284C7 0%, #2563EB 65%, #4F46E5 100%) !important;
    color: #FFFFFF !important;
    border: 1px solid rgba(125, 211, 252, 0.82) !important;
    box-shadow: 0 5px 14px rgba(37, 99, 235, 0.55) !important;
}}
section[data-testid="stSidebar"] div[role="radiogroup"] label p {{
    color: inherit !important;
    font-size: 0.73rem !important;
}}

/* Sidebar epoch + flag */
.side-epoch-box {{
    margin-top: 5px; padding: 6px 8px; border-radius: 10px;
    background: linear-gradient(135deg, rgba(245,158,11,0.22), rgba(180,83,9,0.18));
    border: 1px solid rgba(251,191,36,0.55);
    text-align: center;
}}
.side-epoch-box .t {{ color: #FDE047; font-weight: 900; font-size: 0.70rem; }}
.side-epoch-box .s {{ color: #FEF3C7; font-size: 0.56rem; font-weight: 600; margin-top: 2px; line-height: 1.14; }}

.side-flag-box {{ margin-top: 5px; text-align: center; }}
.eth-flag-big {{
    width: 100%; height: 36px; border-radius: 8px; overflow: hidden;
    border: 1.5px solid rgba(255, 255, 255, 0.42);
    background: linear-gradient(180deg, #078930 33.3%, #FCDD09 33.3% 66.6%, #DA121A 66.6% 100%);
    display: flex; align-items: center; justify-content: center;
}}
.eth-star {{
    width: 19px; height: 19px; border-radius: 50%;
    background: #1D4ED8; color: #FDE047;
    display: flex; align-items: center; justify-content: center;
    font-size: 0.72rem; font-weight: 900; border: 1.5px solid #FDE047;
}}
.side-am {{ color: #FDE047; font-size: 0.65rem; font-weight: 800; margin-top: 4px; }}
.side-pride {{ color: #CBD5E1; font-size: 0.56rem; font-weight: 600; line-height: 1.16; margin-top: 1px; }}

/* ================= TOP STRIP ================= */
.top-strip {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 3px; }}
.status-pill {{
    display: inline-flex; align-items: center; gap: 6px;
    background: rgba(34, 197, 94, 0.18); border: 1px solid rgba(34, 197, 94, 0.60);
    color: #15803D; padding: 3px 11px; border-radius: 999px;
    font-size: 0.64rem; font-weight: 800;
}}
.user-chip {{
    display: inline-flex; align-items: center; gap: 8px;
    background: #0A1838; color: #FFFFFF;
    padding: 3px 11px 3px 5px; border-radius: 999px;
    border: 1px solid rgba(56, 189, 248, 0.58);
}}
.user-chip .av {{
    width: 22px; height: 22px; border-radius: 50%;
    background: linear-gradient(135deg, #38BDF8, #6366F1);
    display: flex; align-items: center; justify-content: center;
    font-weight: 800; font-size: 0.62rem; color: #fff;
}}
.user-chip .nm {{ font-size: 0.66rem; font-weight: 800; line-height: 1.08; }}
.user-chip .rl {{ font-size: 0.52rem; color: #93C5FD; }}

/* ================= HERO BANNER ================= */
.hero-banner {{
    border-radius: 15px; padding: 10px 18px; margin-bottom: 6px;
    background:
        linear-gradient(90deg, rgba(245, 251, 255, 0.94) 0%, rgba(228, 244, 255, 0.78) 38%, rgba(240, 249, 255, 0.12) 68%, rgba(255, 255, 255, 0.05) 100%),
        url('{HERO_BG_URL}') center/cover no-repeat;
    background-color: #A9D8FF;
    border: 1.5px solid #93C5FD;
    box-shadow: 0 6px 18px rgba(12, 42, 90, 0.10);
    display: flex; justify-content: space-between; align-items: center;
    min-height: 96px;
}}
.hero-left h1 {{ margin: 0; font-size: 1.85rem; font-weight: 900; color: #0A1838; letter-spacing: -0.03em; }}
.hero-left h1 span {{ color: #2563EB; }}
.hero-left .sub1 {{ margin: 2px 0 1px 0; font-size: 0.75rem; font-weight: 800; color: #0F172A; }}
.hero-left .sub2 {{ font-size: 0.64rem; font-weight: 600; color: #1E293B; }}
.hero-right {{
    text-align: right; color: #0A1838; font-style: italic;
    font-weight: 800; font-size: 0.70rem; line-height: 1.15;
    text-shadow: 0 1px 8px rgba(255, 255, 255, 0.95);
}}
.hero-wave {{
    width: 84px; height: 6px; margin-top: 3px; margin-left: auto;
    border-radius: 999px;
    background: linear-gradient(90deg, #078930 0% 33%, #FCDD09 33% 66%, #DA121A 66% 100%);
}}

/* ================= 6 KPI CARDS ================= */
.kpi-grid {{
    display: grid; grid-template-columns: repeat(6, minmax(0, 1fr));
    gap: 6px; margin-bottom: 6px;
}}
.kpi-card {{
    background: #FFFFFF; border-radius: 10px; padding: 6px 7px;
    border: 1px solid #CFE1F5; box-shadow: 0 4px 10px rgba(15, 42, 70, 0.05);
    display: flex; align-items: center; gap: 5px; min-width: 0;
}}
.kpi-ic {{
    width: 27px; height: 27px; border-radius: 7px;
    display: flex; align-items: center; justify-content: center;
    font-size: 0.85rem; flex-shrink: 0; background: #E0F2FE; border: 1px solid #BAE6FD;
}}
.kpi-lbl {{ font-size: 0.46rem; color: #64748B; font-weight: 800; }}
.kpi-val {{ font-size: 0.78rem; font-weight: 900; color: #0F172A; line-height: 1.06; }}
.kpi-sub {{ font-size: 0.48rem; color: #0284C7; font-weight: 700; }}

/* ================= KEYED CONTAINERS ================= */
div.st-key-ws_card {{
    background: #FFFFFF !important;
    border-radius: 14px !important;
    padding: 8px 10px !important;
    border: 1.5px solid #CFE1F5 !important;
    box-shadow: 0 6px 16px rgba(15, 42, 70, 0.06) !important;
    margin-bottom: 6px !important;
}}
div.st-key-qe_card {{
    background: #FFFFFF !important;
    border-radius: 14px !important;
    padding: 8px 10px !important;
    border: 1.5px solid #CFE1F5 !important;
    box-shadow: 0 6px 16px rgba(15, 42, 70, 0.06) !important;
    margin-bottom: 6px !important;
}}

.box-label {{ font-size: 0.68rem; font-weight: 800; color: #0F172A; margin-bottom: 2px; }}
div[data-testid="stTextArea"] label {{ display: none !important; }}
div[data-testid="stTextArea"] textarea {{
    background: #F8FAFC !important; border: 1.5px solid #CBD5E1 !important;
    border-radius: 9px !important; color: #0F172A !important;
    font-size: 0.78rem !important; padding: 6px 8px !important;
    min-height: 58px !important;
}}
.out-box {{
    min-height: 58px; padding: 7px 9px; border-radius: 9px;
    background: #F1F5F9; border: 1.5px solid #CBD5E1;
    color: #64748B; font-size: 0.78rem;
}}
.out-box.has-text {{
    background: linear-gradient(135deg, #E0F2FE 0%, #EDE9FE 100%);
    border-color: #93C5FD; color: #0F172A; font-weight: 700;
}}
.char-count {{ font-size: 0.54rem; color: #94A3B8; font-weight: 700; text-align: right; margin-top: 1px; }}

/* ================= CIRCULAR GRADIENT SWAP BUTTON (WORKING) ================= */
div.st-key-swap_center_btn {{
    position: relative !important;
    width: 46px !important;
    height: 46px !important;
    margin: 0 auto !important;
    overflow: visible !important;
}}
div.st-key-swap_center_btn::before {{
    content: "⇄" !important;
    position: absolute !important;
    inset: 0 !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    border-radius: 50% !important;
    background: linear-gradient(135deg, #0284C7 0%, #6366F1 55%, #9333EA 100%) !important;
    color: #FFFFFF !important;
    font-size: 1.3rem !important;
    font-weight: 900 !important;
    border: 2px solid #FFFFFF !important;
    box-shadow: 0 6px 16px rgba(99, 102, 241, 0.55) !important;
    z-index: 1 !important;
    pointer-events: none !important;
}}
div.st-key-swap_center_btn button {{
    position: relative !important;
    z-index: 2 !important;
    width: 46px !important;
    height: 46px !important;
    min-height: 46px !important;
    opacity: 0 !important;
    cursor: pointer !important;
    margin: 0 !important;
    padding: 0 !important;
}}

/* Primary, Secondary & Download buttons */
.stButton > button[kind="primary"] {{
    height: 30px !important; border-radius: 15px !important; border: none !important;
    font-weight: 800 !important; font-size: 0.72rem !important; color: #FFFFFF !important;
    background: linear-gradient(90deg, #0284C7 0%, #2563EB 50%, #7C3AED 100%) !important;
    box-shadow: 0 5px 12px rgba(37, 99, 235, 0.32) !important;
}}
.stButton > button:not([kind="primary"]) {{
    height: 30px !important; border-radius: 9px !important;
    border: 1px solid #CBD5E1 !important; background: #FFFFFF !important;
    color: #1E293B !important; font-weight: 700 !important; font-size: 0.70rem !important;
}}
div.stDownloadButton > button {{
    height: 30px !important; border-radius: 9px !important;
    border: 1px solid #CBD5E1 !important; background: #FFFFFF !important;
    color: #1E293B !important; font-weight: 700 !important; font-size: 0.70rem !important;
    width: 100% !important;
}}

/* Compact left-aligned Quick Examples buttons matching mockup */
div.st-key-qe_card div[data-testid="stButton"] button {{
    background: #F8FBFF !important;
    border: 1px solid #DBEAFE !important;
    border-radius: 8px !important;
    text-align: left !important;
    justify-content: flex-start !important;
    padding: 3px 7px !important;
    height: auto !important;
    min-height: 30px !important;
    margin-bottom: 2px !important;
    color: #0F172A !important;
    font-size: 0.60rem !important;
    font-weight: 800 !important;
    line-height: 1.15 !important;
}}
div.st-key-qe_card div[data-testid="stButton"] button p {{
    text-align: left !important;
    font-size: 0.60rem !important;
    line-height: 1.15 !important;
    margin: 0 !important;
}}
div.st-key-qe_card div[data-testid="stButton"] button:hover {{
    background: #EFF6FF !important;
    border-color: #93C5FD !important;
}}
.qe-more {{
    text-align: center; font-size: 0.58rem; font-weight: 800; color: #2563EB;
    background: #EFF6FF; border: 1px solid #BFDBFE; border-radius: 7px; padding: 2px;
    margin-top: 2px;
}}

/* Bottom cards */
.bottom-card {{
    background: #FFFFFF; border-radius: 12px; overflow: hidden;
    border: 1.5px solid #CFE1F5; box-shadow: 0 5px 14px rgba(15, 42, 70, 0.06);
    height: 180px;
}}
.bc-head {{
    background: linear-gradient(90deg, #0A254F 0%, #0E3F82 55%, #0A254F 100%);
    color: #FFFFFF; padding: 4px 9px; font-size: 0.66rem; font-weight: 800;
    display: flex; justify-content: space-between; align-items: center;
}}
.bc-head span.link {{ font-size: 0.54rem; color: #7DD3FC; font-weight: 700; }}
.bc-body {{ padding: 3px 6px; }}

.bleu-row {{ display: flex; justify-content: space-around; align-items: center; padding: 2px 0; }}
.bleu-ring {{
    width: 68px; height: 68px; border-radius: 50%;
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    background: conic-gradient(#0284C7 0% 78%, #E2E8F0 78% 100%);
    position: relative;
}}
.bleu-ring.purple {{ background: conic-gradient(#7C3AED 0% 62%, #E2E8F0 62% 100%); }}
.bleu-ring::before {{
    content: ""; position: absolute; inset: 5px; border-radius: 50%; background: #FFFFFF;
}}
.bleu-ring span {{ position: relative; z-index: 1; text-align: center; line-height: 1.0; }}
.bleu-ring .val {{ font-size: 0.82rem; font-weight: 900; color: #0F172A; }}
.bleu-ring .lbl {{ font-size: 0.38rem; font-weight: 800; color: #64748B; }}
.excellent-pill {{
    margin-top: 2px; text-align: center; background: #DCFCE7; color: #15803D;
    border: 1px solid #86EFAC; border-radius: 7px; padding: 2px;
    font-size: 0.52rem; font-weight: 800; line-height: 1.12;
}}

.det-row {{
    display: flex; justify-content: space-between; align-items: center;
    padding: 2px 5px; border-radius: 6px; background: #F8FAFC;
    border: 1px solid #E2E8F0; margin-bottom: 2px; font-size: 0.56rem;
}}
.det-k {{ color: #475569; font-weight: 700; }}
.det-v {{ color: #0F172A; font-weight: 900; }}

/* Bottom footer with Addis Ababa skyline silhouette + wave */
.footer-wrap {{
    margin-top: 4px;
    border-radius: 10px 10px 14px 14px;
    overflow: hidden;
    border: 1px solid rgba(56, 189, 248, 0.35);
    background: #06163A;
}}
.footer-bar {{
    padding: 5px 14px 16px 14px;
    background:
        linear-gradient(90deg, rgba(6,22,58,0.95) 0%, rgba(10,46,104,0.88) 55%, rgba(14,77,164,0.78) 100%),
        url('{BOTTOM_SVG_URL}') bottom/100% 34px no-repeat;
    color: #E0F2FE;
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 0.64rem;
    font-weight: 700;
}}
.footer-bar span {{ color: #FDE047; }}
</style>
""", unsafe_allow_html=True)

# ============================================================
# 5. LOAD MODEL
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
    with st.spinner("Loading Nexus-NMT..."):
        model, tokenizer, device = load_model()
except Exception as e:
    st.error(f"Failed to load model: {e}")
    st.stop()

# ============================================================
# 6. TRANSLATION ENGINE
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
# 7. SESSION STATE
# ============================================================
if "src_lang" not in st.session_state:
    st.session_state.src_lang = "en"
if "input_text" not in st.session_state:
    st.session_state.input_text = ""
if "output_text" not in st.session_state:
    st.session_state.output_text = ""
if "confidence" not in st.session_state:
    st.session_state.confidence = None
if "history" not in st.session_state:
    st.session_state.history = []

def run_translation(text, to_amharic):
    out, conf = translate_text(text, to_amharic=to_amharic)
    st.session_state.input_text = text
    st.session_state.output_text = out
    st.session_state.confidence = conf
    st.session_state.history.insert(0, {"src": text, "tgt": out, "lang": "en" if to_amharic else "am"})

# ============================================================
# 8. SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown("""
    <div class="side-brand-wrap">
        <div class="side-brain">🧠</div>
        <div class="side-brand-name">Nexus <span>NMT</span></div>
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
    <div class="side-epoch-box">
        <div class="t">🏆 Epoch 5 Completed ✔</div>
        <div class="s">Step: 543,278<br>Fully Trained</div>
    </div>
    <div class="side-flag-box">
        <div class="eth-flag-big"><div class="eth-star">★</div></div>
        <div class="side-am">ኢትዮጵያ ትልቅ ናት</div>
        <div class="side-pride">Ethiopia<br>Our Pride ♡</div>
    </div>
    """, unsafe_allow_html=True)

# ============================================================
# 9. MAIN VIEWS
# ============================================================
if "Dashboard" in nav or "Translate" in nav or "Examples" in nav:
    st.markdown("""
    <div class="top-strip">
        <div class="status-pill">✔ Model Status: Ready</div>
        <div class="user-chip">
            <div class="av">SG</div>
            <div>
                <div class="nm">Samuel Gemechisa</div>
                <div class="rl">Project Owner</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="hero-banner">
        <div class="hero-left">
            <h1>Nexus <span>NMT</span></h1>
            <div class="sub1">English ⇄ Amharic Neural Machine Translation</div>
            <div class="sub2">A custom Transformer, trained from scratch</div>
        </div>
        <div class="hero-right">
            One Model.<br>
            Two Languages.<br>
            A Connected Ethiopia.
            <div class="hero-wave"></div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="kpi-grid">
        <div class="kpi-card">
            <div class="kpi-ic">⚙️</div>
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
                <div class="kpi-sub">(Fully Trained)</div>
            </div>
        </div>
        <div class="kpi-card">
            <div class="kpi-ic">🎯</div>
            <div>
                <div class="kpi-lbl">Final Validation Loss</div>
                <div class="kpi-val">2.96</div>
                <div class="kpi-sub">Converged</div>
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

    work_col, qe_col = st.columns([2.35, 1], gap="small")

    with work_col:
        with st.container(key="ws_card"):
            d1, d2, _ = st.columns([1.1, 1.15, 1.75])
            with d1:
                if st.button("🌐 English → Amharic", type="primary" if st.session_state.src_lang == "en" else "secondary", use_container_width=True, key="dir_en_am"):
                    st.session_state.src_lang = "en"
                    st.rerun()
            with d2:
                if st.button("⇄ Amharic → English", type="primary" if st.session_state.src_lang == "am" else "secondary", use_container_width=True, key="dir_am_en"):
                    st.session_state.src_lang = "am"
                    st.rerun()

            in_c, swap_c, out_c = st.columns([1.08, 0.34, 1.08], vertical_alignment="center")

            with in_c:
                src_head = (
                    '<span style="display:inline-block;width:14px;height:10px;border-radius:2px;'
                    'background:linear-gradient(180deg,#012169 50%,#C8102E 50%);vertical-align:middle;margin-right:5px;"></span>'
                    'English Text'
                    if st.session_state.src_lang == "en" else
                    '<span style="display:inline-block;width:14px;height:10px;border-radius:2px;'
                    'background:linear-gradient(180deg,#078930 33%,#FCDD09 33% 66%,#DA121A 66%);vertical-align:middle;margin-right:5px;"></span>'
                    'የአማርኛ ጽሑፍ'
                )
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
                with st.container(key="swap_center_btn"):
                    if st.button("⇄", key="swap_btn_inner", use_container_width=True):
                        st.session_state.src_lang = "am" if st.session_state.src_lang == "en" else "en"
                        st.session_state.input_text, st.session_state.output_text = (
                            st.session_state.output_text,
                            st.session_state.input_text,
                        )
                        st.rerun()

            with out_c:
                tgt_head = (
                    '<span style="display:inline-block;width:14px;height:10px;border-radius:2px;'
                    'background:linear-gradient(180deg,#078930 33%,#FCDD09 33% 66%,#DA121A 66%);vertical-align:middle;margin-right:5px;"></span>'
                    'Amharic Translation'
                    if st.session_state.src_lang == "en" else
                    '<span style="display:inline-block;width:14px;height:10px;border-radius:2px;'
                    'background:linear-gradient(180deg,#012169 50%,#C8102E 50%);vertical-align:middle;margin-right:5px;"></span>'
                    'English Translation'
                )
                st.markdown(f'<div class="box-label">{tgt_head}</div>', unsafe_allow_html=True)
                out_cls = "out-box has-text" if st.session_state.output_text else "out-box"
                st.markdown(
                    f'<div class="{out_cls}">{html.escape(st.session_state.output_text or "Translation will appear here...")}</div>',
                    unsafe_allow_html=True,
                )

            a1, a2, a3, a4 = st.columns([1.3, 1.4, 0.75, 0.85])
            with a1:
                st.markdown('<div style="font-size:0.62rem;color:#2563EB;font-weight:700;padding-top:5px;">💡 Try: <b>Hello, how are you?</b></div>', unsafe_allow_html=True)
            with a2:
                go = st.button("🚀 Translate", type="primary", use_container_width=True, key="btn_translate_go")
            with a3:
                if st.button("🗑 Clear", use_container_width=True, key="btn_clear_ws"):
                    st.session_state.input_text = ""
                    st.session_state.output_text = ""
                    st.session_state.confidence = None
                    st.rerun()
            with a4:
                st.download_button(
                    "⬇ Download",
                    data=(st.session_state.output_text or "").encode("utf-8"),
                    file_name="nexus_nmt_translation.txt",
                    mime="text/plain",
                    use_container_width=True,
                    key="btn_download_ws",
                )

            if go and user_in.strip():
                run_translation(user_in, to_amharic=(st.session_state.src_lang == "en"))
                st.rerun()

    with qe_col:
        with st.container(key="qe_card"):
            st.markdown('<div style="font-size:0.72rem;font-weight:900;color:#0F172A;margin-bottom:3px;">⭐ Quick Examples</div>', unsafe_allow_html=True)
            examples = [
                ("Hello, how are you?", "ሰላም፣ እንዴት ነህ?"),
                ("Ethiopia is a beautiful country.", "ኢትዮጵያ ውብ ሀገር ናት።"),
                ("This book is very good.", "ይህ መጽሐፍ በጣም ጥሩ ነው።"),
                ("Thank you very much!", "እጅግ አመሰግናለሁ!"),
            ]
            for idx, (en_txt, am_txt) in enumerate(examples):
                if st.button(f"{en_txt}\n{am_txt}  →", key=f"qe_btn_{idx}", use_container_width=True):
                    st.session_state.input_text = en_txt
                    run_translation(en_txt, to_amharic=True)
                    st.rerun()
            st.markdown('<div class="qe-more">View More Examples →</div>', unsafe_allow_html=True)

    # ========================================================
    # BOTTOM 3 CARDS
    # ========================================================
    c1, c2, c3 = st.columns([1.15, 1.0, 1.15], gap="small")

    with c1:
        svg_chart = (
            '<svg viewBox="0 0 340 124" width="100%" height="120" xmlns="http://www.w3.org/2000/svg">'
            '<line x1="110" y1="10" x2="130" y2="10" stroke="#0284C7" stroke-width="3"/>'
            '<circle cx="120" cy="10" r="3.5" fill="#0284C7"/>'
            '<text x="136" y="13" font-size="9" fill="#475569" font-weight="700">Train Loss</text>'
            '<line x1="205" y1="10" x2="225" y2="10" stroke="#9333EA" stroke-width="3"/>'
            '<circle cx="215" cy="10" r="3.5" fill="#9333EA"/>'
            '<text x="231" y="13" font-size="9" fill="#475569" font-weight="700">Val Loss</text>'
            '<line x1="30" y1="26" x2="325" y2="26" stroke="#E2E8F0"/>'
            '<line x1="30" y1="50" x2="325" y2="50" stroke="#E2E8F0"/>'
            '<line x1="30" y1="74" x2="325" y2="74" stroke="#E2E8F0"/>'
            '<line x1="30" y1="98" x2="325" y2="98" stroke="#E2E8F0"/>'
            '<line x1="30" y1="112" x2="325" y2="112" stroke="#CBD5E1"/>'
            '<text x="22" y="30" font-size="8" fill="#64748B" text-anchor="end">4</text>'
            '<text x="22" y="54" font-size="8" fill="#64748B" text-anchor="end">3</text>'
            '<text x="22" y="78" font-size="8" fill="#64748B" text-anchor="end">2</text>'
            '<text x="22" y="102" font-size="8" fill="#64748B" text-anchor="end">1</text>'
            '<text x="22" y="116" font-size="8" fill="#64748B" text-anchor="end">0</text>'
            '<polyline fill="none" stroke="#0284C7" stroke-width="2.5" points="50,34 118,50 186,59 254,62 322,65"/>'
            '<circle cx="50" cy="34" r="3.5" fill="#0284C7"/>'
            '<circle cx="118" cy="50" r="3.5" fill="#0284C7"/>'
            '<circle cx="186" cy="59" r="3.5" fill="#0284C7"/>'
            '<circle cx="254" cy="62" r="3.5" fill="#0284C7"/>'
            '<circle cx="322" cy="65" r="3.5" fill="#0284C7"/>'
            '<polyline fill="none" stroke="#9333EA" stroke-width="2.5" points="50,42 118,46 186,48 254,49 322,50"/>'
            '<circle cx="50" cy="42" r="3.5" fill="#9333EA"/>'
            '<circle cx="118" cy="46" r="3.5" fill="#9333EA"/>'
            '<circle cx="186" cy="48" r="3.5" fill="#9333EA"/>'
            '<circle cx="254" cy="49" r="3.5" fill="#9333EA"/>'
            '<circle cx="322" cy="50" r="3.5" fill="#9333EA"/>'
            '<text x="50" y="121" font-size="7.5" fill="#475569" text-anchor="middle" font-weight="700">Epoch 1</text>'
            '<text x="118" y="121" font-size="7.5" fill="#475569" text-anchor="middle" font-weight="700">Epoch 2</text>'
            '<text x="186" y="121" font-size="7.5" fill="#475569" text-anchor="middle" font-weight="700">Epoch 3</text>'
            '<text x="254" y="121" font-size="7.5" fill="#475569" text-anchor="middle" font-weight="700">Epoch 4</text>'
            '<text x="322" y="121" font-size="7.5" fill="#475569" text-anchor="middle" font-weight="700">Epoch 5</text>'
            '</svg>'
        )
        chart_html = (
            '<div class="bottom-card">'
            '<div class="bc-head"><span>📊 Training Progress</span><span class="link">View Details →</span></div>'
            f'<div class="bc-body">{svg_chart}</div>'
            '</div>'
        )
        st.markdown(chart_html, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="bottom-card">
            <div class="bc-head"><span>🏆 Model Performance</span></div>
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
                <div class="excellent-pill">✔ Matches NLLB on AM→EN<br>with 13.6× fewer parameters</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="bottom-card">
            <div class="bc-head"><span>⚙️ Model Details</span></div>
            <div class="bc-body">
                <div class="det-row"><span class="det-k">Architecture</span><span class="det-v">Transformer (6L + 6L)</span></div>
                <div class="det-row"><span class="det-k">Model Size</span><span class="det-v">44M core / 105.6M total</span></div>
                <div class="det-row"><span class="det-k">Tokenizer</span><span class="det-v">40K BPE</span></div>
                <div class="det-row"><span class="det-k">Precision</span><span class="det-v">FP32</span></div>
                <div class="det-row"><span class="det-k">LR Schedule</span><span class="det-v">4K warmup + cosine decay</span></div>
                <div class="det-row"><span class="det-k">Optimizer</span><span class="det-v">AdamW (β₁=0.9, β₂=0.98)</span></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="footer-wrap">
        <div class="footer-bar">
            <div>● Nexus NMT v1.0 &nbsp;|&nbsp; <span>Epoch 5 • Step 543,278</span></div>
            <div>Made with ❤️ for a Multilingual Ethiopia</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

elif "Analytics" in nav or "Model Info" in nav:
    st.markdown("## 🧠 Nexus-NMT — Model & Training Details")
    st.markdown("""
    - **Architecture**: Transformer Seq2Seq (6 Encoder + 6 Decoder layers)
    - **Model Dimension**: 512 (8 Attention Heads, 64 d_k per head)
    - **Vocabulary**: 40,000 Shared Byte-BPE tokens
    - **Model Size**: ~44M Transformer core / 105.6M total trainable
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
    - **Training Data**: 2,897,258 cleaned EN–AM pairs (filtered from 16.67M raw OPUS lines)
    - **BLEU**: 19.43 (AM→EN), 10.29 (EN→AM) on 10,000 test sentences
    """)

elif "History" in nav:
    st.markdown("## 🕘 Translation History")
    if not st.session_state.history:
        st.info("No translations yet. Go to Dashboard and translate a sentence to see it here.")
    else:
        for item in st.session_state.history[:20]:
            st.markdown(f"**Source ({item.get('lang','en').upper()})**: {item['src']}  \n**Translation**: {item['tgt']}")

elif "Settings" in nav:
    st.markdown("## ⚙️ Settings")
    st.markdown("""
    - **Active Model Repository**: `samuel-nexus/nexus-nmt-en-am`
    - **Inference Device**: CPU (Streamlit Cloud)
    - **Decoding Strategy**: Greedy argmax with special-token masking
    - **Max Decoding Length**: 128 tokens
    - **UI Theme**: Nexus Light Blue / Dark Navy Sidebar
    """)

elif "About" in nav:
    st.markdown("## ℹ️ About Nexus-NMT")
    st.markdown("""
    **Nexus-NMT** is a custom Transformer Neural Machine Translation system trained from scratch for **English ⇄ Amharic**.

    - Built with PyTorch (`NexusNMT` in `model.py`)
    - Shared 40K Byte-BPE tokenizer with `<2am>` and `<2en>` direction tags
    - Trained on 2,897,258 cleaned parallel sentences on Google Colab T4 (FP32)
    - Deployed on Streamlit Cloud with Hugging Face Hub weights (`samuel-nexus/nexus-nmt-en-am`)
    - **Owner**: Samuel Gemechisa
    """)
