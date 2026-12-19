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
# 2. INLINE SVG FLAGS (RENDER EVERYWHERE)
# ============================================================
UK_FLAG_SVG = (
    '<svg width="20" height="20" viewBox="0 0 32 32" style="vertical-align:middle;margin-right:6px;border-radius:50%;box-shadow:0 1px 4px rgba(0,0,0,0.2);">'
    '<circle cx="16" cy="16" r="16" fill="#012169"/>'
    '<path d="M0,0 L32,32 M32,0 L0,32" stroke="#FFFFFF" stroke-width="5"/>'
    '<path d="M0,0 L32,32 M32,0 L0,32" stroke="#C8102E" stroke-width="2.5"/>'
    '<rect x="0" y="11" width="32" height="10" fill="#FFFFFF"/>'
    '<rect x="11" y="0" width="10" height="32" fill="#FFFFFF"/>'
    '<rect x="0" y="13" width="32" height="6" fill="#C8102E"/>'
    '<rect x="13" y="0" width="6" height="32" fill="#C8102E"/>'
    '</svg>'
)

ETH_FLAG_SVG = (
    '<svg width="20" height="20" viewBox="0 0 32 32" style="vertical-align:middle;margin-right:6px;border-radius:50%;box-shadow:0 1px 4px rgba(0,0,0,0.2);">'
    '<circle cx="16" cy="16" r="16" fill="#078930"/>'
    '<rect x="0" y="10.6" width="32" height="10.8" fill="#FCDD09"/>'
    '<rect x="0" y="21.4" width="32" height="10.6" fill="#DA121A"/>'
    '<circle cx="16" cy="16" r="6" fill="#1D4ED8"/>'
    '<polygon points="16,11.5 17.4,14.8 20.9,15 18.2,17.1 19.1,20.5 16,18.6 12.9,20.5 13.8,17.1 11.1,15 14.6,14.8" fill="#FDE047"/>'
    '</svg>'
)

# ============================================================
# 3. NEW PHOTOREALISTIC MESKEL SQUARE / ADDIS ABABA HERO SVG
# ============================================================
HERO_SVG = """
<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1600 280' preserveAspectRatio='xMidYMid slice'>
  <defs>
    <linearGradient id='sky' x1='0' y1='0' x2='0' y2='1'>
      <stop offset='0%' stop-color='#1976D2'/>
      <stop offset='38%' stop-color='#4AA3F0'/>
      <stop offset='72%' stop-color='#9FD5FF'/>
      <stop offset='100%' stop-color='#E4F4FF'/>
    </linearGradient>
    <linearGradient id='mtnFar' x1='0' y1='0' x2='0' y2='1'>
      <stop offset='0%' stop-color='#4E86B8'/>
      <stop offset='100%' stop-color='#8AB9DC'/>
    </linearGradient>
    <linearGradient id='mtnNear' x1='0' y1='0' x2='0' y2='1'>
      <stop offset='0%' stop-color='#2F6699'/>
      <stop offset='100%' stop-color='#5B90BC'/>
    </linearGradient>
    <linearGradient id='hillGreen' x1='0' y1='0' x2='0' y2='1'>
      <stop offset='0%' stop-color='#3B8C4A'/>
      <stop offset='100%' stop-color='#1F5B2C'/>
    </linearGradient>
    <linearGradient id='parkGreen' x1='0' y1='0' x2='0' y2='1'>
      <stop offset='0%' stop-color='#4CAF50'/>
      <stop offset='100%' stop-color='#1E6B2B'/>
    </linearGradient>
    <linearGradient id='monument' x1='0' y1='0' x2='1' y2='0'>
      <stop offset='0%' stop-color='#C7D2DE'/>
      <stop offset='45%' stop-color='#FFFFFF'/>
      <stop offset='100%' stop-color='#9AA8B8'/>
    </linearGradient>
    <linearGradient id='bldg1' x1='0' y1='0' x2='1' y2='0'>
      <stop offset='0%' stop-color='#D8C3B0'/>
      <stop offset='100%' stop-color='#B3967E'/>
    </linearGradient>
    <linearGradient id='bldg2' x1='0' y1='0' x2='1' y2='0'>
      <stop offset='0%' stop-color='#EAD7C4'/>
      <stop offset='100%' stop-color='#C7A88E'/>
    </linearGradient>
    <linearGradient id='leftWash' x1='0' y1='0' x2='1' y2='0'>
      <stop offset='0%' stop-color='#EAF6FF' stop-opacity='0.96'/>
      <stop offset='28%' stop-color='#DDF1FF' stop-opacity='0.88'/>
      <stop offset='52%' stop-color='#FFFFFF' stop-opacity='0.22'/>
      <stop offset='100%' stop-color='#FFFFFF' stop-opacity='0.0'/>
    </linearGradient>
    <linearGradient id='rightShade' x1='0' y1='0' x2='1' y2='0'>
      <stop offset='0%' stop-color='#0A2B5E' stop-opacity='0.0'/>
      <stop offset='70%' stop-color='#0A2B5E' stop-opacity='0.22'/>
      <stop offset='100%' stop-color='#061A3A' stop-opacity='0.48'/>
    </linearGradient>
  </defs>

  <!-- Sky -->
  <rect width='1600' height='280' fill='url(#sky)'/>

  <!-- Fluffy clouds -->
  <g fill='#FFFFFF' opacity='0.94'>
    <ellipse cx='640' cy='34' rx='75' ry='17'/>
    <ellipse cx='685' cy='28' rx='56' ry='14'/>
    <ellipse cx='735' cy='36' rx='62' ry='14'/>
    <ellipse cx='1010' cy='24' rx='85' ry='18'/>
    <ellipse cx='1070' cy='18' rx='64' ry='15'/>
    <ellipse cx='1120' cy='28' rx='58' ry='13'/>
    <ellipse cx='1450' cy='38' rx='92' ry='17'/>
    <ellipse cx='1510' cy='30' rx='64' ry='14'/>
  </g>

  <!-- Entoto mountains -->
  <polygon points='420,190 650,86 900,190' fill='url(#mtnFar)' opacity='0.90'/>
  <polygon points='760,196 1040,64 1340,196' fill='url(#mtnNear)' opacity='0.92'/>
  <polygon points='1100,200 1350,98 1620,200' fill='url(#mtnFar)' opacity='0.78'/>

  <!-- Mid-ground green hill -->
  <path d='M0,192 Q400,168 820,188 T1600,182 L1600,230 L0,230 Z' fill='url(#hillGreen)' opacity='0.85'/>

  <!-- Left & center Addis Ababa buildings -->
  <g>
    <rect x='700' y='146' width='26' height='54' fill='url(#bldg2)'/>
    <rect x='730' y='134' width='32' height='66' fill='url(#bldg1)'/>
    <rect x='766' y='142' width='26' height='58' fill='url(#bldg2)'/>
    <rect x='796' y='126' width='34' height='74' fill='url(#bldg1)'/>
  </g>

  <!-- Right grand government / palace buildings behind monument -->
  <g>
    <rect x='1030' y='122' width='46' height='82' fill='url(#bldg2)'/>
    <rect x='1080' y='104' width='52' height='100' fill='url(#bldg1)'/>
    <rect x='1136' y='116' width='44' height='88' fill='url(#bldg2)'/>
    <rect x='1184' y='92' width='48' height='112' fill='url(#bldg1)'/>
    <rect x='1236' y='112' width='42' height='92' fill='url(#bldg2)'/>
    <rect x='1282' y='100' width='44' height='104' fill='url(#bldg1)'/>
    <!-- Tower crown -->
    <rect x='1300' y='74' width='28' height='32' fill='url(#bldg2)'/>
    <polygon points='1314,56 1304,74 1324,74' fill='#8B6F56'/>
    <!-- Window rows -->
    <g fill='#5E4B3A' opacity='0.55'>
      <rect x='1040' y='132' width='6' height='8'/><rect x='1054' y='132' width='6' height='8'/>
      <rect x='1040' y='148' width='6' height='8'/><rect x='1054' y='148' width='6' height='8'/>
      <rect x='1092' y='114' width='7' height='9'/><rect x='1108' y='114' width='7' height='9'/>
      <rect x='1092' y='132' width='7' height='9'/><rect x='1108' y='132' width='7' height='9'/>
      <rect x='1196' y='102' width='7' height='9'/><rect x='1212' y='102' width='7' height='9'/>
      <rect x='1196' y='120' width='7' height='9'/><rect x='1212' y='120' width='7' height='9'/>
      <rect x='1292' y='110' width='7' height='9'/><rect x='1308' y='110' width='7' height='9'/>
    </g>
  </g>

  <!-- Meskel Square Obelisk Monument -->
  <g>
    <rect x='916' y='62' width='24' height='142' fill='url(#monument)'/>
    <polygon points='928,20 910,64 946,64' fill='#B0BEC5'/>
    <rect x='890' y='198' width='76' height='16' fill='#9AA8B8'/>
    <rect x='902' y='190' width='52' height='8' fill='#D7E1EB'/>
  </g>

  <!-- Lush foreground park & trees -->
  <path d='M0,210 Q420,190 860,212 T1600,204 L1600,280 L0,280 Z' fill='url(#parkGreen)'/>
  <g fill='#205E2B'>
    <circle cx='680' cy='206' r='20'/>
    <circle cx='708' cy='212' r='16'/>
    <circle cx='746' cy='208' r='18'/>
    <circle cx='850' cy='210' r='22'/>
    <circle cx='882' cy='216' r='16'/>
    <circle cx='1000' cy='208' r='18'/>
    <circle cx='1030' cy='214' r='15'/>
    <circle cx='1260' cy='210' r='20'/>
    <circle cx='1292' cy='216' r='15'/>
  </g>

  <!-- Left icy wash for readable Nexus NMT headline -->
  <rect x='0' y='0' width='980' height='280' fill='url(#leftWash)'/>

  <!-- Right soft dark shade for italic tagline -->
  <rect x='1120' y='0' width='480' height='280' fill='url(#rightShade)'/>

  <!-- Right three-color ribbon wave -->
  <path d='M1230,236 Q1390,222 1590,238' stroke='#078930' stroke-width='6' fill='none' stroke-linecap='round'/>
  <path d='M1230,244 Q1390,230 1590,246' stroke='#FCDD09' stroke-width='6' fill='none' stroke-linecap='round'/>
  <path d='M1230,252 Q1390,238 1590,254' stroke='#DA121A' stroke-width='6' fill='none' stroke-linecap='round'/>
</svg>
"""

FOOTER_WAVE_SVG = """
<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1600 100' preserveAspectRatio='none'>
  <defs>
    <linearGradient id='waveGrad' x1='0' y1='0' x2='1' y2='0'>
      <stop offset='0%' stop-color='#04163D'/>
      <stop offset='32%' stop-color='#082D6E'/>
      <stop offset='66%' stop-color='#0E4EC4'/>
      <stop offset='88%' stop-color='#2563EB'/>
      <stop offset='100%' stop-color='#7C3AED'/>
    </linearGradient>
    <linearGradient id='waveEdge' x1='0' y1='0' x2='1' y2='0'>
      <stop offset='0%' stop-color='#38BDF8' stop-opacity='0.30'/>
      <stop offset='50%' stop-color='#60A5FA' stop-opacity='0.55'/>
      <stop offset='100%' stop-color='#A78BFA' stop-opacity='0.75'/>
    </linearGradient>
  </defs>
  <path d='M0,38 C260,10 520,58 820,30 C1120,4 1380,52 1600,18 L1600,100 L0,100 Z'
        fill='url(#waveEdge)' opacity='0.35'/>
  <path d='M0,46 C280,18 560,62 860,34 C1160,8 1400,56 1600,24 L1600,100 L0,100 Z'
        fill='url(#waveGrad)'/>
  <g fill='#041230' opacity='0.92'>
    <polygon points='960,82 1060,52 1160,82'/>
    <polygon points='1120,84 1240,46 1360,84'/>
    <polygon points='1320,86 1450,52 1580,86'/>
    <rect x='980' y='58' width='16' height='36'/>
    <rect x='1000' y='46' width='20' height='48'/>
    <rect x='1024' y='62' width='14' height='32'/>
    <rect x='1042' y='40' width='18' height='54'/>
    <rect x='1064' y='56' width='16' height='38'/>
    <rect x='1094' y='50' width='22' height='44'/>
    <rect x='1120' y='64' width='14' height='30'/>
    <rect x='1148' y='38' width='18' height='56'/>
    <polygon points='1157,18 1151,38 1163,38'/>
    <rect x='1172' y='58' width='16' height='36'/>
    <rect x='1200' y='52' width='20' height='42'/>
    <rect x='1224' y='66' width='14' height='28'/>
    <rect x='1252' y='44' width='18' height='50'/>
    <polygon points='1261,24 1255,44 1267,44'/>
    <rect x='1278' y='60' width='16' height='34'/>
    <rect x='1310' y='56' width='22' height='38'/>
    <rect x='1338' y='68' width='14' height='26'/>
    <rect x='1370' y='52' width='18' height='42'/>
    <rect x='1400' y='62' width='20' height='32'/>
    <rect x='1440' y='50' width='18' height='44'/>
    <rect x='1470' y='64' width='16' height='30'/>
    <rect x='1510' y='54' width='20' height='40'/>
  </g>
  <g fill='#67E8F9' opacity='0.85'>
    <rect x='1004' y='52' width='4' height='4'/>
    <rect x='1010' y='52' width='4' height='4'/>
    <rect x='1046' y='46' width='4' height='4'/>
    <rect x='1052' y='46' width='4' height='4'/>
    <rect x='1046' y='56' width='4' height='4'/>
    <rect x='1100' y='56' width='4' height='4'/>
    <rect x='1108' y='56' width='4' height='4'/>
    <rect x='1152' y='44' width='4' height='4'/>
    <rect x='1158' y='44' width='4' height='4'/>
    <rect x='1152' y='54' width='4' height='4'/>
    <rect x='1206' y='58' width='4' height='4'/>
    <rect x='1214' y='58' width='4' height='4'/>
    <rect x='1256' y='52' width='4' height='4'/>
    <rect x='1262' y='52' width='4' height='4'/>
    <rect x='1316' y='62' width='4' height='4'/>
    <rect x='1324' y='62' width='4' height='4'/>
    <rect x='1374' y='58' width='4' height='4'/>
    <rect x='1380' y='58' width='4' height='4'/>
    <rect x='1446' y='56' width='4' height='4'/>
    <rect x='1454' y='56' width='4' height='4'/>
    <rect x='1516' y='60' width='4' height='4'/>
    <rect x='1524' y='60' width='4' height='4'/>
  </g>
  <path d='M1200,100 C1360,72 1500,78 1600,68 L1600,100 Z' fill='#A855F7' opacity='0.40'/>
</svg>
"""

HERO_BG_URL = "data:image/svg+xml;utf8," + urllib.parse.quote(HERO_SVG)
FOOTER_BG_URL = "data:image/svg+xml;utf8," + urllib.parse.quote(FOOTER_WAVE_SVG)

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
        radial-gradient(1000px 520px at 88% 0%, rgba(56, 189, 248, 0.16), transparent 55%),
        radial-gradient(800px 460px at 12% 100%, rgba(124, 58, 237, 0.12), transparent 55%),
        linear-gradient(180deg, #E7F4FF 0%, #F2F9FF 55%, #EBF4FF 100%) !important;
    color: #0F172A !important;
}}
header[data-testid="stHeader"] {{ background: transparent !important; height: 0 !important; }}
#MainMenu, footer, [data-testid="stToolbar"] {{ visibility: hidden !important; }}
.block-container {{
    max-width: 100% !important;
    padding-top: 0.3rem !important;
    padding-bottom: 0.1rem !important;
    padding-left: 0.75rem !important;
    padding-right: 0.75rem !important;
}}

/* ================= ROYAL NAVY SIDEBAR ================= */
section[data-testid="stSidebar"] {{
    background:
        radial-gradient(220px 280px at 50% 100%, rgba(37, 99, 235, 0.55), transparent 72%),
        linear-gradient(180deg, #07193D 0%, #0A2B5E 50%, #041230 100%) !important;
    border-right: none !important;
    box-shadow: 4px 0 18px rgba(4, 16, 42, 0.25) !important;
    width: 212px !important;
    min-width: 212px !important;
    display: block !important;
    visibility: visible !important;
    transform: none !important;
}}
section[data-testid="stSidebar"] > div:first-child {{
    padding-top: 0.4rem !important;
    padding-left: 0.5rem !important;
    padding-right: 0.5rem !important;
    padding-bottom: 0 !important;
}}
.side-brand-wrap {{ text-align: center; padding-bottom: 3px; margin-bottom: 2px; }}
.side-brain {{
    width: 60px; height: 60px; margin: 0 auto 4px auto;
    border-radius: 50%;
    background: radial-gradient(circle at 35% 30%, #38BDF8, #6366F1 55%, #1E1B4B 100%);
    display: flex; align-items: center; justify-content: center;
    font-size: 1.75rem;
    box-shadow: 0 0 24px rgba(56, 189, 248, 0.88), 0 0 0 4px rgba(56, 189, 248, 0.16);
    border: 2px solid rgba(125, 211, 252, 0.90);
}}
.side-brand-name {{ font-size: 1.04rem; font-weight: 900; color: #FFFFFF; }}
.side-brand-name span {{ color: #38BDF8; }}
.side-brand-sub {{ font-size: 0.55rem; color: #93C5FD; font-weight: 600; line-height: 1.16; margin-top: 2px; }}

/* KEEP SIDEBAR TEXT VISIBLE, HIDE ONLY RADIO CIRCLE DOT */
section[data-testid="stSidebar"] input[type="radio"] {{ display: none !important; }}
section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child {{ display: none !important; }}
section[data-testid="stSidebar"] div[data-baseweb="radio"] > div:first-child {{ display: none !important; }}
section[data-testid="stSidebar"] div[data-testid="stRadio"] label > div:first-child {{ display: none !important; }}
section[data-testid="stSidebar"] div[role="radiogroup"] > label::before {{ display: none !important; }}
section[data-testid="stSidebar"] div[role="radiogroup"] > label > span:first-child {{ display: none !important; }}

section[data-testid="stSidebar"] div[role="radiogroup"] {{ gap: 2px !important; }}
section[data-testid="stSidebar"] div[role="radiogroup"] label {{
    background: transparent !important;
    border-radius: 9px !important;
    padding: 4px 8px !important;
    color: #CBD5E1 !important;
    font-weight: 600 !important;
    font-size: 0.72rem !important;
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
    font-size: 0.72rem !important;
    margin: 0 !important;
    display: block !important;
    visibility: visible !important;
}}

/* Sidebar epoch + waving curved Ethiopian flag */
.side-epoch-box {{
    margin-top: 5px; padding: 5px 7px; border-radius: 9px;
    background: linear-gradient(135deg, rgba(245,158,11,0.22), rgba(180,83,9,0.18));
    border: 1px solid rgba(251,191,36,0.55);
    text-align: center;
}}
.side-epoch-box .t {{ color: #FDE047; font-weight: 900; font-size: 0.66rem; }}
.side-epoch-box .s {{ color: #FEF3C7; font-size: 0.54rem; font-weight: 600; margin-top: 1px; line-height: 1.12; }}

.side-flag-box {{ margin-top: 5px; text-align: center; padding-bottom: 6px; }}
.eth-flag-wave {{ width: 100%; height: 42px; position: relative; overflow: visible; }}
.side-am {{ color: #FDE047; font-size: 0.62rem; font-weight: 800; margin-top: 3px; }}
.side-pride {{ color: #CBD5E1; font-size: 0.54rem; font-weight: 600; line-height: 1.14; margin-top: 1px; }}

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

/* ================= NEW PHOTOREALISTIC HERO BANNER ================= */
.hero-banner {{
    border-radius: 16px;
    padding: 12px 20px;
    margin-bottom: 6px;
    background:
        url('{HERO_BG_URL}') center/cover no-repeat;
    background-color: #4AA3F0;
    border: 1.5px solid #7DD3FC;
    box-shadow: 0 8px 22px rgba(12, 42, 90, 0.14);
    display: flex;
    justify-content: space-between;
    align-items: center;
    min-height: 112px;
    position: relative;
}}
.hero-left h1 {{
    margin: 0;
    font-size: 2.15rem;
    font-weight: 900;
    color: #0A1838;
    letter-spacing: -0.035em;
}}
.hero-left h1 span {{
    background: linear-gradient(90deg, #2563EB 0%, #7C3AED 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}}
.hero-left .sub1 {{
    margin: 3px 0 1px 0;
    font-size: 0.82rem;
    font-weight: 800;
    color: #0F172A;
}}
.hero-left .sub2 {{
    font-size: 0.68rem;
    font-weight: 600;
    color: #1E293B;
}}
.hero-right {{
    text-align: right;
    color: #FFFFFF;
    font-style: italic;
    font-weight: 800;
    font-size: 0.76rem;
    line-height: 1.18;
    text-shadow: 0 2px 10px rgba(6, 26, 58, 0.85);
    padding-top: 38px;
}}
.hero-wave {{
    width: 92px;
    height: 8px;
    margin-top: 6px;
    margin-left: auto;
    border-radius: 999px;
    background: linear-gradient(90deg, #078930 0% 33%, #FCDD09 33% 66%, #DA121A 66% 100%);
    box-shadow: 0 3px 0 0 rgba(7, 137, 48, 0.35);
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
    font-size: 0.85rem; flex-shrink: 0;
    border: 1px solid transparent;
}}
.kpi-ic.c1 {{ background: #DBEAFE; border-color: #93C5FD; }}
.kpi-ic.c2 {{ background: #EDE9FE; border-color: #C4B5FD; }}
.kpi-ic.c3 {{ background: #D1FAE5; border-color: #6EE7B7; }}
.kpi-ic.c4 {{ background: #FEF3C7; border-color: #FCD34D; }}
.kpi-ic.c5 {{ background: #FCE7F3; border-color: #F9A8D4; }}
.kpi-ic.c6 {{ background: #E0F2FE; border-color: #7DD3FC; }}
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

/* ================= CIRCULAR GRADIENT SWAP BUTTON ================= */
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

/* Quick Examples: strictly left-aligned 2 lines + arrow right */
div.st-key-qe_card div[data-testid="stButton"] button {{
    background: #F8FBFF !important;
    border: 1px solid #DBEAFE !important;
    border-radius: 8px !important;
    text-align: left !important;
    justify-content: flex-start !important;
    align-items: flex-start !important;
    padding: 4px 8px !important;
    height: auto !important;
    min-height: 36px !important;
    margin-bottom: 3px !important;
    color: #0F172A !important;
    font-size: 0.62rem !important;
    font-weight: 800 !important;
    line-height: 1.22 !important;
    white-space: pre-line !important;
}}
div.st-key-qe_card div[data-testid="stButton"] button > div,
div.st-key-qe_card div[data-testid="stButton"] button > div > div,
div.st-key-qe_card div[data-testid="stButton"] button [data-testid="stMarkdownContainer"] {{
    text-align: left !important;
    justify-content: flex-start !important;
    width: 100% !important;
}}
div.st-key-qe_card div[data-testid="stButton"] button p {{
    text-align: left !important;
    font-size: 0.62rem !important;
    line-height: 1.22 !important;
    margin: 0 !important;
    white-space: pre-line !important;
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

/* ================= FULL-BLEED CURVED WAVE FOOTER ================= */
.footer-wrap {{
    margin-top: 6px;
    margin-left: -0.75rem;
    margin-right: -0.75rem;
    border: none !important;
    border-radius: 0 !important;
    background: transparent !important;
    position: relative;
}}
.footer-bar {{
    min-height: 68px;
    padding: 8px 26px 18px 26px;
    background: url('{FOOTER_BG_URL}') bottom/100% 100% no-repeat !important;
    color: #E0F2FE;
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 0.72rem;
    font-weight: 700;
    box-sizing: border-box;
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
        <div class="eth-flag-wave">
            <svg viewBox="0 0 220 60" width="100%" height="42" xmlns="http://www.w3.org/2000/svg">
                <defs>
                    <linearGradient id="w1" x1="0" y1="0" x2="1" y2="0">
                        <stop offset="0%" stop-color="#056926"/>
                        <stop offset="50%" stop-color="#078930"/>
                        <stop offset="100%" stop-color="#056926"/>
                    </linearGradient>
                    <linearGradient id="w2" x1="0" y1="0" x2="1" y2="0">
                        <stop offset="0%" stop-color="#E5C608"/>
                        <stop offset="50%" stop-color="#FCDD09"/>
                        <stop offset="100%" stop-color="#E5C608"/>
                    </linearGradient>
                    <linearGradient id="w3" x1="0" y1="0" x2="1" y2="0">
                        <stop offset="0%" stop-color="#B80F17"/>
                        <stop offset="50%" stop-color="#DA121A"/>
                        <stop offset="100%" stop-color="#B80F17"/>
                    </linearGradient>
                </defs>
                <path d="M0,14 Q55,4 110,16 T220,12 L220,30 Q165,34 110,28 T0,30 Z" fill="url(#w1)"/>
                <path d="M0,30 Q55,24 110,32 T220,26 L220,44 Q165,50 110,42 T0,46 Z" fill="url(#w2)"/>
                <path d="M0,46 Q55,42 110,48 T220,42 L220,58 Q165,60 110,56 T0,58 Z" fill="url(#w3)"/>
                <circle cx="110" cy="34" r="11" fill="#1D4ED8" stroke="#FDE047" stroke-width="1.5"/>
                <polygon points="110,26 112.2,31.2 117.8,31.5 113.5,35.1 114.9,40.6 110,37.6 105.1,40.6 106.5,35.1 102.2,31.5 107.8,31.2" fill="#FDE047"/>
            </svg>
        </div>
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
            <div class="kpi-ic c1">⚙️</div>
            <div>
                <div class="kpi-lbl">Parameters</div>
                <div class="kpi-val">105.6M</div>
                <div class="kpi-sub">(44M core)</div>
            </div>
        </div>
        <div class="kpi-card">
            <div class="kpi-ic c2">🧩</div>
            <div>
                <div class="kpi-lbl">Model Dimension</div>
                <div class="kpi-val">512</div>
                <div class="kpi-sub">8 Attention Heads</div>
            </div>
        </div>
        <div class="kpi-card">
            <div class="kpi-ic c3">🗂️</div>
            <div>
                <div class="kpi-lbl">Vocabulary</div>
                <div class="kpi-val">40,000</div>
                <div class="kpi-sub">Shared Byte BPE</div>
            </div>
        </div>
        <div class="kpi-card">
            <div class="kpi-ic c4">🏆</div>
            <div>
                <div class="kpi-lbl">Training</div>
                <div class="kpi-val">5 / 5</div>
                <div class="kpi-sub">(Fully Trained)</div>
            </div>
        </div>
        <div class="kpi-card">
            <div class="kpi-ic c5">🎯</div>
            <div>
                <div class="kpi-lbl">Final Validation Loss</div>
                <div class="kpi-val">2.96</div>
                <div class="kpi-sub">Converged</div>
            </div>
        </div>
        <div class="kpi-card">
            <div class="kpi-ic c6">⏱️</div>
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
                    f'{UK_FLAG_SVG} English Text'
                    if st.session_state.src_lang == "en" else
                    f'{ETH_FLAG_SVG} የአማርኛ ጽሑፍ'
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
                    f'{ETH_FLAG_SVG} Amharic Translation'
                    if st.session_state.src_lang == "en" else
                    f'{UK_FLAG_SVG} English Translation'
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
                if st.button(f"{en_txt}\n{am_txt}                                              →", key=f"qe_btn_{idx}", use_container_width=True):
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

    # FULL-BLEED CURVED WAVE + SKYLINE FOOTER
    st.markdown("""
    <div class="footer-wrap">
        <div class="footer-bar">
            <div>● Nexus NMT v1.0 &nbsp;|&nbsp; <span>Epoch 5 • Step 543,278</span> &nbsp;|&nbsp; Made with ❤️ for a Multilingual Ethiopia</div>
            <div></div>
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
