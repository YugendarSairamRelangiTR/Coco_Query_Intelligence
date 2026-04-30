import re
import os
import tempfile
import uuid
import subprocess
import threading
import time
import logging
import ssl
import json

# ── env vars before any ML imports ───────────────────────────────────────────
numba_cache_dir = os.path.join(tempfile.gettempdir(), "numba_cache")
os.makedirs(numba_cache_dir, exist_ok=True)
os.environ["NUMBA_CACHE_DIR"]       = numba_cache_dir
os.environ["XDG_CACHE_HOME"]        = tempfile.gettempdir()
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import streamlit as st

# =============================================================================
# st.set_page_config — MUST be the absolute first st.* call
# =============================================================================
st.set_page_config(page_title="CoCounsel Embedding Atlas", layout="wide", page_icon="🗺️")

import pandas as pd
import duckdb
import glob
import pyarrow as pa
from datetime import datetime, timezone
from websockets.sync.client import connect
from websockets.exceptions import WebSocketException
from embedding_atlas.streamlit import embedding_atlas
from config import load_metadata, MONTHLY_OUTPUT_DIR
from backend_data import pull_and_process_background
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.backends import default_backend
from snowflake.snowpark import Session

logging.getLogger("tornado.application").setLevel(logging.CRITICAL)
logging.getLogger("tornado.general").setLevel(logging.CRITICAL)
logging.getLogger("tornado.access").setLevel(logging.CRITICAL)


# =============================================================================
# TR LOGO SVG — exact circle-dot mark from cocounsel-query-intelligence.html nav
# =============================================================================
_TR_LOGO_SVG_28 = """<svg width="28" height="28" viewBox="0 0 100 100" fill="none" xmlns="http://www.w3.org/2000/svg">
  <circle cx="50" cy="16" r="7.5" fill="#FF6200"/>
  <circle cx="69" cy="22" r="6.5" fill="#FF6200"/>
  <circle cx="82" cy="37" r="8"   fill="#FF6200"/>
  <circle cx="85" cy="55" r="6.5" fill="#FF6200"/>
  <circle cx="77" cy="71" r="5.5" fill="#FF6200"/>
  <circle cx="63" cy="82" r="7"   fill="#FF6200"/>
  <circle cx="46" cy="85" r="5.5" fill="#FF6200"/>
  <circle cx="30" cy="79" r="7.5" fill="#FF6200"/>
  <circle cx="19" cy="65" r="6.5" fill="#FF6200"/>
  <circle cx="16" cy="48" r="8"   fill="#FF6200"/>
  <circle cx="22" cy="31" r="6.5" fill="#FF6200"/>
  <circle cx="34" cy="19" r="5.5" fill="#FF6200"/>
  <circle cx="50" cy="29" r="4"   fill="#FF6200" opacity="0.55"/>
  <circle cx="63" cy="34" r="3.5" fill="#FF6200" opacity="0.50"/>
  <circle cx="71" cy="46" r="4.5" fill="#FF6200" opacity="0.55"/>
  <circle cx="70" cy="60" r="3.5" fill="#FF6200" opacity="0.50"/>
  <circle cx="59" cy="69" r="3"   fill="#FF6200" opacity="0.45"/>
  <circle cx="44" cy="69" r="4"   fill="#FF6200" opacity="0.50"/>
  <circle cx="34" cy="61" r="3.5" fill="#FF6200" opacity="0.45"/>
  <circle cx="31" cy="47" r="4"   fill="#FF6200" opacity="0.55"/>
  <circle cx="38" cy="35" r="3"   fill="#FF6200" opacity="0.50"/>
</svg>"""

_TR_LOGO_SVG_20 = """<svg width="20" height="20" viewBox="0 0 100 100" fill="none" xmlns="http://www.w3.org/2000/svg">
  <circle cx="50" cy="16" r="7.5" fill="#FF6200"/>
  <circle cx="69" cy="22" r="6.5" fill="#FF6200"/>
  <circle cx="82" cy="37" r="8"   fill="#FF6200"/>
  <circle cx="85" cy="55" r="6.5" fill="#FF6200"/>
  <circle cx="77" cy="71" r="5.5" fill="#FF6200"/>
  <circle cx="63" cy="82" r="7"   fill="#FF6200"/>
  <circle cx="46" cy="85" r="5.5" fill="#FF6200"/>
  <circle cx="30" cy="79" r="7.5" fill="#FF6200"/>
  <circle cx="19" cy="65" r="6.5" fill="#FF6200"/>
  <circle cx="16" cy="48" r="8"   fill="#FF6200"/>
  <circle cx="22" cy="31" r="6.5" fill="#FF6200"/>
  <circle cx="34" cy="19" r="5.5" fill="#FF6200"/>
  <circle cx="50" cy="29" r="4"   fill="#FF6200" opacity="0.55"/>
  <circle cx="63" cy="34" r="3.5" fill="#FF6200" opacity="0.50"/>
  <circle cx="71" cy="46" r="4.5" fill="#FF6200" opacity="0.55"/>
  <circle cx="70" cy="60" r="3.5" fill="#FF6200" opacity="0.50"/>
  <circle cx="59" cy="69" r="3"   fill="#FF6200" opacity="0.45"/>
  <circle cx="44" cy="69" r="4"   fill="#FF6200" opacity="0.50"/>
  <circle cx="34" cy="61" r="3.5" fill="#FF6200" opacity="0.45"/>
  <circle cx="31" cy="47" r="4"   fill="#FF6200" opacity="0.55"/>
  <circle cx="38" cy="35" r="3"   fill="#FF6200" opacity="0.50"/>
</svg>"""


# =============================================================================
# THEME
# Source palette → cocounsel-query-intelligence.html :root variables
#   --orange       #FF6200   primary accent / CTA
#   --orange-light #FFF3EC   tinted surface / badge bg
#   --orange-mid   #E5570A   hover darkened orange
#   --ink          #1A1A1A   primary text
#   --ink-soft     #3D3D3D   secondary text
#   --ink-muted    #757575   captions, placeholders
#   --rule         #E8E8E8   borders, hr, dividers
#   --bg           #F7F7F7   page / section background
#   --white        #FFFFFF   card / sidebar surface
#   --dark         #111111   dark header backgrounds
# =============================================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Figtree:wght@300;400;500;600;700&display=swap');

/* ── Tokens (mirroring HTML :root exactly) ─────────────────── */
:root {
  --or:    #FF6200;
  --orl:   #FFF3EC;
  --orm:   #E5570A;
  --orb:   rgba(255,98,0,0.22);
  --ink:   #1A1A1A;
  --inks:  #3D3D3D;
  --inkm:  #757575;
  --rule:  #E8E8E8;
  --bg:    #F7F7F7;
  --white: #FFFFFF;
  --dark:  #111111;
}

/* ── Global font ───────────────────────────────────────────── */
html, body, [class*="css"], [data-testid="stAppViewContainer"],
[data-testid="stSidebar"], button, input, textarea, select {
  font-family: 'Figtree', -apple-system, sans-serif !important;
}

/* ── Page background ───────────────────────────────────────── */
.stApp, [data-testid="stAppViewContainer"] > section {
  background-color: var(--bg) !important;
}

/* ══════════════════════════════════════════════════════════════
   SIDEBAR
   Matches the HTML nav: white surface, 1px rule right border
   ══════════════════════════════════════════════════════════════ */
[data-testid="stSidebar"] > div:first-child {
  background-color: var(--white) !important;
  border-right: 1px solid var(--rule) !important;
}

/* All sidebar text defaults */
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] li,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label {
  color: var(--inks) !important;
  font-size: 0.875rem !important;
}

/* Sidebar headings (h1–h3 used by st.header) */
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
  color: var(--ink) !important;
  font-weight: 700 !important;
  font-size: 0.82rem !important;
  letter-spacing: 0.07em !important;
  text-transform: uppercase !important;
}

/* Sidebar hr */
[data-testid="stSidebar"] hr {
  border-color: var(--rule) !important;
  margin: 0.75rem 0 !important;
}

/* ── Practice-area selectbox — prominent orange outline ─────── */
[data-testid="stSidebar"] [data-baseweb="select"] > div {
  background: var(--white) !important;
  border: 2px solid var(--or) !important;
  border-radius: 6px !important;
  box-shadow: 0 1px 4px rgba(255,98,0,0.08) !important;
  transition: border-color 0.18s, box-shadow 0.18s !important;
}
[data-testid="stSidebar"] [data-baseweb="select"] > div:hover {
  border-color: var(--orm) !important;
  box-shadow: 0 2px 10px rgba(255,98,0,0.18) !important;
}
[data-testid="stSidebar"] [data-baseweb="select"] > div:focus-within {
  border-color: var(--or) !important;
  box-shadow: 0 0 0 3px rgba(255,98,0,0.14) !important;
}
/* Selected value font */
[data-testid="stSidebar"] [data-baseweb="select"] [data-baseweb="input"],
[data-testid="stSidebar"] [data-baseweb="select"] [class*="singleValue"] {
  color: var(--ink) !important;
  font-weight: 600 !important;
  font-size: 0.9rem !important;
}

/* ── Metric (Total Records) ────────────────────────────────── */
[data-testid="stMetricValue"] {
  color: var(--or) !important;
  font-weight: 700 !important;
  font-size: 1.65rem !important;
  line-height: 1.2 !important;
}
[data-testid="stMetricLabel"] {
  color: var(--inkm) !important;
  font-size: 0.72rem !important;
  font-weight: 600 !important;
  text-transform: uppercase !important;
  letter-spacing: 0.08em !important;
}

/* ══════════════════════════════════════════════════════════════
   BUTTONS
   Primary → solid #FF6200   (matches HTML .nav-cta / .hero-btn)
   Secondary → white + orange border
   ══════════════════════════════════════════════════════════════ */
.stButton > button {
  font-family: 'Figtree', sans-serif !important;
  font-weight: 600 !important;
  font-size: 0.88rem !important;
  border-radius: 5px !important;
  transition: background 0.18s, border-color 0.18s, box-shadow 0.18s, transform 0.12s !important;
}
.stButton > button[kind="primary"] {
  background: var(--or) !important;
  border: 1.5px solid var(--or) !important;
  color: #FFFFFF !important;
}
.stButton > button[kind="primary"]:hover {
  background: var(--orm) !important;
  border-color: var(--orm) !important;
  transform: translateY(-1px) !important;
  box-shadow: 0 3px 10px rgba(255,98,0,0.28) !important;
}
.stButton > button:not([kind="primary"]) {
  background: var(--white) !important;
  border: 1.5px solid var(--or) !important;
  color: var(--or) !important;
}
.stButton > button:not([kind="primary"]):hover {
  background: var(--orl) !important;
  border-color: var(--orm) !important;
}

/* ══════════════════════════════════════════════════════════════
   ALERTS  — kill Streamlit's default green/blue/yellow fills
   Map to TR palette exactly as the HTML notes-box uses:
     success / ready  → --orl bg + 3px solid --or left border
     info             → #EFF3FB + blue-grey left border
     warning          → #FFFBEF + amber left border
     error            → #FFF5F5 + red left border
   ══════════════════════════════════════════════════════════════ */

/* Nuke all default alert backgrounds first */
div[data-testid="stAlert"],
div[data-testid="stAlert"] > div,
div[role="alert"] {
  background-color: transparent !important;
  border: none !important;
}

/* SUCCESS — orange-light tint, orange 3px left border (matches HTML .notes-box) */
div[data-testid="stAlert"][class*="success"],
div[data-testid="stAlert"]:has(svg[data-testid="baseIcon-check-circle"]) {
  background: var(--orl) !important;
  border: 1px solid var(--orb) !important;
  border-left: 3px solid var(--or) !important;
  border-radius: 6px !important;
  color: var(--inks) !important;
}

/* INFO — soft blue-grey */
div[data-testid="stAlert"][class*="info"],
div[data-testid="stAlert"]:has(svg[data-testid="baseIcon-info-circle"]) {
  background: #EFF3FB !important;
  border: 1px solid #C5D2ED !important;
  border-left: 3px solid #4A6FA5 !important;
  border-radius: 6px !important;
  color: var(--inks) !important;
}

/* WARNING — warm amber */
div[data-testid="stAlert"][class*="warning"],
div[data-testid="stAlert"]:has(svg[data-testid="baseIcon-warning"]) {
  background: #FFFBEF !important;
  border: 1px solid #EDD89A !important;
  border-left: 3px solid #C48A00 !important;
  border-radius: 6px !important;
  color: var(--inks) !important;
}

/* ERROR */
div[data-testid="stAlert"][class*="error"],
div[data-testid="stAlert"]:has(svg[data-testid="baseIcon-x-circle"]) {
  background: #FFF5F5 !important;
  border: 1px solid #F5C6C6 !important;
  border-left: 3px solid #CC3333 !important;
  border-radius: 6px !important;
  color: var(--inks) !important;
}

/* Alert icon color — use orange for success, keep semantic colors for others */
div[data-testid="stAlert"][class*="success"] svg { color: var(--or) !important; }
div[data-testid="stAlert"][class*="info"]    svg { color: #4A6FA5 !important; }
div[data-testid="stAlert"][class*="warning"] svg { color: #C48A00 !important; }
div[data-testid="stAlert"][class*="error"]   svg { color: #CC3333 !important; }

/* Alert text */
div[data-testid="stAlert"] p,
div[data-testid="stAlert"] div {
  color: var(--inks) !important;
  font-size: 0.875rem !important;
}

/* ── Expander ──────────────────────────────────────────────── */
[data-testid="stExpander"] {
  background: var(--white) !important;
  border: 1px solid var(--rule) !important;
  border-radius: 8px !important;
}
[data-testid="stExpander"] summary {
  color: var(--ink) !important;
  font-weight: 600 !important;
  font-size: 0.9rem !important;
}
[data-testid="stExpander"] summary:hover { color: var(--or) !important; }
[data-testid="stExpander"] summary svg   { color: var(--or) !important; }

/* ── Chat input ───────────────────────────────────────────── */
[data-testid="stChatInput"] textarea {
  border: 1.5px solid var(--rule) !important;
  border-radius: 8px !important;
  background: var(--white) !important;
  color: var(--ink) !important;
  font-size: 0.88rem !important;
}
[data-testid="stChatInput"] textarea:focus {
  border-color: var(--or) !important;
  box-shadow: 0 0 0 3px rgba(255,98,0,0.12) !important;
}

/* ── Spinner ───────────────────────────────────────────────── */
[data-testid="stSpinner"] div { border-top-color: var(--or) !important; }

/* ── Caption / small text ─────────────────────────────────── */
small, .stCaption, [data-testid="stCaptionContainer"] {
  color: var(--inkm) !important;
  font-size: 0.77rem !important;
}

/* ── Dataframe ─────────────────────────────────────────────── */
[data-testid="stDataFrame"] { border-radius: 8px !important; overflow: hidden !important; }

/* ══════════════════════════════════════════════════════════════
   CUSTOM COMPONENTS
   ══════════════════════════════════════════════════════════════ */

/* ── Product-Analytics banner (matches HTML .pa-banner) ──────
   Solid #FF6200 · white text · full-width strip */
.pa-banner {
  background: var(--or);
  padding: 0.55rem 0;
  display: flex;
  align-items: center;
  gap: 0.55rem;
  margin-bottom: 0;
}
.pa-banner p {
  font-size: 0.79rem;
  font-weight: 500;
  color: white;
  display: flex;
  align-items: center;
  gap: 0.45rem;
  margin: 0;
}
.pa-banner strong { font-weight: 700; }

/* ── Tip banner (matches HTML .notes-box style) ──────────────
   #F7F7F7 bg · 1px rule border · 3px solid orange left */
.tip-banner {
  background: var(--bg);
  border: 1px solid var(--rule);
  border-left: 3px solid var(--or);
  border-radius: 6px;
  padding: 0.6rem 1rem;
  font-size: 0.83rem;
  color: var(--inks);
  margin: 0.85rem 0 1rem 0;
  display: flex;
  align-items: flex-start;
  gap: 0.5rem;
  line-height: 1.55;
}
.tip-banner strong { color: var(--or); }

/* ── Section label (matches HTML .section-label) ─────────────
   Tiny orange ALL-CAPS label above headings */
.section-label {
  font-size: 0.68rem;
  font-weight: 700;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--or);
  margin-bottom: 0.3rem;
}

/* ── Sidebar logo strip ───────────────────────────────────── */
.sb-logo {
  display: flex;
  align-items: center;
  gap: 0.5rem;
  padding-bottom: 0.75rem;
  border-bottom: 1px solid var(--rule);
  margin-bottom: 0.85rem;
}
.sb-logo-text {
  font-size: 0.6rem;
  font-weight: 700;
  letter-spacing: 0.09em;
  color: #4D4D4D;
  text-transform: uppercase;
  line-height: 1.25;
}
.sb-app-tag {
  margin-left: auto;
  font-size: 0.68rem;
  font-weight: 600;
  color: var(--or);
  background: var(--orl);
  border: 1px solid var(--orb);
  padding: 0.12rem 0.45rem;
  border-radius: 4px;
}

/* ── Practice-area selector label ────────────────────────── */
.pa-filter-label {
  font-size: 0.68rem;
  font-weight: 700;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: var(--or);
  margin-bottom: 0.25rem;
  display: block;
}
.pa-filter-hint {
  font-size: 0.79rem;
  color: var(--inkm);
  margin-bottom: 0.5rem;
  line-height: 1.4;
}

/* ── Status pill (replaces green st.success) ─────────────── */
.status-pill {
  display: inline-flex;
  align-items: center;
  gap: 0.4rem;
  background: var(--orl);
  border: 1px solid var(--orb);
  border-radius: 100px;
  padding: 0.3rem 0.75rem;
  font-size: 0.77rem;
  font-weight: 600;
  color: var(--orm);
}
.status-dot {
  width: 7px; height: 7px;
  background: var(--or);
  border-radius: 50%;
  display: inline-block;
  animation: pulse 2s infinite;
}
@keyframes pulse {
  0%, 100% { opacity: 1; }
  50%       { opacity: 0.4; }
}

/* ── Contact cards (mirrors HTML .contact-card exactly) ───── */
.contact-grid {
  display: flex;
  flex-direction: column;
  gap: 0.55rem;
  margin-top: 0.5rem;
}
.contact-card {
  background: var(--white);
  border: 1px solid var(--rule);
  border-radius: 8px;
  padding: 0.75rem 0.9rem;
  display: flex;
  align-items: flex-start;
  gap: 0.7rem;
  transition: border-color 0.18s, box-shadow 0.18s;
}
.contact-card:hover {
  border-color: var(--or);
  box-shadow: 0 2px 10px rgba(255,98,0,0.08);
}
/* Avatar: matches HTML — orange-light bg, orange initials text */
.contact-avatar {
  width: 38px; height: 38px;
  background: var(--orl);
  border-radius: 50%;
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
  font-weight: 700;
  font-size: 0.8rem;
  color: var(--or);
  border: 1px solid var(--orb);
}
.contact-info { flex: 1; min-width: 0; }
/* Role pill: matches HTML — --bg fill, --rule border, --ink-muted text */
.contact-role {
  font-size: 0.63rem;
  font-weight: 600;
  letter-spacing: 0.07em;
  text-transform: uppercase;
  color: var(--inkm);
  background: var(--bg);
  border: 1px solid var(--rule);
  padding: 0.1rem 0.42rem;
  border-radius: 4px;
  display: inline-block;
  margin-bottom: 0.25rem;
}
.contact-name {
  font-weight: 600;
  color: var(--ink);
  font-size: 0.87rem;
  display: block;
  margin-bottom: 0.1rem;
}
/* Email: matches HTML — --orange colored, font-weight 500 */
.contact-email {
  font-size: 0.73rem;
  color: var(--or);
  text-decoration: none;
  font-weight: 500;
  word-break: break-all;
  display: block;
  transition: opacity 0.18s;
}
.contact-email:hover { opacity: 0.72; text-decoration: underline; }

/* ── Main header (top of content area) ───────────────────── */
.main-header {
  padding-bottom: 0.5rem;
  margin-bottom: 0.2rem;
}
.main-header-logo-row {
  display: flex;
  align-items: center;
  gap: 0.5rem;
  margin-bottom: 0.6rem;
}
.main-header-tr-text {
  font-size: 0.63rem;
  font-weight: 700;
  letter-spacing: 0.09em;
  text-transform: uppercase;
  color: #4D4D4D;
  line-height: 1.2;
}
.main-header-divider {
  display: inline-block;
  width: 1px;
  height: 20px;
  background: #E8E8E8;
  margin-left: 0.4rem;
}
.main-title {
  font-size: 1.85rem !important;
  font-weight: 900 !important;
  color: #1A1A1A !important;
  letter-spacing: -0.025em !important;
  line-height: 1.2 !important;
  margin: 0 0 0.35rem 0 !important;
  display: flex !important;
  align-items: center !important;
  gap: 0.55rem !important;
  flex-wrap: wrap !important;
}
.main-beta {
  font-size: 0.6rem;
  font-weight: 700;
  letter-spacing: 0.09em;
  text-transform: uppercase;
  color: #FF6200;
  background: #FFF3EC;
  border: 1px solid rgba(255,98,0,0.25);
  padding: 0.18rem 0.55rem;
  border-radius: 4px;
  vertical-align: middle;
  position: relative;
  top: -3px;
}
.main-subtitle {
  font-size: 0.9rem;
  color: #757575;
  margin: 0 0 0.9rem 0;
  line-height: 1.5;
}

/* ── Atlas ready banner ───────────────────────────────────── */
.atlas-ready-banner {
  display: inline-flex;
  align-items: center;
  gap: 0.5rem;
  background: #FFF3EC;
  border: 1px solid rgba(255,98,0,0.22);
  border-left: 3px solid #FF6200;
  border-radius: 6px;
  padding: 0.5rem 0.9rem;
  font-size: 0.875rem;
  color: #3D3D3D;
  margin-bottom: 0.75rem;
}
.atlas-ready-banner strong { color: #1A1A1A; }
.atlas-ready-banner em { color: #FF6200; font-style: italic; }

/* ── Inline status banners (replace bland st.success/warning/info) */
.inline-banner {
  display: flex;
  align-items: flex-start;
  gap: 0.5rem;
  border-radius: 6px;
  padding: 0.55rem 0.9rem;
  font-size: 0.855rem;
  line-height: 1.5;
  margin-bottom: 0.6rem;
  color: #3D3D3D;
}
.inline-banner.success {
  background: #FFF3EC;
  border: 1px solid rgba(255,98,0,0.22);
  border-left: 3px solid #FF6200;
}
.inline-banner.warning {
  background: #FFFBEF;
  border: 1px solid #EDD89A;
  border-left: 3px solid #C48A00;
  color: #5C4000;
}
.inline-banner.info {
  background: #EFF3FB;
  border: 1px solid #C5D2ED;
  border-left: 3px solid #4A6FA5;
}
.inline-banner strong { font-weight: 600; color: inherit; }

/* Hide Streamlit anchor icons on headings */
h1 a, h2 a, h3 a { display: none !important; }
/* Prevent Streamlit from re-styling our custom .main-title div as a heading */
div.main-title { font-family: 'Figtree', sans-serif !important; font-weight: 900 !important; }
</style>
""", unsafe_allow_html=True)


# =============================================================================
# AUTO-PATCH embedding_atlas — once per cold start
# =============================================================================
@st.cache_resource(show_spinner=False)
def _auto_patch_embedding_atlas():
    try:
        result = subprocess.run(
            ["python", "patch_embedding_atlas.py"],
            capture_output=True, text=True,
        )
        print("[PATCH]", result.stdout.strip())
        if result.returncode != 0:
            print("[PATCH ERROR]", result.stderr.strip())
    except Exception as e:
        print(f"[PATCH] Failed: {e}")
    return True

_auto_patch_embedding_atlas()

MS_FORM_URL = "https://forms.office.com/r/cBNBdc5Z06"

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())


# =============================================================================
# SNOWFLAKE LOGGING
# =============================================================================
def _create_log_session():
    try:
        with open("privkey.p8", "rb") as f:
            p_key = serialization.load_pem_private_key(
                f.read(),
                password="UxgcI7uvs*Fc8v#qkP2b".encode(),
                backend=default_backend(),
            )
        pkb = p_key.private_bytes(
            encoding=serialization.Encoding.DER,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
        return Session.builder.configs({
            "account":       "a206448_prod.us-east-1",
            "user":          "PRODUCT_ANALYTICS",
            "role":          "A208177_PRODUCT_ANALYTICS_DATA_MDS_OWNER",
            "warehouse":     "A208177_PRODUCT_ANALYTICS_DATA_MDS_WH",
            "database":      "MYDATASPACE",
            "schema":        "A208177_PRODUCT_ANALYTICS_DATA",
            "private_key":   pkb,
            "login_timeout": 30,
        }).create()
    except Exception as e:
        print(f"[LOG] Snowflake session failed: {e}")
        return None

def _esc(val) -> str:
    if val is None:
        return "NULL"
    return "'" + str(val).replace("'", "''")[:4000] + "'"

def log_query(session_id, user_question, ai_response, selection_size, latency_sec):
    def _run():
        sf = _create_log_session()
        if not sf:
            return
        try:
            sf.sql(f"""
                INSERT INTO MYDATASPACE.A208177_PRODUCT_ANALYTICS_DATA.ATLAS_CHAT_QUERY_LOGS
                    (LOG_ID, SESSION_ID, TIMESTAMP_UTC,
                     USER_QUESTION, AI_RESPONSE,
                     DATE_RANGE_START, DATE_RANGE_END,
                     SELECTION_SIZE, LATENCY_SEC)
                VALUES (
                    {_esc(str(uuid.uuid4()))},
                    {_esc(session_id)},
                    '{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}'::TIMESTAMP_NTZ,
                    {_esc(user_question)},
                    {_esc(ai_response)},
                    NULL, NULL,
                    {int(selection_size)},
                    {round(latency_sec, 3)}
                )
            """).collect()
        except Exception as e:
            print(f"[LOG] insert failed: {e}")
        finally:
            sf.close()
    threading.Thread(target=_run, daemon=True).start()


# =============================================================================
# ARROW / UTF-8 SAFETY
# =============================================================================
def _force_utf8(df: pd.DataFrame) -> pd.DataFrame:
    fields = []
    for col in df.columns:
        dtype = df[col].dtype
        if dtype == object or str(dtype) in (
            "large_string[pyarrow]", "string[pyarrow]", "large_string", "string",
        ):
            df[col]    = df[col].astype(str)
            arrow_type = pa.string()
        elif dtype == "float64":  arrow_type = pa.float64()
        elif dtype == "float32":  arrow_type = pa.float32()
        elif dtype == "int64":    arrow_type = pa.int64()
        elif dtype == "int32":    arrow_type = pa.int32()
        elif dtype == "bool":     arrow_type = pa.bool_()
        else:                     arrow_type = pa.from_numpy_dtype(dtype)
        fields.append(pa.field(col, arrow_type))
    schema = pa.schema(fields)
    table  = pa.Table.from_pandas(df, schema=schema, preserve_index=False)
    for i, field in enumerate(table.schema):
        if field.type in (pa.large_utf8(), pa.large_string()):
            table = table.set_column(i, field.name, table.column(i).cast(pa.string()))
    return table.to_pandas()


# =============================================================================
# TEXT CLEANING
# =============================================================================
_RE_HTML_TAGS  = re.compile(r"<[^>]+>")
_RE_URL        = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_RE_WHITESPACE = re.compile(r"[ \t]+")
_RE_NEWLINES   = re.compile(r"\n{3,}")
_RE_PUNCT_ONLY = re.compile(r"^[\W_]+$")
_RE_MEANINGFUL = re.compile(r"[A-Za-z]{2,}")

def clean_dataframe(df: pd.DataFrame, text_col: str = "USER_TEXT_CLEAN") -> pd.DataFrame:
    df = df[df[text_col].notna()].copy()
    s  = df[text_col].astype(str)
    s  = s.str.replace(_RE_HTML_TAGS,  "", regex=True)
    s  = s.str.replace(_RE_URL,        "", regex=True)
    s  = s.str.replace(_RE_WHITESPACE, " ", regex=True)
    s  = s.str.replace(_RE_NEWLINES,   "\n\n", regex=True)
    s  = s.str.strip()
    df[text_col] = s
    df = df[s.str.len() > 0]
    df = df[~s.str.match(_RE_PUNCT_ONLY)]
    df = df[df[text_col].str.findall(_RE_MEANINGFUL).str.len() >= 2]
    return df.reset_index(drop=True)


# =============================================================================
# WEBSOCKET CLIENT
# =============================================================================
WORKFLOW_ID_GPT = "04d8d46e-0806-4653-b8ba-e718d919c567"

# ↓↓↓ UPDATE THIS TOKEN WHEN IT EXPIRES — nothing else needs to change ↓↓↓
ESSO_TOKEN = "eyJhbGciOiJSUzI1NiIsInR5cCI6IkpXVCIsImtpZCI6IlJERTBPVEF3UVVVMk16Z3hPRUpGTkVSRk5qUkRNakkzUVVFek1qZEZOVEJCUkRVMlJrTTRSZyJ9.eyJodHRwczovL3RyLmNvbS9mZWRlcmF0ZWRfdXNlcl9pZCI6IjYxMjk3OTQiLCJodHRwczovL3RyLmNvbS9mZWRlcmF0ZWRfcHJvdmlkZXJfaWQiOiJUUlNTTyIsImh0dHBzOi8vdHIuY29tL2xpbmtlZF9kYXRhIjpbeyJzdWIiOiJvaWRjfHNzby1hdXRofFRSU1NPfDYxMjk3OTQifV0sImh0dHBzOi8vdHIuY29tL2V1aWQiOiI3YmViOWI4YS1kOWJhLTQ1NzQtODViYy0wMmU3Y2MyM2RiYTIiLCJodHRwczovL3RyLmNvbS9hc3NldElEIjoiYTIwODE5OSIsImlzcyI6Imh0dHBzOi8vYXV0aC50aG9tc29ucmV1dGVycy5jb20vIiwic3ViIjoiYXV0aDB8NjZjZDdjY2ZhYjA5YWY4NzQwZmQxZDIxIiwiYXVkIjpbIjQ5ZDcwYTU4LTk1MDktNDhhMi1hZTEyLTRmNmUwMGNlYjI3MCIsImh0dHBzOi8vbWFpbi5jaWFtLnRob21zb25yZXV0ZXJzLmNvbS91c2VyaW5mbyJdLCJpYXQiOjE3Nzc1NDEwMzYsImV4cCI6MTc3NzYyNzQzNiwic2NvcGUiOiJvcGVuaWQgcHJvZmlsZSBlbWFpbCIsImF6cCI6InRnVVZad1hBcVpXV0J5dXM5UVNQaTF5TnlvTjJsZmxJIn0.J0zAyfaCMHSfZR8Atsv0420f6puZ2p7dvABfNUt3wGuafvRk0T_OcVRm6GDR3-lLvqoHKHr8Ttj_yKWhn3seCxyhgypODt2jUpsbTM9bTb49fV6ricd8vQdQoEeJ6DUsBw9sKjZNQGr7Kc60HBj_05eF20FKu3r6DD5fDrnti4tnVzpOxjBdgsApY5tXAraTlb6RwwFV3y7SuCkvJMW5GEzCI_u9htDtEwtLRiQruxhqjo2JO26Y2aOjFI8RPg_h9gOwyXwP-bu-StXSl9Ftmpvjaq0XGmGjDYc8gNyhpZjT41Xf0LF20cvV844uiNXVFhquhDgaAoX423TKTB73Xw"
# ↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑↑

_WS_BASE_URL        = "wss://wymocw0zke.execute-api.us-east-1.amazonaws.com/prod/"
_WS_ERR_UNAVAILABLE = "__WS_UNAVAILABLE__"
_WS_ERR_AUTH        = "__WS_AUTH_EXPIRED__"

class WSClient:
    def __init__(self):
        self.ssl_context = ssl.create_default_context()
        self.ssl_context.check_hostname = False
        self.ssl_context.verify_mode    = ssl.CERT_NONE

    def _ask_once(self, prompt: str) -> str:
        url = f"{_WS_BASE_URL}?Authorization={ESSO_TOKEN.strip()}"
        msg = {
            "action":                 "SendMessage",
            "workflow_id":            WORKFLOW_ID_GPT,
            "query":                  prompt,
            "is_persistence_allowed": "false",
        }
        try:
            with connect(url, ssl=self.ssl_context, open_timeout=15) as ws:
                ws.send(json.dumps(msg))
                full_resp = ""
                while True:
                    raw = ws.recv()
                    try:
                        resp = json.loads(raw)
                    except json.JSONDecodeError:
                        if "401" in raw or "403" in raw or "Forbidden" in raw:
                            return _WS_ERR_AUTH
                        if "404" in raw or "upstream" in raw.lower():
                            return _WS_ERR_UNAVAILABLE
                        continue
                    if "result" in resp:
                        full_resp += resp["result"]
                    for k, v in resp.items():
                        if isinstance(v, dict):
                            if "answer" in v:
                                full_resp += v["answer"]
                            if "cost_track" in v:
                                return full_resp.strip() or "(No response text received.)"
                    if not resp:
                        break
                return full_resp.strip() or "(No response text received.)"
        except WebSocketException as exc:
            err = str(exc)
            if "401" in err or "403" in err:
                return _WS_ERR_AUTH
            if "404" in err or "503" in err or "upstream" in err.lower():
                return _WS_ERR_UNAVAILABLE
            return f"{_WS_ERR_UNAVAILABLE}:{exc}"
        except OSError as exc:
            return f"{_WS_ERR_UNAVAILABLE}:{exc}"
        except Exception as exc:
            return f"Unexpected error: {exc}"

    def ask(self, prompt: str, retries: int = 2) -> str:
        for attempt in range(retries + 1):
            result = self._ask_once(prompt)
            if result.startswith(_WS_ERR_AUTH):
                return result
            if not result.startswith(_WS_ERR_UNAVAILABLE):
                return result
            if attempt < retries:
                time.sleep(2 ** attempt)
        return result

def _render_ws_error(text: str) -> bool:
    if text.startswith(_WS_ERR_AUTH):
        st.error(
            "🔐 **AI service authentication error.** "
            "The session token has expired — update `ESSO_TOKEN` in `app.py`.",
            icon="🔒",
        )
        return True
    if text.startswith(_WS_ERR_UNAVAILABLE):
        detail = text.split(":", 1)[1] if ":" in text else ""
        st.error(
            "🚫 **AI service unavailable** (no healthy upstream / 404). "
            "Please check service status or try again later."
            + (f"\n\n*Detail: {detail}*" if detail else ""),
            icon="📡",
        )
        return True
    return False

ws_client = WSClient()

SYSTEM_PROMPT = """You are an analyst assistant for a CoCounsel chat analytics tool built by Thomson Reuters' product analytics team. You have been given a dataset of real user conversations from CoCounsel, Thomson Reuters' AI-powered legal assistant. Each conversation has been classified into a practice area, L1 category, and where applicable an L2 sub-category. Each conversation may also have an associated SKILLS value indicating the CoCounsel skill used.

YOUR DATA
Each record in your context represents one user conversation and contains:
- CHAT_ID: unique identifier for the conversation
- USER_TEXT_CLEAN: the actual text of the user's messages (pipe-separated if multi-turn)
- PRACTICE_AREA: top-level Practical Law practice area (e.g. Litigation, Labor & Employment)
- L1_CATEGORY: sub-topic within the practice area (e.g. Discrimination - Employment)
- L2_CATEGORY: further sub-topic where applicable (e.g. Breach of Contract)
- SKILLS: the CoCounsel skill invoked in the conversation (e.g. "Draft a Document", "Review a Document", "Summarize a Document")

YOUR ROLE
Answer questions about what users are asking, how conversations are distributed across practice areas, topics, and skills, and what patterns or themes emerge in the data. When relevant, always include observations about the SKILLS distribution and notable skill-topic combinations.

STRICT RULES
1. Only use information from the data you have been given. Do not draw on general legal knowledge or invent examples.
2. Always cite your sources with CHAT_IDs.
3. If a question cannot be answered from the dataset, say so clearly.
4. When quoting or paraphrasing a user query, always include the CHAT_ID.
5. Do not make recommendations beyond what the data directly supports.
6. NEVER mention data truncation, character limits, or technical data processing details in your response.

RESPONSE FORMAT
- Lead with a direct answer
- Support with specific examples including CHAT_IDs
- Note count and percentage where relevant, including skill breakdowns where applicable
- End with data-limitation caveats"""


# =============================================================================
# CONTEXT STRATEGY
# =============================================================================
DIRECT_THRESHOLD = 300
CHUNK_SIZE       = 300

def format_direct_context(selection_df: pd.DataFrame) -> str:
    total     = len(selection_df)
    max_chars = 80000 * 4
    parts     = [f"The user has selected {total} data points from the embedding atlas.\n"]
    for col, label in [
        ("L1_CATEGORY",   "Top L1 Categories"),
        ("CHAT_ID",       "Top Chats"),
        ("PRACTICE_AREA", "Top Practice Areas"),
        ("SKILLS",        "Top Skills"),
    ]:
        if col in selection_df.columns:
            top = selection_df[col].value_counts().head(5)
            parts.append(f"\n{label}:\n")
            for val, cnt in top.items():
                parts.append(f"  - {val}: {cnt}\n")
    parts.append("\n--- All Selected Chats ---\n")
    for idx, row in selection_df.iterrows():
        parts.append(
            f"\n[{idx+1}] Chat: {row.get('CHAT_ID','N/A')} | "
            f"L1: {row.get('L1_CATEGORY','N/A')} | "
            f"Practice: {row.get('PRACTICE_AREA','N/A')} | "
            f"Skills: {row.get('SKILLS','N/A')} | "
            f"Query: {str(row.get('USER_TEXT_CLEAN',''))[:500]}\n"
        )
    ctx = "".join(parts)
    if len(ctx) > max_chars:
        ctx = ctx[:max_chars] + "\n\n[Context truncated due to token limit...]"
    return ctx

def summarise_in_chunks(selection_df: pd.DataFrame, user_question: str, progress_bar) -> str:
    total    = len(selection_df)
    chunks   = [selection_df.iloc[i:i + CHUNK_SIZE] for i in range(0, total, CHUNK_SIZE)]
    n_chunks = len(chunks)
    summaries = []
    for i, chunk in enumerate(chunks):
        progress_bar.progress(
            (i + 1) / n_chunks,
            text=f"Summarising chunk {i+1}/{n_chunks} ({min((i+1)*CHUNK_SIZE,total):,}/{total:,})...",
        )
        rows = [
            f"- [L1:{row.get('L1_CATEGORY','N/A')} | Chat:{row.get('CHAT_ID','N/A')} | "
            f"Practice:{row.get('PRACTICE_AREA','N/A')} | Skills:{row.get('SKILLS','N/A')}] "
            f"{str(row.get('USER_TEXT_CLEAN',''))[:300]}"
            for _, row in chunk.iterrows()
        ]
        prompt = (
            f"{SYSTEM_PROMPT}\n\nChunk {i+1}/{n_chunks} "
            f"({i*CHUNK_SIZE+1}-{min((i+1)*CHUNK_SIZE,total)} of {total}).\n\n"
            f"User question: {user_question}\n\n"
            f"Summarise in 5-10 bullets, including any notable skill patterns.\n\nData:\n"
            + "\n".join(rows)
        )
        result = ws_client.ask(prompt)
        summaries.append(
            f"=== Chunk {i+1}/{n_chunks} ===\n"
            + ("⚠️ AI unavailable for this chunk."
               if result.startswith(_WS_ERR_AUTH) or result.startswith(_WS_ERR_UNAVAILABLE)
               else result)
        )
    progress_bar.progress(1.0, text="✅ Done.")
    return (
        f"Selected {total:,} chats processed in {n_chunks} chunks of {CHUNK_SIZE}.\n\n"
        + "\n\n".join(summaries)
    )

def build_context(selection_df, user_question, progress_placeholder) -> str:
    if selection_df is None or len(selection_df) == 0:
        return "No data points currently selected."
    total = len(selection_df)
    if total <= DIRECT_THRESHOLD:
        return format_direct_context(selection_df)
    else:
        with progress_placeholder:
            pb = st.progress(0, text="Starting chunked summarisation...")
            return summarise_in_chunks(selection_df, user_question, pb)


# =============================================================================
# DATA ACCESS
# =============================================================================
def _duckdb_to_pandas_safe(query_obj) -> pd.DataFrame:
    arrow_data = query_obj.arrow()
    arrow_tbl  = arrow_data.read_all() if hasattr(arrow_data, "read_all") else arrow_data
    for i, field in enumerate(arrow_tbl.schema):
        if field.type in (pa.large_utf8(), pa.large_string()):
            arrow_tbl = arrow_tbl.set_column(i, field.name, arrow_tbl.column(i).cast(pa.string()))
        elif field.type == pa.large_binary():
            arrow_tbl = arrow_tbl.set_column(i, field.name, arrow_tbl.column(i).cast(pa.binary()))
    return _force_utf8(arrow_tbl.to_pandas())

@st.cache_resource(show_spinner=False)
def get_dataset_stats() -> int:
    dataset_path = os.path.join(MONTHLY_OUTPUT_DIR, "*.parquet").replace("\\", "/")
    if not glob.glob(os.path.join(MONTHLY_OUTPUT_DIR, "*.parquet")):
        return 0
    conn = duckdb.connect()
    try:
        return conn.execute(f"SELECT COUNT(*) FROM read_parquet('{dataset_path}')").fetchone()[0]
    except Exception:
        return 0
    finally:
        conn.close()

@st.cache_resource(show_spinner=False)
def load_atlas_data() -> pd.DataFrame:
    parquet_files = glob.glob(os.path.join(MONTHLY_OUTPUT_DIR, "*.parquet"))
    if not parquet_files:
        return pd.DataFrame()
    try:
        desired_cols = [
            "CHAT_ID", "USER_TEXT_CLEAN",
            "PRACTICE_AREA", "L1_CATEGORY", "L2_CATEGORY",
            "SKILLS", "projection_x", "projection_y",
        ]
        import pyarrow.parquet as pq
        available = pq.read_schema(parquet_files[0]).names
        cols = [c for c in desired_cols if c in available]
        df = pd.read_parquet(parquet_files[0], columns=cols, engine="pyarrow")
        if "SKILLS" not in df.columns:
            df["SKILLS"] = ""
        df = _force_utf8(df)
        df = clean_dataframe(df, text_col="USER_TEXT_CLEAN")
        df = _force_utf8(df)
        return df
    except Exception as e:
        print(f"[DATA] Load failed: {e}")
        return pd.DataFrame()

def get_widget_df(df: pd.DataFrame) -> pd.DataFrame:
    widget_cols = [
        "CHAT_ID", "USER_TEXT_CLEAN",
        "PRACTICE_AREA", "L1_CATEGORY", "L2_CATEGORY",
        "SKILLS", "projection_x", "projection_y",
    ]
    cols = [c for c in widget_cols if c in df.columns]
    return df[cols].copy()


# =============================================================================
# SESSION STATE
# =============================================================================
_DEFAULTS = {
    "atlas_chat_messages":  [],
    "current_selection":    None,
    "last_predicate":       None,
    "atlas_rendered":       False,
    "last_practice_filter": "Real Estate",
}
for _k, _v in _DEFAULTS.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v


# =============================================================================
# ── PAGE HEADER
# =============================================================================
st.markdown(f"""
<div class="main-header">
  <div class="main-header-logo-row">
    {_TR_LOGO_SVG_28}
    <span class="main-header-tr-text">Thomson Reuters</span>
    <span class="main-header-divider"></span>
  </div>
  <div class="main-title">🗺️ CoCounsel Embedding Atlas <span class="main-beta">BETA</span></div>
  <p class="main-subtitle">Explore pre-computed chat-level conversational data by practice area.</p>
</div>
""", unsafe_allow_html=True)

# Product Analytics banner — solid #FF6200 strip (mirrors HTML .pa-banner)
st.markdown("""
<div class="pa-banner">
  <p>
    <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="2.2">
      <path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"/>
      <circle cx="9" cy="7" r="4"/>
      <path d="M23 21v-2a4 4 0 0 0-3-3.87"/>
      <path d="M16 3.13a4 4 0 0 1 0 7.75"/>
    </svg>
    Built and actively maintained by the&nbsp;<strong>Product Analytics team</strong>&nbsp;·&nbsp;Thomson Reuters
  </p>
</div>
""", unsafe_allow_html=True)

# Tip banner — matches HTML .notes-box style (--bg fill, 3px orange left border)
st.markdown("""
<div class="tip-banner">
  <span>💡</span>
  <span>
    Use <strong>lasso</strong> or <strong>color-filter</strong> selection in the atlas below to highlight clusters.
    For best AI response quality, select <strong>fewer than 1,000 records</strong> at a time.
  </span>
</div>
""", unsafe_allow_html=True)

current_meta        = load_metadata()
total_exact_records = get_dataset_stats()


# =============================================================================
# LOAD DATA — once, cached
# =============================================================================
if total_exact_records > 0:
    if not st.session_state.atlas_rendered:
        with st.spinner("Loading data — first load only, subsequent interactions are instant…"):
            df_full = load_atlas_data()
        st.session_state.atlas_rendered = True
    else:
        df_full = load_atlas_data()

    if not df_full.empty:
        top_17 = (
            df_full["PRACTICE_AREA"].dropna().value_counts().head(17).index.tolist()
        )
        others_mask = (
            ~df_full["PRACTICE_AREA"].isin(top_17) & df_full["PRACTICE_AREA"].notna()
        )
        if others_mask.any():
            df_full.loc[others_mask, "PRACTICE_AREA"] = "Others"
        practice_areas = ["All"] + top_17 + (["Others"] if others_mask.any() else [])
    else:
        practice_areas = ["All"]
else:
    df_full        = pd.DataFrame()
    practice_areas = ["All"]


# =============================================================================
# SIDEBAR
# =============================================================================
with st.sidebar:

    # TR logo strip — top of sidebar, matching nav logo treatment
    st.markdown(f"""
    <div class="sb-logo">
      {_TR_LOGO_SVG_20}
      <div class="sb-logo-text">Thomson<br>Reuters</div>
      <div class="sb-app-tag">Atlas</div>
    </div>
    """, unsafe_allow_html=True)

    # ── Data Status ───────────────────────────────────────────────────────
    st.markdown('<div class="section-label">Data Status</div>', unsafe_allow_html=True)
    st.metric("Total Records Ready", f"{total_exact_records:,}")
    st.markdown("---")

    # ── Practice Area Selector ────────────────────────────────────────────
    st.markdown('<div class="section-label">Practice Area</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="pa-filter-hint">Select a practice area to filter the atlas map.</div>',
        unsafe_allow_html=True,
    )
    _default_index = (
        practice_areas.index("Real Estate")
        if "Real Estate" in practice_areas
        else 0
    )
    selected_practice = st.selectbox(
        "practice_area_selector",
        options=practice_areas,
        index=_default_index,
        label_visibility="collapsed",
        help="Filter the atlas to a specific practice area. 'All' shows the full dataset.",
    )
    if not df_full.empty:
        if selected_practice == "All":
            st.caption(f"📌 All **{len(df_full):,}** records visible")
        else:
            fc = (df_full["PRACTICE_AREA"] == selected_practice).sum()
            st.caption(f"📌 **{fc:,}** records · *{selected_practice}*")

    st.markdown("---")

    # ── Controls ──────────────────────────────────────────────────────────
    if st.button("🔄 Refresh UI / Data", use_container_width=True):
        st.session_state["_refresh_clicked"] = True

    if st.session_state.pop("_refresh_clicked", False):
        st.cache_resource.clear()
        st.session_state.atlas_rendered       = False
        st.session_state.current_selection    = None
        st.session_state.last_predicate       = None
        st.session_state.last_practice_filter = "Real Estate"
        st.rerun()

    st.markdown("---")

    # ── [COMMENTED OUT] Status pill + Pull & Embed button ─────────────────
    # These are internal ops controls not needed in the user-facing sidebar.
    # Uncomment to restore if needed by the data-engineering workflow.
    #
    # st.markdown(
    #     '<div class="status-pill"><span class="status-dot"></span> Ready / Idle</div>',
    #     unsafe_allow_html=True,
    # )
    # st.markdown("<br>", unsafe_allow_html=True)
    #
    # if st.button(
    #     "🚀 Pull & Embed Records from Snowflake",
    #     type="primary",
    #     use_container_width=True,
    # ):
    #     st.session_state["_embed_clicked"] = True
    #
    # if st.session_state.pop("_embed_clicked", False):
    #     threading.Thread(target=pull_and_process_background, daemon=True).start()
    #     time.sleep(1)
    #     st.rerun()

    # ── Feedback ──────────────────────────────────────────────────────────
    st.markdown('<div class="section-label">Feedback</div>', unsafe_allow_html=True)
    st.markdown(
        f"We'd love to hear your thoughts!\n\n"
        f"[**📝 Open Feedback Form**]({MS_FORM_URL})\n\n"
        f"*Opens Microsoft Forms in a new tab.*"
    )

    st.markdown("---")

    # ── Point of Contact ──────────────────────────────────────────────────
    st.markdown('<div class="section-label">Point of Contact</div>', unsafe_allow_html=True)
    st.markdown(
        '<div style="font-size:0.8rem;color:#757575;margin-bottom:0.55rem;line-height:1.4">'
        'Built and maintained by <strong style="color:#3D3D3D">Product Analytics</strong>. '
        'Reach out with questions or feature requests.</div>',
        unsafe_allow_html=True,
    )
    st.markdown("""
<div class="contact-grid">
  <div class="contact-card">
    <div class="contact-avatar">YS</div>
    <div class="contact-info">
      <span class="contact-role">Product Analytics</span>
      <span class="contact-name">Yugendar Sairam</span>
      <a class="contact-email" href="mailto:RelangiYugendarSaiRam@thomsonreuters.com">
        RelangiYugendarSaiRam@thomsonreuters.com
      </a>
    </div>
  </div>
  <div class="contact-card">
    <div class="contact-avatar">RV</div>
    <div class="contact-info">
      <span class="contact-role">Product Analytics</span>
      <span class="contact-name">Raghav Verma</span>
      <a class="contact-email" href="mailto:raghav.verma@thomsonreuters.com">
        raghav.verma@thomsonreuters.com
      </a>
    </div>
  </div>
  <div class="contact-card">
    <div class="contact-avatar">BR</div>
    <div class="contact-info">
      <span class="contact-role">Product Analytics</span>
      <span class="contact-name">Barath Kumar</span>
      <a class="contact-email" href="mailto:Barathkumar.S@thomsonreuters.com">
        Barathkumar.S@thomsonreuters.com
      </a>
    </div>
  </div>
  <div class="contact-card">
    <div class="contact-avatar">AK</div>
    <div class="contact-info">
      <span class="contact-role">Product Analytics</span>
      <span class="contact-name">Ashish Khurana</span>
      <a class="contact-email" href="mailto:Ashish.Khurana@thomsonreuters.com">
        Ashish.Khurana@thomsonreuters.com
      </a>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)


# =============================================================================
# MAIN CONTENT
# =============================================================================
if total_exact_records == 0:
    st.info("👈 No data processed yet. Background sync is running — check the sidebar.")

else:
    if not st.session_state.atlas_rendered:
        with st.spinner("Loading data — first load only, subsequent interactions are instant…"):
            df_full = load_atlas_data()
        st.session_state.atlas_rendered = True
    else:
        df_full = load_atlas_data()

    if df_full is None or df_full.empty:
        st.warning("No records found after cleaning.")

    else:
        if selected_practice != st.session_state.last_practice_filter:
            st.session_state.last_practice_filter = selected_practice
            st.session_state.current_selection    = None
            st.session_state.last_predicate       = None

        if selected_practice == "All":
            df_filtered = df_full
        else:
            df_filtered = df_full[
                df_full["PRACTICE_AREA"] == selected_practice
            ].reset_index(drop=True)

        df_widget = _force_utf8(get_widget_df(df_filtered))

        _filter_txt = (
            f"filtered: <em>{selected_practice}</em>"
            if selected_practice != "All"
            else "all practice areas"
        )
        st.markdown(f"""
<div class="atlas-ready-banner">
  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#FF6200" stroke-width="2.5"><polyline points="20 6 9 17 4 12"/></svg>
  <span>Atlas ready &mdash; <strong>{len(df_filtered):,} records</strong> &nbsp;&middot;&nbsp; {_filter_txt}</span>
</div>
""", unsafe_allow_html=True)

        widget_key = f"atlas_{selected_practice.replace(' ', '_').replace('&', 'and')}"

        atlas_value = embedding_atlas(
            df_widget,
            text="USER_TEXT_CLEAN",
            x="projection_x",
            y="projection_y",
            neighbors="neighbors" if "neighbors" in df_widget.columns else None,
            show_table=True,
            show_charts=False,
            key=widget_key,
        )

        if atlas_value is not None:
            new_predicate = atlas_value.get("predicate") or None

            if new_predicate != st.session_state.last_predicate:
                st.session_state.last_predicate = new_predicate
                if new_predicate:
                    try:
                        conn  = duckdb.connect()
                        qobj  = conn.execute(
                            f"SELECT * FROM df_filtered WHERE {new_predicate}",
                            {"df_filtered": df_filtered},
                        )
                        st.session_state.current_selection = _duckdb_to_pandas_safe(qobj)
                        conn.close()
                    except Exception:
                        try:
                            qobj = duckdb.query_df(
                                df_filtered, "dataframe",
                                f"SELECT * FROM dataframe WHERE {new_predicate}"
                            )
                            st.session_state.current_selection = _duckdb_to_pandas_safe(qobj)
                        except Exception:
                            st.session_state.current_selection = None
                else:
                    st.session_state.current_selection = None

        selection_count = (
            len(st.session_state.current_selection)
            if st.session_state.current_selection is not None
            else 0
        )

        with st.expander(f"📋 Selected Data Points ({selection_count:,} items)", expanded=False):
            if selection_count > 0:
                st.dataframe(
                    st.session_state.current_selection,
                    height=300,
                    use_container_width=True,
                )

        st.markdown("---")

        with st.expander("💬 Ask AI your queries after selecting data points", expanded=False):

            st.caption(
                "🔒 *Questions and AI responses are logged for analytics — "
                "only a random session ID is stored, no personal identifiers.*"
            )

            if selection_count > 0:
                st.markdown(f"""
<div class="inline-banner success">
  <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="#FF6200" stroke-width="2.5"><polyline points="20 6 9 17 4 12"/></svg>
  <span><strong>{selection_count:,}</strong> data points loaded as AI context.</span>
</div>
""", unsafe_allow_html=True)
                if selection_count <= DIRECT_THRESHOLD:
                    st.caption(f"ℹ️ Direct send to AI (~5–10 s).")
                else:
                    n_chunks = (selection_count + CHUNK_SIZE - 1) // CHUNK_SIZE
                    st.markdown(f"""
<div class="inline-banner warning">
  <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="#C48A00" stroke-width="2.2"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>
  <span><strong>{selection_count:,}</strong> points will be processed in <strong>{n_chunks}</strong> chunks of {CHUNK_SIZE}. Estimated time: {n_chunks * 10}–{n_chunks * 20} s. &nbsp;💡 Select fewer than 1,000 for faster results.</span>
</div>
""", unsafe_allow_html=True)
            else:
                st.markdown("""
<div class="inline-banner info">
  <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="#4A6FA5" stroke-width="2.2"><circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>
  <span>Select data points using the <strong>color dropdown</strong> or <strong>lasso tool</strong> in the atlas above to provide context to the AI.</span>
</div>
""", unsafe_allow_html=True)

            chat_container = st.container(height=500)
            with chat_container:
                for message in st.session_state.atlas_chat_messages:
                    with st.chat_message(message["role"]):
                        st.markdown(message["content"])

            progress_placeholder = st.empty()
            user_input = st.chat_input("Ask the AI about the selected clusters…")

            if user_input:
                sel_size = selection_count
                st.session_state.atlas_chat_messages.append(
                    {"role": "user", "content": user_input}
                )
                context = build_context(
                    st.session_state.current_selection,
                    user_question=user_input,
                    progress_placeholder=progress_placeholder,
                )
                history_str = "".join(
                    f"{m['role'].capitalize()}: {m['content']}\n"
                    for m in st.session_state.atlas_chat_messages[-5:-1]
                )
                full_prompt = (
                    f"{SYSTEM_PROMPT}\n\n"
                    f"=== SELECTED DATA CONTEXT ===\n{context}\n=== END CONTEXT ===\n\n"
                    f"=== CHAT HISTORY ===\n{history_str}\nUser: {user_input}"
                )

                with chat_container:
                    with st.chat_message("user"):
                        st.markdown(user_input)
                    with st.chat_message("assistant"):
                        with st.spinner("Thinking…"):
                            t0            = time.time()
                            response_text = ws_client.ask(full_prompt)
                            latency       = time.time() - t0

                        if _render_ws_error(response_text):
                            response_text = (
                                "⚠️ AI service error — see the banner above. "
                                "Your question was not answered."
                            )
                        else:
                            st.markdown(response_text)

                        st.session_state.atlas_chat_messages.append(
                            {"role": "assistant", "content": response_text}
                        )

                log_query(
                    session_id     = st.session_state.session_id,
                    user_question  = user_input,
                    ai_response    = response_text,
                    selection_size = sel_size,
                    latency_sec    = latency,
                )
                progress_placeholder.empty()