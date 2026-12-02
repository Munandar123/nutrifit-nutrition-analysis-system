import base64
import html
import json
import time
import uuid
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler

from kamus_makanan import terjemahkan_kategori, terjemahkan_nama_makanan


# =========================================================
# 1. KONFIGURASI HALAMAN
# =========================================================

_BASE_DIR = Path(__file__).parent
LOGO_PATH = _BASE_DIR / "assets" / "nutrifit_logo.jpg"
if not LOGO_PATH.exists():
    LOGO_PATH = _BASE_DIR / "nutrifit_logo.jpg"

st.set_page_config(
    page_title="NutriFit | Dasbor Nutrisi Pintar",
    page_icon=str(LOGO_PATH) if LOGO_PATH.exists() else "🥗",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def load_logo_b64() -> str:
    for p in (_BASE_DIR / "assets" / "nutrifit_logo.jpg", _BASE_DIR / "nutrifit_logo.jpg"):
        if p.exists():
            return base64.b64encode(p.read_bytes()).decode("utf-8")
    return ""


# =========================================================
# 2. CUSTOM CSS
# =========================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif !important;
    }

    .stApp {
        background-color: #F4F6F8 !important;
        color: #17212B !important;
    }

    [data-testid="stAppViewContainer"] {
        background-color: #F4F6F8 !important;
    }

    [data-testid="stHeader"] {
        background-color: transparent !important;
    }

    .block-container {
        padding-top: 3.8rem !important;
        padding-bottom: 3rem !important;
        padding-left: 2.2rem !important;
        padding-right: 2.2rem !important;
        max-width: 1380px !important;
    }

    h1, h2, h3, h4 {
        color: #17212B !important;
        font-weight: 800 !important;
    }

    /* =========================
       SEMBUNYIKAN SIDEBAR & TOP NAVBAR
    ========================= */
    [data-testid="stSidebar"],
    [data-testid="collapsedControl"] {
        display: none !important;
    }

    .topbar-brand {
        display: flex;
        align-items: center;
        gap: 11px;
        padding: 4px 0;
    }

    .topbar-brand .brand-icon {
        width: 38px;
        height: 38px;
        background: linear-gradient(135deg, #C4F43B 0%, #9BD91C 100%);
        color: #151A20 !important;
        border-radius: 11px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 20px;
        font-weight: 800;
        box-shadow: 0 4px 12px rgba(155, 217, 28, 0.35);
    }

    .topbar-brand .brand-name {
        font-size: 21px;
        font-weight: 800;
        color: #17212B !important;
        letter-spacing: -0.7px;
        line-height: 1.1;
    }

    .topbar-brand .brand-name span {
        color: #65A30D !important;
    }

    .topbar-brand .brand-sub {
        font-size: 11px;
        color: #6B7785 !important;
        font-weight: 600;
    }

    /* Horizontal Top Navigation Pills */
    div[data-testid="stRadio"] > div[role="radiogroup"] {
        flex-direction: row !important;
        flex-wrap: wrap !important;
        gap: 6px !important;
        background: #FFFFFF;
        padding: 6px;
        border-radius: 14px;
        border: 1px solid #E5EAF0;
        box-shadow: 0 2px 10px rgba(20, 35, 50, 0.03);
    }

    div[data-testid="stRadio"] > div[role="radiogroup"] label {
        background-color: transparent;
        border-radius: 10px;
        padding: 8px 14px;
        margin: 0 !important;
        border: 1px solid transparent;
        transition: all 0.18s ease;
        cursor: pointer;
    }

    div[data-testid="stRadio"] > div[role="radiogroup"] label:hover {
        background-color: #F1F5F9;
    }

    div[data-testid="stRadio"] > div[role="radiogroup"] label:has(input:checked) {
        background-color: #C4F43B !important;
        border-color: #B2E624 !important;
    }

    div[data-testid="stRadio"] > div[role="radiogroup"] label:has(input:checked) p {
        color: #151A20 !important;
        font-weight: 700 !important;
    }

    div[data-testid="stRadio"] > div[role="radiogroup"] label p {
        color: #475467 !important;
        font-size: 13px !important;
        font-weight: 600 !important;
    }

    /* Sembunyikan lingkaran radio bawaan agar tampil seperti tab pill di semua versi Streamlit */
    div[data-testid="stRadio"] > div[role="radiogroup"] label > div:first-child,
    div[data-testid="stRadio"] [data-baseweb="radio"] > div:first-child,
    div[data-testid="stRadio"] input[type="radio"] {
        display: none !important;
    }

    /* Paksa warna label, placeholder, tombol +/- & tombol submit agar konsisten di Streamlit Cloud / Dark Mode */
    [data-testid="stWidgetLabel"] p,
    .stApp label {
        color: #17212B !important;
        font-weight: 600 !important;
    }

    .stApp input::placeholder {
        color: #6B7785 !important;
        opacity: 1 !important;
    }

    .stApp [data-baseweb="select"] svg {
        fill: #17212B !important;
    }

    [data-testid="stFormSubmitButton"] button {
        background-color: #C4F43B !important;
        color: #151A20 !important;
        border: 1px solid #B5E62A !important;
        border-radius: 10px !important;
        font-weight: 700 !important;
    }

    [data-testid="stFormSubmitButton"] button:hover {
        background-color: #B3E52B !important;
    }

    [data-testid="stNumberInput"] button {
        background-color: #F1F5F9 !important;
        color: #17212B !important;
        border: 1px solid #DCE2E8 !important;
    }

    [data-testid="stNumberInput"] button svg {
        fill: #17212B !important;
    }

    /* =========================
       RESPONSIF TABLET & HP
    ========================= */
    @media (max-width: 1024px) {
        .block-container {
            padding-left: 1.4rem !important;
            padding-right: 1.4rem !important;
        }
    }

    @media (max-width: 640px) {
        .block-container {
            padding-top: 1.2rem !important;
            padding-left: 0.9rem !important;
            padding-right: 0.9rem !important;
        }
        .hero-card {
            padding: 18px 16px !important;
        }
        .hero-title {
            font-size: 21px !important;
        }
        .macro-grid {
            grid-template-columns: repeat(2, 1fr) !important;
        }
        div[data-testid="stRadio"] > div[role="radiogroup"] {
            justify-content: center !important;
        }
        div[data-testid="stRadio"] > div[role="radiogroup"] label {
            padding: 7px 10px !important;
        }
        div[data-testid="stRadio"] > div[role="radiogroup"] label p {
            font-size: 12px !important;
        }
    }

    .brand {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 4px 0 18px 0;
    }

    .brand-icon {
        width: 42px;
        height: 42px;
        background: linear-gradient(135deg, #C4F43B 0%, #9BD91C 100%);
        color: #151A20 !important;
        border-radius: 12px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 22px;
        font-weight: 800;
        box-shadow: 0 6px 16px rgba(196, 244, 59, 0.25);
    }

    .brand-name {
        font-size: 24px;
        font-weight: 800;
        color: #FFFFFF !important;
        letter-spacing: -0.8px;
        line-height: 1.1;
    }

    .brand-name span {
        color: #C4F43B !important;
    }

    .brand-sub {
        font-size: 11px;
        color: #8B97A5 !important;
        font-weight: 500;
    }

    .sidebar-label {
        font-size: 11px;
        color: #7D8997 !important;
        font-weight: 700;
        letter-spacing: 1.4px;
        margin: 14px 0 8px 0;
        text-transform: uppercase;
    }

    [data-testid="stSidebar"] div[role="radiogroup"] {
        gap: 6px;
    }

    [data-testid="stSidebar"] div[role="radiogroup"] label {
        background-color: transparent;
        border-radius: 10px;
        padding: 10px 13px;
        margin: 0;
        border: 1px solid transparent;
        transition: all 0.18s ease;
    }

    [data-testid="stSidebar"] div[role="radiogroup"] label:hover {
        background-color: #232B34;
    }

    [data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
        background-color: #C4F43B !important;
        border-color: #C4F43B !important;
    }

    [data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) * {
        color: #151A20 !important;
        font-weight: 700 !important;
    }

    [data-testid="stSidebar"] div[role="radiogroup"] label p {
        color: inherit !important;
        font-size: 13px;
        font-weight: 600;
    }

    [data-testid="stSidebar"] input,
    [data-testid="stSidebar"] textarea {
        background-color: #222A33 !important;
        color: #FFFFFF !important;
        border: 1px solid #3A4450 !important;
        border-radius: 9px !important;
    }

    [data-testid="stSidebar"] [data-baseweb="select"] > div {
        background-color: #222A33 !important;
        border: 1px solid #3A4450 !important;
        border-radius: 9px !important;
    }

    [data-testid="stSidebar"] [data-baseweb="select"] * {
        color: #FFFFFF !important;
    }

    [data-testid="stSidebar"] [data-testid="stNumberInput"] button {
        background-color: #222A33 !important;
        border-color: #3A4450 !important;
    }

    [data-testid="stSidebar"] [data-testid="stNumberInput"] button svg {
        fill: #FFFFFF !important;
    }

    /* =========================
       BUTTONS & INPUTS
    ========================= */
    .stButton > button[kind="primary"] {
        background-color: #C4F43B !important;
        color: #151A20 !important;
        border: 1px solid #B5E62A !important;
        border-radius: 10px !important;
        font-weight: 700 !important;
        transition: all 0.18s ease;
    }

    .stButton > button[kind="primary"]:hover {
        background-color: #B3E52B !important;
        transform: translateY(-1px);
    }

    .stButton > button[kind="secondary"] {
        background-color: #FFFFFF !important;
        color: #17212B !important;
        border: 1px solid #D8E0E8 !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        transition: all 0.18s ease;
    }

    .stButton > button[kind="secondary"]:hover {
        border-color: #9BD91C !important;
        background-color: #F7FCEB !important;
    }

    .stApp input,
    .stApp textarea {
        background-color: #FFFFFF !important;
        color: #17212B !important;
        border: 1px solid #DCE2E8 !important;
        border-radius: 9px !important;
    }

    .stApp [data-baseweb="select"] > div {
        background-color: #FFFFFF !important;
        border: 1px solid #DCE2E8 !important;
        border-radius: 9px !important;
    }

    .stApp [data-baseweb="select"] * {
        color: #17212B !important;
    }

    /* =========================
       CARDS & COMPONENTS
    ========================= */
    .hero-card {
        background: linear-gradient(135deg, #FFFFFF 0%, #F9FCEE 100%);
        border: 1px solid #E2EAE0;
        border-radius: 18px;
        padding: 26px 28px;
        margin-bottom: 20px;
        box-shadow: 0 6px 24px rgba(20, 35, 50, 0.04);
    }

    .hero-top {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 12px;
        margin-bottom: 10px;
    }

    .green-pill {
        display: inline-block;
        background: #ECF8CC;
        color: #4A6D0C !important;
        font-size: 11px;
        font-weight: 700;
        padding: 5px 11px;
        border-radius: 999px;
        letter-spacing: 0.5px;
    }

    .neutral-pill {
        display: inline-block;
        background: #EEF2F6;
        color: #475467 !important;
        font-size: 11px;
        font-weight: 700;
        padding: 5px 11px;
        border-radius: 999px;
    }

    .warn-pill {
        display: inline-block;
        background: #FEF3C7;
        color: #92400E !important;
        font-size: 11px;
        font-weight: 700;
        padding: 4px 10px;
        border-radius: 999px;
    }

    .hero-title {
        font-size: 28px;
        color: #17212B !important;
        font-weight: 800;
        letter-spacing: -0.8px;
        margin: 4px 0 8px 0;
        line-height: 1.2;
    }

    .hero-text {
        font-size: 14px;
        line-height: 1.65;
        color: #596675 !important;
        max-width: 780px;
        margin: 0;
    }

    .stat-card {
        background: #FFFFFF;
        border: 1px solid #E5EAF0;
        border-radius: 16px;
        padding: 20px;
        box-shadow: 0 4px 18px rgba(20, 35, 50, 0.035);
        height: 100%;
    }

    .stat-label {
        font-size: 12.5px;
        color: #6B7785 !important;
        font-weight: 600;
        margin-bottom: 8px;
    }

    .stat-value {
        font-size: 27px;
        color: #17212B !important;
        font-weight: 800;
        letter-spacing: -0.8px;
        line-height: 1.15;
    }

    .stat-unit {
        font-size: 13px;
        color: #7A8795 !important;
        font-weight: 600;
    }

    .stat-note {
        font-size: 12px;
        color: #7A8795 !important;
        margin-top: 8px;
    }

    .surface-card {
        background: #FFFFFF;
        border: 1px solid #E5EAF0;
        border-radius: 16px;
        padding: 20px 22px;
        box-shadow: 0 4px 18px rgba(20, 35, 50, 0.03);
        margin-bottom: 14px;
    }

    .food-card {
        background: #FFFFFF;
        border: 1px solid #E5EAF0;
        border-radius: 16px;
        padding: 20px;
        box-shadow: 0 4px 16px rgba(20, 35, 50, 0.035);
        margin-bottom: 10px;
    }

    .food-header {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 10px;
        margin-bottom: 8px;
    }

    .food-title {
        font-size: 16px;
        font-weight: 800;
        color: #17212B !important;
        line-height: 1.35;
        margin: 6px 0 2px 0;
    }

    .food-cat {
        font-size: 12px;
        color: #6B7785 !important;
        margin-bottom: 12px;
    }

    .macro-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 8px;
        padding-top: 12px;
        border-top: 1px solid #EEF2F6;
    }

    .macro-cell {
        background: #F8FAFC;
        border-radius: 10px;
        padding: 8px 10px;
    }

    .macro-cell-lbl {
        font-size: 11px;
        color: #7A8795 !important;
        font-weight: 600;
    }

    .macro-cell-val {
        font-size: 14px;
        color: #17212B !important;
        font-weight: 800;
    }

    .kv-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 8px 0;
        border-bottom: 1px dashed #EDF1F5;
        font-size: 13.5px;
    }

    .kv-row:last-child {
        border-bottom: none;
        padding-bottom: 0;
    }

    .kv-label {
        color: #596675 !important;
    }

    .kv-val {
        color: #17212B !important;
        font-weight: 700;
    }

    .section-title {
        font-size: 20px;
        color: #17212B !important;
        font-weight: 800;
        margin: 6px 0 2px 0;
    }

    .section-subtitle {
        font-size: 13px;
        color: #6B7785 !important;
        margin-bottom: 14px;
    }

    .info-box {
        background: #EFF8D8;
        border-left: 4px solid #8CC618;
        border-radius: 10px;
        padding: 13px 16px;
        color: #364D14 !important;
        font-size: 13px;
        line-height: 1.6;
        margin-top: 10px;
    }

    .progress-wrap {
        margin-bottom: 16px;
    }

    .progress-head {
        display: flex;
        justify-content: space-between;
        font-size: 13.5px;
        margin-bottom: 6px;
    }

    .progress-track {
        width: 100%;
        height: 11px;
        background: #E9EDF2;
        border-radius: 999px;
        overflow: hidden;
    }

    .progress-fill {
        height: 100%;
        border-radius: 999px;
    }

    .footer {
        border-top: 1px solid #E1E6EB;
        margin-top: 32px;
        padding-top: 18px;
        font-size: 12px;
        color: #7A8795 !important;
        text-align: center;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid #E5EAF0;
        border-radius: 12px;
        overflow: hidden;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# 3. KONSTANTA, KATEGORI, DAN PEMROSESAN DATA
# =========================================================

FITUR_MAKRO = ["calories", "protein", "carbs", "fat"]

TUJUAN_KONFIG = {
    "Menurunkan Berat Badan": {
        "faktor_kalori": 0.85,
        "rasio": (30, 40, 30),
        "deskripsi": "Pengurangan ~15% kalori dengan protein lebih tinggi untuk menjaga massa otot.",
        "tag": "TURUNKAN BERAT",
    },
    "Menjaga Berat Badan": {
        "faktor_kalori": 1.00,
        "rasio": (20, 50, 30),
        "deskripsi": "Keseimbangan energi harian dengan pembagian gizi makro yang seimbang.",
        "tag": "JAGA BERAT BADAN",
    },
    "Menambah Massa Otot": {
        "faktor_kalori": 1.15,
        "rasio": (25, 50, 25),
        "deskripsi": "Tambahan ~15% kalori dengan dukungan protein dan karbohidrat optimal.",
        "tag": "NAIKKAN MASSA OTOT",
    },
    "Kustom": {
        "faktor_kalori": 1.00,
        "rasio": (25, 45, 30),
        "deskripsi": "Pembagian gizi makro dan penyesuaian kalori diatur sesuai pilihan Anda.",
        "tag": "TARGET KUSTOM",
    },
}

AKTIVITAS_KONFIG = {
    "Sangat Jarang": (1.2, "Aktivitas minimal / kerja di depan meja"),
    "Jarang": (1.375, "Olahraga ringan 1–3 hari/minggu"),
    "Cukup": (1.55, "Olahraga sedang 3–5 hari/minggu"),
    "Aktif": (1.725, "Olahraga intens 6–7 hari/minggu"),
    "Sangat Aktif": (1.9, "Latihan berat / pekerjaan fisik harian"),
}

KATEGORI_MAP = {
    "Apples": "Buah & Jus",
    "Dried fruits": "Buah & Jus",
    "Bananas": "Buah & Jus",
    "Citrus fruits": "Buah & Jus",
    "Grapes": "Buah & Jus",
    "Mango and papaya": "Buah & Jus",
    "Pears": "Buah & Jus",
    "Strawberries": "Buah & Jus",
    "Blueberries and other berries": "Buah & Jus",
    "Fruits and Fruit Juices": "Buah & Jus",
    "Apple juice": "Buah & Jus",
    "Other fruit juice": "Buah & Jus",
    "Fruit drinks": "Buah & Jus",
    "Other fruits and fruit salads": "Buah & Jus",
    "Vegetables and Vegetable Products": "Sayur & Kentang",
    "Tomatoes": "Sayur & Kentang",
    "Onions": "Sayur & Kentang",
    "White potatoes, baked or boiled": "Sayur & Kentang",
    "Other red and orange vegetables": "Sayur & Kentang",
    "Other vegetables and combinations": "Sayur & Kentang",
    "Vegetable dishes": "Sayur & Kentang",
    "Vegetable juice": "Sayur & Kentang",
    "Vegetables on a sandwich": "Sayur & Kentang",
    "Coleslaw, non-lettuce salads": "Sayur & Kentang",
    "Mashed potatoes and white potato mixtures": "Sayur & Kentang",
    "Fried vegetables": "Sayur & Kentang",
    "Dairy and Egg Products": "Susu, Yogurt & Penutup",
    "Flavored milk, reduced fat": "Susu, Yogurt & Penutup",
    "Flavored milk, whole": "Susu, Yogurt & Penutup",
    "Ice cream and frozen dairy desserts": "Susu, Yogurt & Penutup",
    "Pudding": "Susu, Yogurt & Penutup",
    "Baked Products": "Roti, Kue & Manisan",
    "Yeast breads": "Roti, Kue & Manisan",
    "Rolls and buns": "Roti, Kue & Manisan",
    "Cakes and pies": "Roti, Kue & Manisan",
    "Sweets": "Roti, Kue & Manisan",
    "Jams, syrups, toppings": "Roti, Kue & Manisan",
    "Snacks": "Camilan & Keripik",
    "Potato chips": "Camilan & Keripik",
    "Tortilla, corn, other chips": "Camilan & Keripik",
    "Fast Foods": "Makanan Utama & Olahan",
    "Restaurant Foods": "Makanan Utama & Olahan",
    "Meat mixed dishes": "Makanan Utama & Olahan",
    "Rice mixed dishes": "Makanan Utama & Olahan",
    "Pasta mixed dishes, excludes macaroni and cheese": "Makanan Utama & Olahan",
    "Seafood mixed dishes": "Makanan Utama & Olahan",
    "Stir-fry and soy-based sauce mixtures": "Makanan Utama & Olahan",
    "Pork Products": "Makanan Utama & Olahan",
    "Bean, pea, legume dishes": "Makanan Utama & Olahan",
    "Soups, cream-based": "Makanan Utama & Olahan",
    "Soups, broth-based": "Makanan Utama & Olahan",
    "French fries and other fried white potatoes": "Makanan Utama & Olahan",
    "Beverages": "Minuman",
    "Liquor and cocktails": "Minuman",
}


def petakan_grup_makanan(kategori_asal: str) -> str:
    return KATEGORI_MAP.get(str(kategori_asal).strip(), "Saus, Bumbu & Lainnya")


@st.cache_data
def load_data(koreksi_kj: bool = True):
    lokasi_file = Path(__file__).parent / "Food_Nutrition_Dataset.csv"
    if not lokasi_file.exists():
        return None, (
            "Dataset Food_Nutrition_Dataset.csv tidak ditemukan. "
            "Letakkan file CSV di folder yang sama dengan app.py."
        )

    try:
        df = pd.read_csv(lokasi_file)
    except Exception as error:
        return None, f"Gagal membaca dataset: {error}"

    df.columns = df.columns.astype(str).str.strip().str.lower()
    kolom_wajib = ["food_name"] + FITUR_MAKRO
    kolom_hilang = [k for k in kolom_wajib if k not in df.columns]
    if kolom_hilang:
        return None, (
            "Kolom dataset belum sesuai. Kolom wajib: "
            + ", ".join(kolom_wajib)
            + ". Tidak ditemukan: "
            + ", ".join(kolom_hilang)
        )

    if "category" not in df.columns:
        df["category"] = "Umum"
    else:
        df["category"] = df["category"].fillna("Umum").astype(str).str.strip()

    for mikronutrien in ["iron", "vitamin_c"]:
        if mikronutrien not in df.columns:
            df[mikronutrien] = 0.0
        else:
            df[mikronutrien] = pd.to_numeric(df[mikronutrien], errors="coerce").fillna(0.0).clip(lower=0.0)

    for kolom in FITUR_MAKRO:
        df[kolom] = pd.to_numeric(df[kolom], errors="coerce")

    df = df.dropna(subset=kolom_wajib).copy()
    df = df[(df[FITUR_MAKRO] >= 0).all(axis=1)]
    df = df.drop_duplicates(subset=["food_name"]).reset_index(drop=True)

    if df.empty:
        return None, "Dataset tidak memiliki data makanan yang valid."

    # Deteksi baris yang kalorinya tampak tercatat dalam kJ (~4.184x Atwater kcal)
    atwater_kcal = (4 * df["protein"]) + (4 * df["carbs"]) + (9 * df["fat"])
    rasio_kj = np.where(atwater_kcal > 15, df["calories"] / atwater_kcal, 1.0)
    terindikasi_kj = (rasio_kj >= 3.3) & (rasio_kj <= 4.9) & (df["calories"] > 250)

    df["calories_raw"] = df["calories"]
    df["terindikasi_kj"] = terindikasi_kj
    if koreksi_kj:
        df["calories"] = np.where(terindikasi_kj, df["calories_raw"] / 4.184, df["calories_raw"])

    df["grup_makanan"] = df["category"].apply(petakan_grup_makanan)
    df["food_name_id"] = df["food_name"].apply(terjemahkan_nama_makanan)
    df["category_id"] = df["category"].apply(terjemahkan_kategori)
    return df, None


def hitung_kebutuhan_kalori(usia: int, jenis_kelamin: str, berat: float, tinggi: float, faktor_aktivitas: float):
    offset = 5 if jenis_kelamin == "Pria" else -161
    bmr = (10 * berat) + (6.25 * tinggi) - (5 * usia) + offset
    tdee = bmr * faktor_aktivitas
    return bmr, tdee


def hitung_bmi(berat: float, tinggi: float) -> float:
    tinggi_meter = tinggi / 100.0
    return berat / (tinggi_meter ** 2)


def kategori_bmi(bmi: float) -> tuple[str, str]:
    if bmi < 18.5:
        return "Berat badan kurang", "#3B82F6"
    if bmi < 25:
        return "Berat badan normal", "#16A34A"
    if bmi < 30:
        return "Berat badan berlebih", "#D97706"
    return "Obesitas", "#DC2626"


def rentang_berat_ideal(tinggi: float) -> tuple[float, float]:
    h2 = (tinggi / 100.0) ** 2
    return 18.5 * h2, 24.9 * h2


def format_angka(angka: float, desimal: int = 0) -> str:
    formatted = f"{angka:,.{desimal}f}"
    return formatted.replace(",", "X").replace(".", ",").replace("X", ".")


def hitung_cbf_dengan_detail(
    df: pd.DataFrame,
    target_nutrisi: list[float],
    jumlah: int = 6,
    grup_filter: str = "Semua",
    kata_kunci: str = "",
    metode: str = "Content-Based Filtering (Cosine Similarity)",
    bobot_kedekatan: float = 0.65,
    kecualikan_grup: tuple[str, ...] = (),
    kecualikan_nama: tuple[str, ...] = (),
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    if df is None or df.empty:
        return pd.DataFrame(), pd.DataFrame(), {}

    kandidat = df.copy()
    if kecualikan_grup:
        kandidat = kandidat[~kandidat["grup_makanan"].isin(kecualikan_grup)]
    if kecualikan_nama:
        kandidat = kandidat[~kandidat["food_name"].isin(kecualikan_nama)]

    if grup_filter and grup_filter != "Semua":
        kandidat = kandidat[kandidat["grup_makanan"] == grup_filter]

    if kata_kunci.strip():
        kunci = kata_kunci.strip().lower()
        kandidat = kandidat[
            kandidat["food_name_id"].str.lower().str.contains(kunci, regex=False)
            | kandidat["food_name"].str.lower().str.contains(kunci, regex=False)
            | kandidat["category_id"].str.lower().str.contains(kunci, regex=False)
            | kandidat["category"].str.lower().str.contains(kunci, regex=False)
        ]

    if kandidat.empty:
        return pd.DataFrame(), pd.DataFrame(), {}

    # Tahap 1: Normalisasi Min-Max [0, 1] terhadap seluruh dataset agar konsisten
    scaler = MinMaxScaler()
    scaler.fit(df[FITUR_MAKRO].astype(float))

    matriks_scaled = scaler.transform(kandidat[FITUR_MAKRO].astype(float))
    target_df = pd.DataFrame([target_nutrisi], columns=FITUR_MAKRO, dtype=float)
    target_scaled = scaler.transform(target_df)
    target_arr = target_df.to_numpy()

    # Tahap 2: Hitung komponen Cosine Similarity secara eksplisit (A·B / (||A|| * ||B||))
    vec_a = target_scaled[0]
    norm_a = float(np.linalg.norm(vec_a))
    dot_products = matriks_scaled @ vec_a
    norm_b = np.linalg.norm(matriks_scaled, axis=1)
    sim_cosine = np.clip(cosine_similarity(target_scaled, matriks_scaled)[0], 0.0, 1.0)

    # Pembanding opsional: kedekatan jarak kalori & gram absolut terhadap target porsi
    bobot_fitur = np.array([0.40, 0.25, 0.20, 0.15])
    denom = np.maximum(target_arr[0], np.array([50.0, 5.0, 10.0, 5.0]))
    selisih_rel = np.abs(kandidat[FITUR_MAKRO].astype(float).values - target_arr[0]) / denom
    jarak_terbobot = (selisih_rel * bobot_fitur).sum(axis=1)
    skor_kedekatan = 1.0 / (1.0 + jarak_terbobot)

    kandidat["norm_calories"] = matriks_scaled[:, 0]
    kandidat["norm_protein"] = matriks_scaled[:, 1]
    kandidat["norm_carbs"] = matriks_scaled[:, 2]
    kandidat["norm_fat"] = matriks_scaled[:, 3]
    kandidat["dot_product"] = dot_products
    kandidat["norm_item"] = norm_b
    kandidat["skor_cosine"] = sim_cosine
    kandidat["skor_kedekatan"] = skor_kedekatan

    if metode == "CBF + Pembobotan Kedekatan Kalori":
        kandidat["similarity"] = (bobot_kedekatan * skor_kedekatan) + ((1.0 - bobot_kedekatan) * sim_cosine)
    else:
        kandidat["similarity"] = sim_cosine

    vektor_target_df = pd.DataFrame(
        {
            "Fitur Nutrisi": ["Kalori (kkal)", "Protein (g)", "Karbohidrat (g)", "Lemak (g)"],
            "Nilai Minimum Dataset": [round(float(v), 2) for v in scaler.data_min_],
            "Nilai Maksimum Dataset": [round(float(v), 2) for v in scaler.data_max_],
            "Nilai Target Pengguna": [round(v, 2) for v in target_nutrisi],
            "Hasil Normalisasi Min-Max": [round(float(v), 4) for v in vec_a],
        }
    )

    hasil_top = kandidat.sort_values(by="similarity", ascending=False).head(jumlah).reset_index(drop=True)

    meta_cbf = {
        "norm_pengguna": norm_a,
        "rata_cosine": float(hasil_top["skor_cosine"].mean()) if not hasil_top.empty else 0.0,
        "precision_80": float((hasil_top["skor_cosine"] >= 0.80).mean() * 100) if not hasil_top.empty else 0.0,
    }
    return hasil_top, vektor_target_df, meta_cbf


def ambil_rekomendasi(
    df: pd.DataFrame,
    target_nutrisi: list[float],
    jumlah: int = 6,
    grup_filter: str = "Semua",
    kata_kunci: str = "",
    metode: str = "Content-Based Filtering (Cosine Similarity)",
) -> pd.DataFrame:
    hasil, _, _ = hitung_cbf_dengan_detail(
        df=df,
        target_nutrisi=target_nutrisi,
        jumlah=jumlah,
        grup_filter=grup_filter,
        kata_kunci=kata_kunci,
        metode=metode,
    )
    return hasil


GRUP_NON_MENU_UTAMA = (
    "Saus, Bumbu & Lainnya",
    "Camilan & Keripik",
)


def buat_paket_menu_harian(
    df: pd.DataFrame,
    target_kal: float,
    target_p: float,
    target_k: float,
    target_l: float,
    saring_bumbu: bool = True,
    metode: str = "Content-Based Filtering (Cosine Similarity)",
) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()

    jadwal = [
        ("Sarapan (25%)", 0.25),
        ("Makan Siang (40%)", 0.40),
        ("Makan Malam (35%)", 0.35),
    ]
    terpilih_nama: list[str] = []
    baris_paket: list[dict] = []
    grup_skip = GRUP_NON_MENU_UTAMA if saring_bumbu else ()

    for nama_waktu, proporsi in jadwal:
        target_slot = [target_kal * proporsi, target_p * proporsi, target_k * proporsi, target_l * proporsi]
        kandidat, _, _ = hitung_cbf_dengan_detail(
            df=df,
            target_nutrisi=target_slot,
            jumlah=1,
            metode=metode,
            kecualikan_grup=grup_skip,
            kecualikan_nama=tuple(terpilih_nama),
        )
        if kandidat.empty:
            kandidat, _, _ = hitung_cbf_dengan_detail(
                df=df,
                target_nutrisi=target_slot,
                jumlah=1,
                metode=metode,
                kecualikan_nama=tuple(terpilih_nama),
            )
        if not kandidat.empty:
            item = kandidat.iloc[0]
            terpilih_nama.append(str(item["food_name"]))
            baris_paket.append(
                {
                    "Waktu Makan": nama_waktu,
                    "Nama Makanan": str(item["food_name_id"]),
                    "Kelompok": str(item["grup_makanan"]),
                    "Target Kalori (kkal)": round(target_slot[0]),
                    "Kalori Menu (kkal)": round(float(item["calories"])),
                    "Protein (g)": round(float(item["protein"]), 1),
                    "Karbohidrat (g)": round(float(item["carbs"]), 1),
                    "Lemak (g)": round(float(item["fat"]), 1),
                    "Cosine Similarity": round(float(item["skor_cosine"]), 4),
                    "Skor Akhir": round(float(item["similarity"]), 4),
                    "_raw": item,
                }
            )

    return pd.DataFrame(baris_paket)


# =========================================================
# 4. KOMPONEN TAMPILAN HTML (SELF-CONTAINED)
# =========================================================

def esc(val) -> str:
    return html.escape(str(val))


def render_html(markup: str):
    cleaned = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def render_hero(pill: str, judul: str, teks: str, badge_kanan: str = ""):
    kanan_html = f'<span class="neutral-pill">{esc(badge_kanan)}</span>' if badge_kanan else ""
    render_html(
        f"""
        <div class="hero-card">
            <div class="hero-top">
                <span class="green-pill">{esc(pill)}</span>
                {kanan_html}
            </div>
            <div class="hero-title">{esc(judul)}</div>
            <p class="hero-text">{esc(teks)}</p>
        </div>
        """
    )


def render_header(judul: str, deskripsi: str):
    render_html(
        f"""
        <div style="margin-bottom: 14px;">
            <div class="section-title" style="font-size:24px;">{esc(judul)}</div>
            <div class="section-subtitle" style="margin-bottom:0;">{esc(deskripsi)}</div>
        </div>
        """
    )


def render_stat_card(judul: str, nilai: str, satuan: str = "", catatan: str = ""):
    unit_html = f' <span class="stat-unit">{esc(satuan)}</span>' if satuan else ""
    note_html = f'<div class="stat-note">{esc(catatan)}</div>' if catatan else ""
    render_html(
        f"""
        <div class="stat-card">
            <div class="stat-label">{esc(judul)}</div>
            <div class="stat-value">{esc(nilai)}{unit_html}</div>
            {note_html}
        </div>
        """
    )


def render_kv_card(judul: str, baris: list[tuple[str, str]], subjudul: str = ""):
    rows_html = "".join(
        f'<div class="kv-row"><span class="kv-label">{esc(k)}</span><span class="kv-val">{esc(v)}</span></div>'
        for k, v in baris
    )
    sub_html = f'<div style="font-size:12px; color:#7A8795; margin-bottom:10px;">{esc(subjudul)}</div>' if subjudul else ""
    render_html(
        f"""
        <div class="surface-card">
            <div style="font-size:15px; font-weight:800; color:#17212B; margin-bottom:4px;">{esc(judul)}</div>
            {sub_html}
            {rows_html}
        </div>
        """
    )


def render_food_card(makanan: pd.Series, badge: str):
    skor_pct = min(max(float(makanan["similarity"]) * 100, 0.0), 100.0)
    kj_badge = '<span class="warn-pill">Konversi kJ → kkal</span>' if bool(makanan.get("terindikasi_kj", False)) else ""
    nama_id = makanan.get("food_name_id", makanan["food_name"])
    kat_id = makanan.get("category_id", makanan["category"])
    render_html(
        f"""
        <div class="food-card">
            <div class="food-header">
                <span class="green-pill">{esc(badge)}</span>
                <span class="neutral-pill">Kecocokan {skor_pct:.1f}%</span>
            </div>
            <div class="food-title">{esc(nama_id)}</div>
            <div class="food-cat">{esc(makanan["grup_makanan"])} &bull; {esc(kat_id)} {kj_badge}</div>
            <div class="macro-grid">
                <div class="macro-cell">
                    <div class="macro-cell-lbl">Kalori</div>
                    <div class="macro-cell-val">{makanan["calories"]:.0f} kkal</div>
                </div>
                <div class="macro-cell">
                    <div class="macro-cell-lbl">Protein</div>
                    <div class="macro-cell-val">{makanan["protein"]:.1f} g</div>
                </div>
                <div class="macro-cell">
                    <div class="macro-cell-lbl">Karbo</div>
                    <div class="macro-cell-val">{makanan["carbs"]:.1f} g</div>
                </div>
                <div class="macro-cell">
                    <div class="macro-cell-lbl">Lemak</div>
                    <div class="macro-cell-val">{makanan["fat"]:.1f} g</div>
                </div>
            </div>
        </div>
        """
    )


def render_macro_bars(makro_list: list[tuple[str, float, int, float, str]]):
    blocks = []
    for nama_makro, gram, persen, kkal, warna in makro_list:
        blocks.append(
            f'<div class="progress-wrap">'
            f'<div class="progress-head">'
            f'<span style="color:#17212B; font-weight:700;">{esc(nama_makro)}</span>'
            f'<span style="color:#596675; font-weight:600;">{gram:.0f} g &bull; {format_angka(kkal)} kkal ({persen}%)</span>'
            f'</div>'
            f'<div class="progress-track">'
            f'<div class="progress-fill" style="width:{persen}%; background:{warna};"></div>'
            f'</div>'
            f'</div>'
        )
    render_html(f'<div class="surface-card">{"".join(blocks)}</div>')


def render_steps_card(judul: str, langkah_list: list[tuple[str, str]]):
    items_html = "".join(
        f'<div style="padding:10px 0; border-bottom:1px dashed #EDF1F5;">'
        f'<div style="font-size:13.5px; font-weight:700; color:#17212B; margin-bottom:3px;">{esc(judul_step)}</div>'
        f'<div style="font-size:13px; color:#596675; line-height:1.55;">{esc(isi_step)}</div>'
        f'</div>'
        for judul_step, isi_step in langkah_list
    )
    render_html(
        f'<div class="surface-card">'
        f'<div style="font-size:15px; font-weight:800; color:#17212B; margin-bottom:6px;">{esc(judul)}</div>'
        f'{items_html}'
        f'</div>'
    )


def render_info_box(teks_html: str):
    render_html(f'<div class="info-box">{teks_html}</div>')


def render_footer():
    render_html(
        '<div class="footer">NutriFit &nbsp;&bull;&nbsp; Sistem Rekomendasi Menu Makanan Berdasarkan Kebutuhan Kalori Harian Menggunakan Metode Content-Based Filtering</div>'
    )


# =========================================================
# 5. STATE MEAL PLANNER, RIWAYAT UJI & CALLBACK
# =========================================================

SESSIONS_DIR = Path(__file__).parent / ".nutrifit_sessions"
SESSIONS_DIR.mkdir(exist_ok=True)


def ambil_state_file() -> Path:
    sid = st.query_params.get("sid", "")
    if not sid or not str(sid).isalnum():
        sid = uuid.uuid4().hex[:10]
        st.query_params["sid"] = sid
    return SESSIONS_DIR / f"state_{sid}.json"


STATE_FILE = ambil_state_file()
KEYS_SIMPAN = (
    "profil_dianalisis",
    "nama_pengguna",
    "berat_pengguna",
    "tinggi_pengguna",
    "usia_pengguna",
    "gender_pengguna",
    "aktivitas_pengguna",
    "tujuan_pengguna",
    "koreksi_kj",
    "meal_plan",
    "riwayat_uji",
)


def muat_state_lokal():
    if not STATE_FILE.exists():
        return
    try:
        data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        for k in KEYS_SIMPAN:
            if k in data and k not in st.session_state:
                st.session_state[k] = data[k]
    except Exception:
        pass


def simpan_state_lokal():
    try:
        payload = {k: st.session_state.get(k) for k in KEYS_SIMPAN if k in st.session_state}
        STATE_FILE.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


muat_state_lokal()

if "meal_plan" not in st.session_state:
    st.session_state["meal_plan"] = []

if "profil_dianalisis" not in st.session_state:
    st.session_state["profil_dianalisis"] = False

if "pending_log" not in st.session_state:
    st.session_state["pending_log"] = False
    simpan_state_lokal()

if "form_error" not in st.session_state:
    st.session_state["form_error"] = False

if "riwayat_uji" not in st.session_state:
    st.session_state["riwayat_uji"] = []


def terapkan_form_utama():
    nama_val = str(st.session_state.get("form_nama") or "").strip()
    berat_val = st.session_state.get("form_berat")
    tinggi_val = st.session_state.get("form_tinggi")
    usia_val = st.session_state.get("form_usia")
    gender_val = st.session_state.get("form_gender")
    akt_val = st.session_state.get("form_aktivitas")

    if not nama_val or berat_val is None or tinggi_val is None or usia_val is None or not gender_val or not akt_val:
        st.session_state["form_error"] = True
        st.session_state["profil_dianalisis"] = False
        return

    st.session_state["form_error"] = False
    st.session_state["nama_pengguna"] = nama_val
    st.session_state["berat_pengguna"] = int(berat_val)
    st.session_state["tinggi_pengguna"] = int(tinggi_val)
    st.session_state["usia_pengguna"] = int(usia_val)
    st.session_state["gender_pengguna"] = gender_val
    st.session_state["aktivitas_pengguna"] = akt_val
    st.session_state["tujuan_pengguna"] = "Menjaga Berat Badan"
    st.session_state["profil_dianalisis"] = True
    st.session_state["pending_log"] = True
    st.session_state["show_loading"] = True
    simpan_state_lokal()


def mulai_analisis_sidebar():
    st.session_state["profil_dianalisis"] = True
    st.session_state["pending_log"] = True
    st.session_state["show_loading"] = True
    simpan_state_lokal()


def reset_analisis():
    st.session_state["profil_dianalisis"] = False
    simpan_state_lokal()


def tambah_ke_meal_plan(makanan: pd.Series, waktu_makan: str = "Makan Siang"):
    st.session_state["meal_plan"].append(
        {
            "waktu": waktu_makan,
            "food_name": str(makanan.get("food_name_id", makanan["food_name"])),
            "grup": str(makanan["grup_makanan"]),
            "porsi": 1.0,
            "calories": float(makanan["calories"]),
            "protein": float(makanan["protein"]),
            "carbs": float(makanan["carbs"]),
            "fat": float(makanan["fat"]),
            "iron": float(makanan.get("iron", 0.0)),
            "vitamin_c": float(makanan.get("vitamin_c", 0.0)),
        }
    )


# =========================================================
# 6. TOP NAVIGATION BAR & DATA PROFIL
# =========================================================

DEFAULTS_PROFIL = {
    "nama_pengguna": "",
    "berat_pengguna": 68,
    "tinggi_pengguna": 170,
    "usia_pengguna": 25,
    "gender_pengguna": "Pria",
    "aktivitas_pengguna": "Cukup",
    "tujuan_pengguna": "Menjaga Berat Badan",
    "koreksi_kj": True,
}
for k_def, v_def in DEFAULTS_PROFIL.items():
    if k_def not in st.session_state:
        st.session_state[k_def] = v_def

nav_col_brand, nav_col_menu, nav_col_aksi = st.columns([1.15, 2.75, 0.65], vertical_alignment="center")
with nav_col_brand:
    logo_b64 = load_logo_b64()
    if logo_b64:
        render_html(
            f"""
            <div class="topbar-brand">
                <img src="data:image/jpeg;base64,{logo_b64}" alt="NutriFit by Nandar" style="height:46px; width:auto; border-radius:10px; object-fit:contain;" />
            </div>
            """
        )
    else:
        render_html(
            """
            <div class="topbar-brand">
                <div class="brand-icon">N</div>
                <div>
                    <div class="brand-name">Nutri<span>Fit</span></div>
                    <div class="brand-sub">Content-Based Filtering</div>
                </div>
            </div>
            """
        )

if st.session_state.get("show_loading", False):
    logo_b64_load = load_logo_b64()
    img_load = (
        f'<img src="data:image/jpeg;base64,{logo_b64_load}" alt="NutriFit" style="width:220px; max-width:75%; border-radius:16px; margin-bottom:16px; animation: pulseLogo 1.2s ease-in-out infinite;" />'
        if logo_b64_load
        else '<div style="font-size:32px; font-weight:800; color:#17212B; margin-bottom:12px;">NutriFit</div>'
    )
    placeholder_load = st.empty()
    with placeholder_load.container():
        st.markdown(
            f"""
            <style>
            @keyframes pulseLogo {{
                0% {{ transform: scale(0.97); opacity: 0.85; }}
                50% {{ transform: scale(1.03); opacity: 1; }}
                100% {{ transform: scale(0.97); opacity: 0.85; }}
            }}
            </style>
            <div style="display:flex; flex-direction:column; align-items:center; justify-content:center; padding:60px 20px; background:#FFFFFF; border:1px solid #E5EAF0; border-radius:18px; margin:20px 0; text-align:center;">
                {img_load}
                <div style="font-size:17px; font-weight:700; color:#17212B;">Menghitung kebutuhan kalori &amp; menyusun rekomendasi menu...</div>
                <div style="font-size:13px; color:#6B7785; margin-top:6px;">Content-Based Filtering • Min-Max Normalization &amp; Cosine Similarity</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    time.sleep(1.1)
    st.session_state["show_loading"] = False
    placeholder_load.empty()

with nav_col_menu:
    halaman = st.radio(
        "Navigasi",
        ["Beranda", "Analisis Nutrisi", "Uji & Penjelasan Metode"],
        horizontal=True,
        label_visibility="collapsed",
        key="menu_navigasi",
    )

with nav_col_aksi:
    if st.session_state["profil_dianalisis"]:
        st.button("Ubah Data", width="stretch", type="secondary", on_click=reset_analisis)

st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

nama = str(st.session_state["nama_pengguna"])
berat = int(st.session_state["berat_pengguna"])
tinggi = int(st.session_state["tinggi_pengguna"])
usia = int(st.session_state["usia_pengguna"])
jenis_kelamin = str(st.session_state["gender_pengguna"])
aktivitas = str(st.session_state["aktivitas_pengguna"])
tujuan = str(st.session_state["tujuan_pengguna"])
koreksi_kj = bool(st.session_state["koreksi_kj"])

faktor_kalori_kustom = TUJUAN_KONFIG[tujuan]["faktor_kalori"]
pct_p, pct_k, pct_l = TUJUAN_KONFIG[tujuan]["rasio"]


# =========================================================
# 7. PERHITUNGAN PROFIL & LOAD DATASET
# =========================================================

faktor_aktivitas, deskripsi_aktivitas = AKTIVITAS_KONFIG[aktivitas]
bmr, tdee = hitung_kebutuhan_kalori(usia, jenis_kelamin, berat, tinggi, faktor_aktivitas)
target_kalori_harian = tdee * faktor_kalori_kustom
bmi = hitung_bmi(berat, tinggi)
kategori_bmi_teks, warna_bmi = kategori_bmi(bmi)
bb_ideal_min, bb_ideal_max = rentang_berat_ideal(tinggi)
kebutuhan_air_liter = (berat * 35) / 1000.0

kkal_protein = target_kalori_harian * (pct_p / 100.0)
kkal_karbo = target_kalori_harian * (pct_k / 100.0)
kkal_lemak = target_kalori_harian * (pct_l / 100.0)

protein_harian = kkal_protein / 4.0
karbo_harian = kkal_karbo / 4.0
lemak_harian = kkal_lemak / 9.0

porsi_utama = target_kalori_harian / 3.0
protein_porsi = protein_harian / 3.0
karbo_porsi = karbo_harian / 3.0
lemak_porsi = lemak_harian / 3.0

target_nutrisi_porsi = [porsi_utama, protein_porsi, karbo_porsi, lemak_porsi]

df, error_dataset = load_data(koreksi_kj=koreksi_kj)
nama_tampil = nama.strip() if nama.strip() else "Pengguna NutriFit"

if st.session_state["pending_log"] and df is not None and not df.empty:
    top1_df, _, _ = hitung_cbf_dengan_detail(df, target_nutrisi_porsi, jumlah=1)
    top1_nama = str(top1_df.iloc[0]["food_name_id"]) if not top1_df.empty else "-"
    top1_cos = round(float(top1_df.iloc[0]["skor_cosine"]), 4) if not top1_df.empty else 0.0
    st.session_state["riwayat_uji"].append(
        {
            "Uji Ke": len(st.session_state["riwayat_uji"]) + 1,
            "Nama": nama_tampil,
            "Gender": jenis_kelamin,
            "Usia": usia,
            "BB (kg)": berat,
            "TB (cm)": tinggi,
            "Aktivitas": aktivitas,
            "Tujuan": tujuan,
            "BMR (kkal)": round(bmr),
            "TDEE (kkal)": round(tdee),
            "Target Kalori (kkal)": round(target_kalori_harian),
            "Rekomendasi #1": top1_nama,
            "Cosine Similarity": top1_cos,
        }
    )
    st.session_state["pending_log"] = False
    simpan_state_lokal()


# =========================================================
# 8. HALAMAN BERANDA
# =========================================================

if halaman == "Beranda":
  with st.container(key="page_beranda"):
    if not st.session_state["profil_dianalisis"]:
        render_hero(
            "NUTRIFIT",
            "Selamat Datang di NutriFit",
            "Aplikasi ini membantu Anda menghitung kebutuhan kalori harian sekaligus merekomendasikan menu makanan yang sesuai dengan kondisi tubuh Anda. Silakan lengkapi data diri di bawah ini untuk mulai melihat hasilnya.",
        )

        if st.session_state["form_error"]:
            st.warning("Harap lengkapi semua data diri (Nama, Jenis Kelamin, Berat Badan, Tinggi Badan, Usia, dan Aktivitas Fisik) sebelum melanjutkan.")

        render_header("Formulir Data Pengguna", "Isi data fisik dan tingkat aktivitas harian Anda")
        with st.form("form_profil_awal"):
            fc1, fc2, fc3 = st.columns(3)
            with fc1:
                st.text_input("Nama Pengguna", value="", placeholder="Ketik nama Anda...", key="form_nama")
                st.selectbox("Jenis Kelamin", ["Pria", "Wanita"], index=None, placeholder="Pilih jenis kelamin...", key="form_gender")
            with fc2:
                st.number_input("Berat Badan (kg)", min_value=30, max_value=200, value=None, step=1, placeholder="Contoh: 65", key="form_berat")
                st.number_input("Tinggi Badan (cm)", min_value=100, max_value=230, value=None, step=1, placeholder="Contoh: 170", key="form_tinggi")
            with fc3:
                st.number_input("Usia (tahun)", min_value=10, max_value=100, value=None, step=1, placeholder="Contoh: 23", key="form_usia")
                st.selectbox("Aktivitas Fisik", list(AKTIVITAS_KONFIG.keys()), index=None, placeholder="Pilih tingkat aktivitas...", key="form_aktivitas")

            st.form_submit_button("HITUNG KEBUTUHAN & TAMPILKAN REKOMENDASI", type="primary", width="stretch", on_click=terapkan_form_utama)

        render_footer()
    else:
        render_hero(
            TUJUAN_KONFIG[tujuan]["tag"],
            f"Halo, {nama_tampil} — Pelacak Nutrisi & Rekomendasi Menu",
            TUJUAN_KONFIG[tujuan]["deskripsi"]
            + " Hasil di bawah dihitung dari data profil Anda menggunakan rumus Mifflin-St Jeor dan metode Content-Based Filtering.",
            badge_kanan=f"Aktivitas: {aktivitas}",
        )

        render_kv_card(
            "Data Diri Anda",
            [
                ("Nama", nama_tampil),
                ("Jenis Kelamin & Usia", f"{jenis_kelamin} • {usia} tahun"),
                ("Berat & Tinggi Badan", f"{berat} kg • {tinggi} cm"),
                ("Aktivitas Fisik", f"{aktivitas} ({deskripsi_aktivitas})"),
            ],
        )

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            selisih_tdee = target_kalori_harian - tdee
            catatan_kal = (
                f"Sesuai kebutuhan harian ({format_angka(tdee)} kkal)"
                if abs(selisih_tdee) < 1
                else f"{selisih_tdee:+.0f} kkal dari TDEE ({format_angka(tdee)})"
            )
            render_stat_card("Target Kalori Harian", format_angka(target_kalori_harian), "kkal", catatan_kal)
        with c2:
            render_stat_card("Target per Porsi", format_angka(porsi_utama), "kkal", "Acuan 1 dari 3 makan utama")
        with c3:
            render_stat_card("Target Protein Harian", f"{protein_harian:.0f}", "gram", f"{pct_p}% dari total energi")
        with c4:
            render_stat_card(
                "Indeks Massa Tubuh",
                f"{bmi:.1f}",
                "kg/m²",
                f"{kategori_bmi_teks} (Ideal: {bb_ideal_min:.0f}–{bb_ideal_max:.0f} kg)",
            )

        st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
        kiri, kanan = st.columns([1.05, 1.45], gap="large")

        with kiri:
            render_header("Komposisi Energi Harian", "Perbandingan energi istirahat (BMR) dan energi aktivitas fisik Anda")
            energi_aktivitas = max(tdee - bmr, 0.0)
            df_energi = pd.DataFrame(
                {
                    "Komponen": ["BMR (Energi Istirahat)", "Energi Aktivitas Fisik"],
                    "Kalori": [round(bmr), round(energi_aktivitas)],
                }
            )

            donut = (
                alt.Chart(df_energi)
                .mark_arc(innerRadius=54, outerRadius=86, padAngle=0.03, cornerRadius=6)
                .encode(
                    theta=alt.Theta("Kalori:Q"),
                    color=alt.Color(
                        "Komponen:N",
                        scale=alt.Scale(
                            domain=["BMR (Energi Istirahat)", "Energi Aktivitas Fisik"],
                            range=["#A8D927", "#1E293B"],
                        ),
                        legend=alt.Legend(orient="bottom", direction="vertical", columns=1, title=None, labelFontSize=12, labelLimit=0),
                    ),
                    tooltip=[
                        alt.Tooltip("Komponen:N", title="Komponen"),
                        alt.Tooltip("Kalori:Q", title="Energi (kkal)", format=",.0f"),
                    ],
                )
                .properties(height=285, padding={"top": 14, "bottom": 24, "left": 10, "right": 10}, background="#FFFFFF")
                .configure_view(strokeWidth=0)
                .configure_legend(labelColor="#17212B", titleColor="#17212B")
            )
            st.altair_chart(donut, width="stretch")

            render_kv_card(
                "Ringkasan Energi Tubuh",
                [
                    ("BMR (Energi Istirahat)", f"{format_angka(bmr)} kkal"),
                    ("TDEE (Kebutuhan Harian Total)", f"{format_angka(tdee)} kkal"),
                    ("Target Harian Dipilih", f"{format_angka(target_kalori_harian)} kkal"),
                    ("Perkiraan Kebutuhan Air", f"{kebutuhan_air_liter:.1f} liter / hari"),
                ],
            )

        with kanan:
            render_header("Target Gizi Makro Harian", "Pembagian protein, karbohidrat, dan lemak sesuai tujuan Anda")
            render_macro_bars(
                [
                    ("Protein", protein_harian, pct_p, kkal_protein, "#94CC16"),
                    ("Karbohidrat", karbo_harian, pct_k, kkal_karbo, "#7C3AED"),
                    ("Lemak", lemak_harian, pct_l, kkal_lemak, "#F59E0B"),
                ]
            )

            render_kv_card(
                "Target Nutrisi per Porsi Utama (3x Makan)",
                [
                    ("Kalori per porsi", f"{format_angka(porsi_utama)} kkal"),
                    ("Protein per porsi", f"{protein_porsi:.1f} g"),
                    ("Karbohidrat per porsi", f"{karbo_porsi:.1f} g"),
                    ("Lemak per porsi", f"{lemak_porsi:.1f} g"),
                ],
            )
            render_info_box(
                f"Kombinasi target menggunakan pembagian <b>{pct_p}% Protein</b>, <b>{pct_k}% Karbohidrat</b>, dan <b>{pct_l}% Lemak</b>. Anda dapat mengubah data diri atau tujuan melalui panel di sebelah kiri."
            )

        st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
        render_header("Paket Rekomendasi Menu Harian (3 Waktu Makan)", "Susunan otomatis Sarapan (25%), Makan Siang (40%), dan Makan Malam (35%) berdasarkan metode Content-Based Filtering")

        if error_dataset:
            st.warning(error_dataset)
        else:
            df_paket = buat_paket_menu_harian(df, target_kalori_harian, protein_harian, karbo_harian, lemak_harian)
            if not df_paket.empty:
                st.dataframe(
                    df_paket[["Waktu Makan", "Nama Makanan", "Kelompok", "Target Kalori (kkal)", "Kalori Menu (kkal)", "Protein (g)", "Karbohidrat (g)", "Lemak (g)", "Cosine Similarity"]],
                    width="stretch",
                    hide_index=True,
                )
                total_kal_paket = float(df_paket["Kalori Menu (kkal)"].sum())
                persen_paket = (total_kal_paket / target_kalori_harian) * 100
                render_info_box(
                    f"Total kalori 3 waktu makan: <b>{format_angka(total_kal_paket)} kkal</b> ({persen_paket:.1f}% dari target harian {format_angka(target_kalori_harian)} kkal)."
                )

        st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
        render_header("3 Rekomendasi Makanan Terbaik per Porsi", "Makanan dengan nilai Cosine Similarity tertinggi terhadap target nutrisi per porsi Anda")

        if not error_dataset:
            rekomendasi = ambil_rekomendasi(df, target_nutrisi_porsi, jumlah=3)
            if rekomendasi.empty:
                st.info("Belum ada rekomendasi makanan.")
            else:
                kolom_menu = st.columns(3, gap="medium")
                for i, (_, makanan) in enumerate(rekomendasi.iterrows()):
                    with kolom_menu[i]:
                        render_food_card(makanan, f"PILIHAN {i + 1}")
                        if st.button("+ Tambah ke Menu", key=f"dash_add_{i}", width="stretch"):
                            tambah_ke_meal_plan(makanan, "Makan Siang")
                            st.toast(f"Ditambahkan: {makanan['food_name_id']}", icon="🥗")

        render_footer()


# =========================================================
# 9. HALAMAN REKOMENDASI MAKANAN & MEAL PLANNER
# =========================================================

elif halaman == "Rekomendasi Makanan":
    render_header(
        "Rekomendasi Menu Makanan (Content-Based Filtering)",
        "Sistem menghitung kemiripan profil gizi makanan dengan kebutuhan nutrisi per porsi menggunakan Min-Max Normalization dan Cosine Similarity.",
    )

    if error_dataset:
        st.error(error_dataset)
    elif not st.session_state["profil_dianalisis"]:
        render_info_box(
            "Data pengguna belum dianalisis. Silakan buka <b>Beranda</b> untuk mengisi formulir profil, atau gunakan profil di panel kiri lalu tekan tombol di bawah."
        )
        st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
        st.button("ANALISIS PROFIL SAAT INI & TAMPILKAN MENU", type="primary", on_click=mulai_analisis_sidebar)
    else:
        tab_rek, tab_paket, tab_plan = st.tabs([
            "Pencarian Rekomendasi",
            "Paket Menu Harian (3 Waktu Makan)",
            f"Rencana Menu Kustom ({len(st.session_state['meal_plan'])})",
        ])

        with tab_rek:
            f2, f3, f4 = st.columns([1.2, 1.6, 0.8])
            with f2:
                daftar_grup = ["Semua"] + sorted(df["grup_makanan"].unique().tolist())
                grup_dipilih = st.selectbox("Kelompok Makanan", daftar_grup)
            with f3:
                kata_kunci = st.text_input("Cari Nama / Kategori", placeholder="Misal: ayam, yogurt, pisang, roti...")
            with f4:
                jumlah_menu = st.selectbox("Tampilkan", [6, 9, 12, 18], index=0)

            metode_cbf = "Content-Based Filtering (Cosine Similarity)"
            target_aktif = [porsi_utama, protein_porsi, karbo_porsi, lemak_porsi]

            t1, t2, t3, t4 = st.columns(4)
            with t1:
                render_stat_card("Target Kalori", format_angka(target_aktif[0]), "kkal", "Porsi Utama (1/3 harian)")
            with t2:
                render_stat_card("Target Protein", f"{target_aktif[1]:.1f}", "gram", "Acuan pencarian")
            with t3:
                render_stat_card("Target Karbo", f"{target_aktif[2]:.1f}", "gram", "Acuan pencarian")
            with t4:
                render_stat_card("Target Lemak", f"{target_aktif[3]:.1f}", "gram", "Acuan pencarian")

            st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
            hasil, vektor_target_df, meta_cbf = hitung_cbf_dengan_detail(
                df,
                target_aktif,
                jumlah=jumlah_menu,
                grup_filter=grup_dipilih,
                kata_kunci=kata_kunci,
                metode=metode_cbf,
            )

            if hasil.empty:
                st.info("Tidak ditemukan makanan yang cocok dengan filter tersebut. Coba ubah kata kunci atau pilih kelompok 'Semua'.")
            else:
                waktu_pilih = st.selectbox(
                    "Waktu makan saat menekan '+ Tambah ke Menu'",
                    ["Sarapan", "Makan Siang", "Makan Malam", "Camilan"],
                    index=1,
                )
                for idx in range(0, len(hasil), 2):
                    cols = st.columns(2, gap="medium")
                    for offset_col in range(2):
                        if idx + offset_col < len(hasil):
                            makanan = hasil.iloc[idx + offset_col]
                            rank = idx + offset_col + 1
                            with cols[offset_col]:
                                render_food_card(makanan, f"REKOMENDASI #{rank}")
                                c_meta, c_btn = st.columns([1.4, 1])
                                with c_meta:
                                    st.caption(
                                        f"Cosine Similarity: {makanan['skor_cosine']:.4f} | "
                                        f"Kedekatan porsi: {makanan['skor_kedekatan']*100:.0f}% | "
                                        f"Vit C: {makanan['vitamin_c']:.1f} mg"
                                    )
                                with c_btn:
                                    if st.button("+ Tambah ke Menu", key=f"rek_add_{rank}_{makanan['food_name']}", width="stretch"):
                                        tambah_ke_meal_plan(makanan, waktu_pilih)
                                        st.toast(f"Ditambahkan ke {waktu_pilih}: {makanan['food_name_id']}", icon="✅")

                with st.expander("Lihat Detail Perhitungan Content-Based Filtering (Min-Max & Cosine Similarity)"):
                    st.markdown("**1. Vektor Profil Target Pengguna (Asli vs Normalisasi Min-Max)**")
                    st.dataframe(vektor_target_df, width="stretch", hide_index=True)

                    st.markdown(f"**2. Hasil Normalisasi Fitur Item & Skor Cosine Similarity** (Panjang vektor target `||A||` = `{meta_cbf.get('norm_pengguna', 0):.4f}`)")
                    tabel_cbf = hasil[
                        [
                            "food_name_id",
                            "calories",
                            "protein",
                            "carbs",
                            "fat",
                            "norm_calories",
                            "norm_protein",
                            "norm_carbs",
                            "norm_fat",
                            "dot_product",
                            "norm_item",
                            "skor_cosine",
                            "similarity",
                        ]
                    ].copy()
                    tabel_cbf.insert(0, "Peringkat", range(1, len(tabel_cbf) + 1))
                    st.dataframe(
                        tabel_cbf,
                        width="stretch",
                        hide_index=True,
                        column_config={
                            "Peringkat": st.column_config.NumberColumn("Peringkat", format="%d"),
                            "food_name_id": st.column_config.TextColumn("Nama Makanan"),
                            "calories": st.column_config.NumberColumn("Kalori", format="%.0f"),
                            "protein": st.column_config.NumberColumn("Protein", format="%.1f"),
                            "carbs": st.column_config.NumberColumn("Karbo", format="%.1f"),
                            "fat": st.column_config.NumberColumn("Lemak", format="%.1f"),
                            "norm_calories": st.column_config.NumberColumn("Skala Kalori (0–1)", format="%.4f"),
                            "norm_protein": st.column_config.NumberColumn("Skala Protein (0–1)", format="%.4f"),
                            "norm_carbs": st.column_config.NumberColumn("Skala Karbo (0–1)", format="%.4f"),
                            "norm_fat": st.column_config.NumberColumn("Skala Lemak (0–1)", format="%.4f"),
                            "dot_product": st.column_config.NumberColumn("Dot Product (A·B)", format="%.4f"),
                            "norm_item": st.column_config.NumberColumn("Panjang ||B||", format="%.4f"),
                            "skor_cosine": st.column_config.NumberColumn("Cosine Similarity", format="%.4f"),
                            "similarity": st.column_config.NumberColumn("Skor Akhir", format="%.4f"),
                        },
                    )

        with tab_paket:
            render_header(
                "Paket Menu Harian Otomatis (Sarapan, Makan Siang, Makan Malam)",
                "Sistem membagi kebutuhan kalori harian menjadi 25% Sarapan, 40% Makan Siang, dan 35% Makan Malam lalu memilih makanan berbeda via Content-Based Filtering.",
            )
            saring_bumbu = st.checkbox("Saring bumbu & camilan keripik agar menu lebih layak sebagai makanan utama", value=True)
            df_paket = buat_paket_menu_harian(
                df,
                target_kalori_harian,
                protein_harian,
                karbo_harian,
                lemak_harian,
                saring_bumbu=saring_bumbu,
                metode=metode_cbf,
            )
            if df_paket.empty:
                st.info("Paket menu belum dapat dibuat.")
            else:
                st.dataframe(
                    df_paket[["Waktu Makan", "Nama Makanan", "Kelompok", "Target Kalori (kkal)", "Kalori Menu (kkal)", "Protein (g)", "Karbohidrat (g)", "Lemak (g)", "Cosine Similarity"]],
                    width="stretch",
                    hide_index=True,
                )
                tot_paket_kal = float(df_paket["Kalori Menu (kkal)"].sum())
                selisih_paket = tot_paket_kal - target_kalori_harian
                akurasi_paket = max(0.0, (1.0 - abs(selisih_paket) / target_kalori_harian) * 100)
                pk1, pk2, pk3 = st.columns(3)
                with pk1:
                    render_stat_card("Total Kalori Paket", format_angka(tot_paket_kal), "kkal", f"Target: {format_angka(target_kalori_harian)} kkal")
                with pk2:
                    render_stat_card("Selisih Kalori", f"{selisih_paket:+.0f}", "kkal", "Perbandingan total 3 waktu makan")
                with pk3:
                    render_stat_card("Akurasi Kalori Harian", f"{akurasi_paket:.1f}", "%", "Tingkat kedekatan terhadap target")

                if st.button("Salin Paket Ini ke Rencana Menu Kustom", type="primary"):
                    for _, row_p in df_paket.iterrows():
                        waktu_bersih = row_p["Waktu Makan"].split(" (")[0]
                        tambah_ke_meal_plan(row_p["_raw"], waktu_bersih)
                    st.toast("3 menu paket harian ditambahkan ke Rencana Menu Kustom!", icon="✅")
                    st.rerun()

        with tab_plan:
            if not st.session_state["meal_plan"]:
                render_info_box("Rencana menu harian Anda masih kosong. Tambahkan makanan dari tab <b>Pencarian Rekomendasi</b> atau dari <b>Beranda</b> untuk menghitung total asupan harian Anda.")
            else:
                df_plan = pd.DataFrame(st.session_state["meal_plan"])
                st.caption("Ubah jumlah porsi langsung di tabel di bawah, atau hapus item yang tidak diinginkan.")

                edited_plan = st.data_editor(
                    df_plan[["waktu", "food_name", "grup", "porsi", "calories", "protein", "carbs", "fat", "iron", "vitamin_c"]],
                    width="stretch",
                    hide_index=True,
                    num_rows="dynamic",
                    column_config={
                        "waktu": st.column_config.SelectboxColumn("Waktu Makan", options=["Sarapan", "Makan Siang", "Makan Malam", "Camilan"], required=True),
                        "food_name": st.column_config.TextColumn("Nama Makanan", disabled=True),
                        "grup": st.column_config.TextColumn("Kelompok", disabled=True),
                        "porsi": st.column_config.NumberColumn("Porsi", min_value=0.25, max_value=10.0, step=0.25, format="%.2f"),
                        "calories": st.column_config.NumberColumn("Kalori/porsi", format="%.0f kkal", disabled=True),
                        "protein": st.column_config.NumberColumn("Protein/porsi", format="%.1f g", disabled=True),
                        "carbs": st.column_config.NumberColumn("Karbo/porsi", format="%.1f g", disabled=True),
                        "fat": st.column_config.NumberColumn("Lemak/porsi", format="%.1f g", disabled=True),
                        "iron": st.column_config.NumberColumn("Zat Besi", format="%.2f mg", disabled=True),
                        "vitamin_c": st.column_config.NumberColumn("Vit C", format="%.1f mg", disabled=True),
                    },
                    key="meal_plan_editor",
                )

                if st.button("Simpan Perubahan & Hitung Ulang", type="primary"):
                    st.session_state["meal_plan"] = edited_plan.to_dict("records")
                    st.rerun()

                if st.button("Kosongkan Rencana Menu", type="secondary"):
                    st.session_state["meal_plan"] = []
                    st.rerun()

                tot_kal = float((edited_plan["calories"] * edited_plan["porsi"]).sum())
                tot_pro = float((edited_plan["protein"] * edited_plan["porsi"]).sum())
                tot_kar = float((edited_plan["carbs"] * edited_plan["porsi"]).sum())
                tot_lem = float((edited_plan["fat"] * edited_plan["porsi"]).sum())
                tot_fe = float((edited_plan["iron"] * edited_plan["porsi"]).sum())
                tot_vitc = float((edited_plan["vitamin_c"] * edited_plan["porsi"]).sum())

                st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
                p1, p2, p3, p4 = st.columns(4)
                with p1:
                    render_stat_card("Total Kalori Menu", format_angka(tot_kal), "kkal", f"{(tot_kal/target_kalori_harian)*100:.0f}% dari target harian")
                with p2:
                    render_stat_card("Total Protein", f"{tot_pro:.1f}", "gram", f"{(tot_pro/protein_harian)*100:.0f}% dari target ({protein_harian:.0f} g)")
                with p3:
                    render_stat_card("Total Karbohidrat", f"{tot_kar:.1f}", "gram", f"{(tot_kar/karbo_harian)*100:.0f}% dari target ({karbo_harian:.0f} g)")
                with p4:
                    render_stat_card("Zat Besi & Vit C", f"{tot_fe:.1f} mg", f"/ {tot_vitc:.0f} mg", "Zat besi & Vitamin C total")

                render_info_box(
                    f"Total lemak terkumpul: <b>{tot_lem:.1f} g</b> ({(tot_lem/lemak_harian)*100:.0f}% dari target {lemak_harian:.0f} g). "
                    + ("Asupan kalori sudah mendekati target harian Anda!" if 0.85 <= tot_kal / target_kalori_harian <= 1.1 else "Tambahkan atau sesuaikan porsi agar semakin mendekati target harian Anda.")
                )

    render_footer()


# =========================================================
# 10. HALAMAN ANALISIS NUTRISI
# =========================================================

elif halaman == "Analisis Nutrisi":
    render_header("Analisis Nutrisi & Daftar Makanan", "Grafik perbandingan target nutrisi dengan seluruh data makanan.")

    if not st.session_state["profil_dianalisis"]:
        render_info_box(
            "Data pengguna belum dimasukkan. Silakan isi data diri Anda terlebih dahulu di halaman <b>Beranda</b> lalu tekan tombol <b>Hitung Kebutuhan &amp; Tampilkan Rekomendasi</b>."
        )
        render_footer()
    else:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            render_stat_card("BMR (Energi Istirahat)", format_angka(bmr), "kkal", "Energi saat istirahat")
        with c2:
            render_stat_card("TDEE (Energi Harian)", format_angka(tdee), "kkal", "Kebutuhan pemeliharaan")
        with c3:
            render_stat_card("Target Harian", format_angka(target_kalori_harian), "kkal", f"Tujuan: {tujuan}")
        with c4:
            jumlah_kj = int(df["terindikasi_kj"].sum()) if df is not None else 0
            render_stat_card("Total Makanan Valid", f"{len(df) if df is not None else 0}", "item", f"{jumlah_kj} data satuan kJ dikonversi")

        if error_dataset:
            st.error(error_dataset)
        else:
            st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
            hasil_top = ambil_rekomendasi(df, target_nutrisi_porsi, jumlah=8)

            col_chart1, col_chart2 = st.columns([1.25, 1], gap="large")
            with col_chart1:
                render_header("Perbandingan Kalori 8 Pilihan Teratas", "Garis putus-putus menunjukkan target kalori per porsi utama")
                if not hasil_top.empty:
                    hasil_top = hasil_top.copy()
                    hasil_top["Status"] = np.where(hasil_top["calories"] <= porsi_utama, "Di bawah / sesuai target", "Di atas target")

                    bar_chart = (
                        alt.Chart(hasil_top)
                        .mark_bar(cornerRadiusEnd=6)
                        .encode(
                            x=alt.X("calories:Q", title="Kalori (kkal)"),
                            y=alt.Y("food_name_id:N", sort="-x", title=None),
                            color=alt.Color(
                                "Status:N",
                                scale=alt.Scale(
                                    domain=["Di bawah / sesuai target", "Di atas target"],
                                    range=["#94CC16", "#7C3AED"],
                                ),
                                legend=alt.Legend(orient="bottom", title=None),
                            ),
                            tooltip=[
                                alt.Tooltip("food_name_id:N", title="Makanan"),
                                alt.Tooltip("calories:Q", title="Kalori", format=".0f"),
                                alt.Tooltip("protein:Q", title="Protein (g)", format=".1f"),
                                alt.Tooltip("carbs:Q", title="Karbo (g)", format=".1f"),
                                alt.Tooltip("fat:Q", title="Lemak (g)", format=".1f"),
                            ],
                        )
                        .properties(height=320)
                    )
                    rule = alt.Chart(pd.DataFrame({"target": [porsi_utama]})).mark_rule(
                        color="#17212B", strokeDash=[5, 4], strokeWidth=2
                    ).encode(x="target:Q")
                    st.altair_chart(
                        (bar_chart + rule)
                        .properties(background="#FFFFFF")
                        .configure_view(strokeWidth=0)
                        .configure_axis(labelColor="#344054", titleColor="#17212B", gridColor="#E5EAF0", domainColor="#CBD5E1", tickColor="#CBD5E1")
                        .configure_legend(labelColor="#17212B", titleColor="#17212B"),
                        width="stretch",
                    )

            with col_chart2:
                render_header("Ringkasan Target Gizi Makro", "Target harian dan per porsi utama")
                data_makro = pd.DataFrame(
                    {
                        "Gizi Makro": ["Protein", "Karbohidrat", "Lemak"],
                        "Persentase (%)": [pct_p, pct_k, pct_l],
                        "Harian (g)": [round(protein_harian, 1), round(karbo_harian, 1), round(lemak_harian, 1)],
                        "Per Porsi (g)": [round(protein_porsi, 1), round(karbo_porsi, 1), round(lemak_porsi, 1)],
                    }
                )
                st.dataframe(data_makro, width="stretch", hide_index=True)

                makro_pie = (
                    alt.Chart(data_makro)
                    .mark_arc(innerRadius=50, outerRadius=82, padAngle=0.03, cornerRadius=6)
                    .encode(
                        theta=alt.Theta("Persentase (%):Q"),
                        color=alt.Color(
                            "Gizi Makro:N",
                            scale=alt.Scale(
                                domain=["Protein", "Karbohidrat", "Lemak"],
                                range=["#94CC16", "#7C3AED", "#F59E0B"],
                            ),
                            legend=alt.Legend(orient="bottom", direction="horizontal", columns=3, title=None, labelFontSize=12, labelLimit=0),
                        ),
                        tooltip=["Gizi Makro", "Persentase (%)", "Harian (g)", "Per Porsi (g)"],
                    )
                    .properties(height=265, padding={"top": 14, "bottom": 24, "left": 10, "right": 10}, background="#FFFFFF")
                    .configure_view(strokeWidth=0)
                    .configure_legend(labelColor="#17212B", titleColor="#17212B")
                )
                st.altair_chart(makro_pie, width="stretch")

            st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
            render_header("Peta Sebaran Makanan (Kalori vs Protein)", "Arahkan kursor pada titik untuk melihat detail kalori, gizi makro, dan vitamin")

            scatter = (
                alt.Chart(df)
                .mark_circle(size=70, opacity=0.78)
                .encode(
                    x=alt.X("calories:Q", title="Kalori (kkal)"),
                    y=alt.Y("protein:Q", title="Protein (g)"),
                    color=alt.Color(
                        "grup_makanan:N",
                        title=None,
                        legend=alt.Legend(orient="bottom", direction="horizontal", columns=2, labelFontSize=11, labelLimit=0),
                    ),
                    tooltip=[
                        alt.Tooltip("food_name_id:N", title="Makanan"),
                        alt.Tooltip("grup_makanan:N", title="Kelompok"),
                        alt.Tooltip("calories:Q", title="Kalori (kkal)", format=".0f"),
                        alt.Tooltip("protein:Q", title="Protein (g)", format=".1f"),
                        alt.Tooltip("carbs:Q", title="Karbo (g)", format=".1f"),
                        alt.Tooltip("fat:Q", title="Lemak (g)", format=".1f"),
                        alt.Tooltip("vitamin_c:Q", title="Vitamin C (mg)", format=".1f"),
                    ],
                )
                .interactive()
                .properties(height=340, padding={"top": 12, "bottom": 18, "left": 8, "right": 8}, background="#FFFFFF")
                .configure_view(strokeWidth=0)
                .configure_axis(labelColor="#344054", titleColor="#17212B", gridColor="#E5EAF0", domainColor="#CBD5E1", tickColor="#CBD5E1")
                .configure_legend(labelColor="#17212B", titleColor="#17212B")
            )
            st.altair_chart(scatter, width="stretch")

            render_header("Daftar Lengkap Makanan", "Cari dan urutkan seluruh data makanan yang tersedia")
            cari_tbl = st.text_input("Cari di tabel", placeholder="Ketik nama makanan atau kelompok...", key="cari_tabel")
            df_tampil = df.copy()
            if cari_tbl.strip():
                q = cari_tbl.strip().lower()
                df_tampil = df_tampil[
                    df_tampil["food_name_id"].str.lower().str.contains(q, regex=False)
                    | df_tampil["food_name"].str.lower().str.contains(q, regex=False)
                    | df_tampil["grup_makanan"].str.lower().str.contains(q, regex=False)
                ]

            st.dataframe(
                df_tampil[["food_name_id", "grup_makanan", "category_id", "calories", "protein", "carbs", "fat", "iron", "vitamin_c"]],
                width="stretch",
                hide_index=True,
                column_config={
                    "food_name_id": st.column_config.TextColumn("Nama Makanan"),
                    "grup_makanan": st.column_config.TextColumn("Kelompok"),
                    "category_id": st.column_config.TextColumn("Kategori"),
                    "calories": st.column_config.ProgressColumn("Kalori (kkal)", min_value=0, max_value=float(df["calories"].max()), format="%.0f"),
                    "protein": st.column_config.NumberColumn("Protein (g)", format="%.1f"),
                    "carbs": st.column_config.NumberColumn("Karbo (g)", format="%.1f"),
                    "fat": st.column_config.NumberColumn("Lemak (g)", format="%.1f"),
                    "iron": st.column_config.NumberColumn("Zat Besi (mg)", format="%.2f"),
                    "vitamin_c": st.column_config.NumberColumn("Vit C (mg)", format="%.1f"),
                },
            )

        render_footer()


# =========================================================
# 11. HALAMAN PROFIL PENGGUNA
# =========================================================

elif halaman == "Profil Pengguna":
    render_header("Profil Pengguna & Simulasi Energi", "Detail biometrik, berat badan ideal, serta perbandingan TDEE lintas tingkat aktivitas.")

    if not st.session_state["profil_dianalisis"]:
        render_info_box(
            "Data pengguna belum dimasukkan. Silakan isi data diri Anda terlebih dahulu di halaman <b>Beranda</b> lalu tekan tombol <b>Hitung Kebutuhan &amp; Tampilkan Rekomendasi</b>."
        )
        render_footer()
    else:
        col_profil, col_hasil = st.columns([1, 1.35], gap="large")

        with col_profil:
            render_kv_card(
                nama_tampil,
                [
                    ("Jenis Kelamin", jenis_kelamin),
                    ("Usia", f"{usia} tahun"),
                    ("Berat Badan", f"{berat} kg"),
                    ("Tinggi Badan", f"{tinggi} cm"),
                    ("Aktivitas Fisik", f"{aktivitas} (x{faktor_aktivitas})"),
                    ("Tujuan Nutrisi", tujuan),
                    ("Rentang Berat Ideal", f"{bb_ideal_min:.1f} – {bb_ideal_max:.1f} kg"),
                ],
                subjudul=deskripsi_aktivitas,
            )
            render_info_box(
                f"Estimasi kebutuhan cairan harian Anda sekitar <b>{kebutuhan_air_liter:.1f} liter/hari</b> (~35 ml per kg berat badan)."
            )

        with col_hasil:
            c1, c2 = st.columns(2)
            with c1:
                render_stat_card("BMR (Energi Istirahat)", format_angka(bmr), "kkal", "Rumus Mifflin-St Jeor")
            with c2:
                render_stat_card("TDEE (Energi Harian Total)", format_angka(tdee), "kkal", "BMR × Faktor Aktivitas")

            st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
            c3, c4 = st.columns(2)
            with c3:
                render_stat_card("BMI (Indeks Massa Tubuh)", f"{bmi:.1f}", "kg/m²", kategori_bmi_teks)
            with c4:
                render_stat_card("Target Kalori Harian", format_angka(target_kalori_harian), "kkal", f"Pembagian {pct_p}/{pct_k}/{pct_l}%")

        st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
        render_header("Simulasi Kebutuhan Kalori Berdasarkan Tingkat Aktivitas", "Lihat bagaimana perubahan intensitas aktivitas memengaruhi kebutuhan kalori harian Anda")

        simulasi_rows = []
        for nama_akt, (faktor_akt, ket_akt) in AKTIVITAS_KONFIG.items():
            tdee_sim = bmr * faktor_akt
            simulasi_rows.append(
                {
                    "Tingkat Aktivitas": nama_akt,
                    "Faktor": faktor_akt,
                    "TDEE (kkal)": round(tdee_sim),
                    "Turun Berat -15% (kkal)": round(tdee_sim * 0.85),
                    "Naik Otot +15% (kkal)": round(tdee_sim * 1.15),
                    "Keterangan": ket_akt,
                }
            )
        df_sim = pd.DataFrame(simulasi_rows)

        sim_chart = (
            alt.Chart(df_sim)
            .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
            .encode(
                x=alt.X("Tingkat Aktivitas:N", sort=list(AKTIVITAS_KONFIG.keys()), title=None),
                y=alt.Y("TDEE (kkal):Q", title="Kebutuhan Energi (kkal)"),
                color=alt.condition(
                    alt.datum["Tingkat Aktivitas"] == aktivitas,
                    alt.value("#94CC16"),
                    alt.value("#CBD5E1"),
                ),
                tooltip=["Tingkat Aktivitas", "TDEE (kkal)", "Turun Berat -15% (kkal)", "Naik Otot +15% (kkal)", "Keterangan"],
            )
            .properties(height=270)
        )
        st.altair_chart(sim_chart, width="stretch")
        st.dataframe(df_sim, width="stretch", hide_index=True)

        render_footer()


# =========================================================
# 12. HALAMAN UJI & PENJELASAN METODE (DEMO SKRIPSI)
# =========================================================

elif halaman == "Uji & Penjelasan Metode":
    render_hero(
        "PRESENTASI & PENGUJIAN SKRIPSI",
        "Penjelasan Alur & Evaluasi Metode Content-Based Filtering",
        "Halaman ini merangkum seluruh tahapan perhitungan matematis, substitusi angka profil pengguna aktif, metrik evaluasi rekomendasi, dan riwayat pengujian untuk dipresentasikan saat sidang.",
        badge_kanan=f"Dataset: {len(df) if df is not None else 0} item makanan",
    )

    render_steps_card(
        "Ringkasan Alur Kerja Sistem",
        [
            ("Langkah 1 — Hitung Kebutuhan Tubuh", "Data fisik (berat, tinggi, usia, jenis kelamin) dihitung memakai rumus Mifflin-St Jeor untuk mendapat BMR, lalu dikalikan faktor aktivitas untuk mendapat kebutuhan kalori harian (TDEE)."),
            ("Langkah 2 — Tentukan Target per Porsi", "Kebutuhan harian dibagi rata menjadi 3 porsi utama (masing-masing 1/3 dari kalori, protein 20%, karbohidrat 50%, lemak 30%)."),
            ("Langkah 3 — Normalisasi Min-Max (0–1)", "Karena satuan kalori (ratusan–ribuan) jauh lebih besar dari protein/lemak (satuan–puluhan), semua angka diubah ke skala 0 sampai 1 agar adil saat dibandingkan."),
            ("Langkah 4 — Hitung Cosine Similarity", "Sistem mengukur tingkat kemiripan antara vektor target pengguna dan setiap makanan di dataset (nilai 0 sampai 1; semakin mendekati 1 berarti semakin mirip)."),
            ("Langkah 5 — Peringkat & Paket Menu", "Makanan diurutkan dari skor kemiripan tertinggi, lalu disusun menjadi rekomendasi per porsi dan Paket Menu Harian (Sarapan 25%, Makan Siang 40%, Makan Malam 35%)."),
        ],
    )

    k1, k2 = st.columns(2, gap="large")
    with k1:
        offset_bmr = 5 if jenis_kelamin == "Pria" else -161
        tanda_offset = f"+ {offset_bmr}" if offset_bmr >= 0 else f"- {abs(offset_bmr)}"
        render_kv_card(
            "1. Perhitungan Kebutuhan Energi (Profil Aktif)",
            [
                ("Rumus BMR (Mifflin-St Jeor)", f"(10 × {berat}) + (6,25 × {tinggi}) - (5 × {usia}) {tanda_offset} = {bmr:.1f} kkal"),
                ("Rumus TDEE", f"{bmr:.1f} × {faktor_aktivitas} ({aktivitas}) = {tdee:.1f} kkal"),
                ("Target Kalori Harian", f"{tdee:.1f} × {faktor_kalori_kustom:.2f} ({tujuan}) = {target_kalori_harian:.1f} kkal"),
                ("Target per Porsi (1/3)", f"{porsi_utama:.1f} kkal | P {protein_porsi:.1f}g | K {karbo_porsi:.1f}g | L {lemak_porsi:.1f}g"),
            ],
        )
    with k2:
        render_kv_card(
            "2. Alur Content-Based Filtering (CBF)",
            [
                ("Tahap A — Ekstraksi Fitur", "Mengambil 4 fitur gizi: Kalori, Protein, Karbohidrat, Lemak."),
                ("Tahap B — Normalisasi Min-Max", "x' = (x - min) / (max - min) ke rentang 0 sampai 1."),
                ("Tahap C — Cosine Similarity", "cos(θ) = (A · B) / (||A|| × ||B||) antara target & item."),
                ("Tahap D — Pemeringkatan", "Mengurutkan makanan dari skor kemiripan tertinggi (Top-N)."),
            ],
        )

    if not error_dataset:
        st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
        render_header("3. Uji Perhitungan Step-by-Step (Top 5 Makanan)", "Tabel ini dapat dicocokkan langsung dengan perhitungan manual pada Bab 4 laporan skripsi")
        hasil_5, vektor_target_5, meta_5 = hitung_cbf_dengan_detail(df, target_nutrisi_porsi, jumlah=5)
        df_paket_eval = buat_paket_menu_harian(df, target_kalori_harian, protein_harian, karbo_harian, lemak_harian)

        akurasi_paket_eval = 0.0
        if not df_paket_eval.empty:
            tot_k_eval = float(df_paket_eval["Kalori Menu (kkal)"].sum())
            akurasi_paket_eval = max(0.0, (1.0 - abs(tot_k_eval - target_kalori_harian) / target_kalori_harian) * 100)

        e1, e2, e3 = st.columns(3)
        with e1:
            render_stat_card("Rata-rata Cosine Similarity (Top-5)", f"{meta_5.get('rata_cosine', 0):.4f}", "", "Mendekati 1,0000 = sangat mirip")
        with e2:
            render_stat_card("Precision@5 (Skor ≥ 0,80)", f"{meta_5.get('precision_80', 0):.0f}", "%", "Proporsi item dengan kemiripan tinggi")
        with e3:
            render_stat_card("Akurasi Kalori Paket 3 Waktu", f"{akurasi_paket_eval:.1f}", "%", "Kedekatan total kalori harian terhadap target")

        st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
        st.markdown("**A. Vektor Target Pengguna (Sebelum & Sesudah Normalisasi Min-Max)**")
        st.dataframe(vektor_target_5, width="stretch", hide_index=True)

        if not hasil_5.empty:
            st.markdown(f"**B. Hasil Normalisasi, Dot Product (A·B), Magnitudo (||B||), dan Cosine Similarity** (||A|| = `{meta_5.get('norm_pengguna', 0):.4f}`)")
            tabel_uji = hasil_5[
                ["food_name_id", "calories", "protein", "carbs", "fat", "norm_calories", "norm_protein", "norm_carbs", "norm_fat", "dot_product", "norm_item", "skor_cosine"]
            ].copy()
            tabel_uji.insert(0, "Peringkat", range(1, len(tabel_uji) + 1))
            st.dataframe(
                tabel_uji,
                width="stretch",
                hide_index=True,
                column_config={
                    "food_name_id": st.column_config.TextColumn("Nama Makanan"),
                    "calories": st.column_config.NumberColumn("Kalori", format="%.0f"),
                    "protein": st.column_config.NumberColumn("Protein", format="%.1f"),
                    "carbs": st.column_config.NumberColumn("Karbo", format="%.1f"),
                    "fat": st.column_config.NumberColumn("Lemak", format="%.1f"),
                    "norm_calories": st.column_config.NumberColumn("Skala Kalori (0–1)", format="%.4f"),
                    "norm_protein": st.column_config.NumberColumn("Skala Protein (0–1)", format="%.4f"),
                    "norm_carbs": st.column_config.NumberColumn("Skala Karbo (0–1)", format="%.4f"),
                    "norm_fat": st.column_config.NumberColumn("Skala Lemak (0–1)", format="%.4f"),
                    "dot_product": st.column_config.NumberColumn("Dot Product (A·B)", format="%.4f"),
                    "norm_item": st.column_config.NumberColumn("||B||", format="%.4f"),
                    "skor_cosine": st.column_config.NumberColumn("Cosine Similarity", format="%.4f"),
                },
            )

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
    render_header("4. Riwayat Pengujian Pengguna (Live Demo Log)", "Setiap kali profil dianalisis atau skenario uji diklik, hasilnya otomatis tercatat di bawah ini")
    if not st.session_state["riwayat_uji"]:
        render_info_box("Belum ada riwayat pengujian. Coba klik tombol <b>ANALISIS & HITUNG MENU</b> atau jalankan salah satu <b>Skenario Uji Cepat</b> di halaman Beranda.")
    else:
        df_riwayat = pd.DataFrame(st.session_state["riwayat_uji"])
        st.dataframe(df_riwayat, width="stretch", hide_index=True)
        csv_riwayat = df_riwayat.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Unduh Riwayat Pengujian (.csv)",
            data=csv_riwayat,
            file_name="riwayat_pengujian_nutrifit.csv",
            mime="text/csv",
            type="primary",
        )

    render_info_box(
        "<b>Catatan Akademik & Medis:</b> Sistem ini menggunakan dataset <i>Food_Nutrition_Dataset.csv</i>. Hasil perhitungan BMR, TDEE, dan rekomendasi menu bersifat edukatif untuk tujuan penelitian dan bukan pengganti konsultasi dokter atau ahli gizi."
    )
    render_footer()
