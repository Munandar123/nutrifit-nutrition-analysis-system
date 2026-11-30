import html
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler


# =========================================================
# 1. KONFIGURASI HALAMAN
# =========================================================

st.set_page_config(
    page_title="NutriFit | Smart Nutrition Dashboard",
    page_icon="🥗",
    layout="wide",
    initial_sidebar_state="expanded",
)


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
        padding-top: 2.2rem !important;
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
       SIDEBAR
    ========================= */
    [data-testid="stSidebar"] {
        background-color: #151A20 !important;
        border-right: 1px solid #252C35;
        min-width: 280px;
    }

    [data-testid="stSidebar"] > div:first-child {
        background-color: #151A20 !important;
    }

    [data-testid="stSidebar"] * {
        color: #E8EDF2 !important;
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #B5BEC9 !important;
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
        "deskripsi": "Defisit ~15% kalori dengan protein lebih tinggi untuk menjaga massa otot.",
        "tag": "DEFISIT LEMAK",
    },
    "Menjaga Berat Badan": {
        "faktor_kalori": 1.00,
        "rasio": (20, 50, 30),
        "deskripsi": "Keseimbangan energi harian (TDEE) dengan distribusi makronutrien seimbang.",
        "tag": "MAINTENANCE",
    },
    "Menambah Massa Otot": {
        "faktor_kalori": 1.15,
        "rasio": (25, 50, 25),
        "deskripsi": "Surplus ~15% kalori dengan dukungan protein dan karbohidrat optimal.",
        "tag": "SURPLUS OTOT",
    },
    "Kustom": {
        "faktor_kalori": 1.00,
        "rasio": (25, 45, 30),
        "deskripsi": "Rasio makronutrien dan penyesuaian kalori diatur sesuai preferensi Anda.",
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
    "Dairy and Egg Products": "Susu, Yogurt & Dessert",
    "Flavored milk, reduced fat": "Susu, Yogurt & Dessert",
    "Flavored milk, whole": "Susu, Yogurt & Dessert",
    "Ice cream and frozen dairy desserts": "Susu, Yogurt & Dessert",
    "Pudding": "Susu, Yogurt & Dessert",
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


def ambil_rekomendasi(
    df: pd.DataFrame,
    target_nutrisi: list[float],
    jumlah: int = 6,
    grup_filter: str = "Semua",
    kata_kunci: str = "",
    bobot_kedekatan: float = 0.65,
) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()

    kandidat = df.copy()
    if grup_filter and grup_filter != "Semua":
        kandidat = kandidat[kandidat["grup_makanan"] == grup_filter]

    if kata_kunci.strip():
        kunci = kata_kunci.strip().lower()
        kandidat = kandidat[
            kandidat["food_name"].str.lower().str.contains(kunci, regex=False)
            | kandidat["category"].str.lower().str.contains(kunci, regex=False)
        ]

    if kandidat.empty:
        return pd.DataFrame()

    # Scaling fitur terhadap seluruh dataset agar konsisten lintas filter
    scaler = MinMaxScaler()
    scaler.fit(df[FITUR_MAKRO].astype(float))

    matriks_scaled = scaler.transform(kandidat[FITUR_MAKRO].astype(float))
    target_df = pd.DataFrame([target_nutrisi], columns=FITUR_MAKRO, dtype=float)
    target_scaled = scaler.transform(target_df)
    target_arr = target_df.to_numpy()

    # 1. Skor kemiripan rasio (Cosine Similarity pada vektor makronutrien ternormalisasi)
    sim_rasio = np.clip(cosine_similarity(target_scaled, matriks_scaled)[0], 0.0, 1.0)

    # 2. Skor kedekatan besaran absolut (fokus pada kalori & gram terhadap target porsi)
    bobot_fitur = np.array([0.40, 0.25, 0.20, 0.15])
    denom = np.maximum(target_arr[0], np.array([50.0, 5.0, 10.0, 5.0]))
    selisih_rel = np.abs(kandidat[FITUR_MAKRO].astype(float).values - target_arr[0]) / denom
    jarak_terbobot = (selisih_rel * bobot_fitur).sum(axis=1)
    skor_kedekatan = 1.0 / (1.0 + jarak_terbobot)

    skor_total = (bobot_kedekatan * skor_kedekatan) + ((1.0 - bobot_kedekatan) * sim_rasio)

    kandidat["skor_kedekatan"] = skor_kedekatan
    kandidat["skor_rasio"] = sim_rasio
    kandidat["similarity"] = skor_total

    return kandidat.sort_values(by="similarity", ascending=False).head(jumlah).reset_index(drop=True)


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
    kj_badge = '<span class="warn-pill">Terkoreksi dari kJ</span>' if bool(makanan.get("terindikasi_kj", False)) else ""
    render_html(
        f"""
        <div class="food-card">
            <div class="food-header">
                <span class="green-pill">{esc(badge)}</span>
                <span class="neutral-pill">Kecocokan {skor_pct:.1f}%</span>
            </div>
            <div class="food-title">{esc(makanan["food_name"])}</div>
            <div class="food-cat">{esc(makanan["grup_makanan"])} &bull; {esc(makanan["category"])} {kj_badge}</div>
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


def render_info_box(teks_html: str):
    render_html(f'<div class="info-box">{teks_html}</div>')


def render_footer():
    render_html(
        '<div class="footer">NutriFit Personal Nutrition Dashboard &nbsp;&bull;&nbsp; Hybrid Nutrient Matching &amp; Interactive Meal Planner</div>'
    )


# =========================================================
# 5. STATE MEAL PLANNER & HELPER INTERAKSI
# =========================================================

if "meal_plan" not in st.session_state:
    st.session_state["meal_plan"] = []

if "profil_tersimpan" not in st.session_state:
    st.session_state["profil_tersimpan"] = False


def tambah_ke_meal_plan(makanan: pd.Series, waktu_makan: str = "Makan Siang"):
    st.session_state["meal_plan"].append(
        {
            "waktu": waktu_makan,
            "food_name": str(makanan["food_name"]),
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
# 6. SIDEBAR & INPUT PROFIL
# =========================================================

with st.sidebar:
    render_html(
        """
        <div class="brand">
            <div class="brand-icon">N</div>
            <div>
                <div class="brand-name">Nutri<span>Fit</span></div>
                <div class="brand-sub">Smart Nutrition &amp; Meal Planner</div>
            </div>
        </div>
        """
    )

    st.markdown('<div class="sidebar-label">Navigasi</div>', unsafe_allow_html=True)
    halaman = st.radio(
        "Navigasi",
        ["Dashboard", "Rekomendasi Makanan", "Analisis Nutrisi", "Profil Pengguna", "Tentang Sistem"],
        label_visibility="collapsed",
        key="menu_navigasi",
    )

    st.markdown('<div class="sidebar-label">Profil &amp; Tujuan</div>', unsafe_allow_html=True)
    nama = st.text_input("Nama", placeholder="Masukkan nama Anda", key="nama_pengguna")

    col_berat, col_tinggi = st.columns(2)
    with col_berat:
        berat = st.number_input("Berat (kg)", min_value=30, max_value=200, value=68, step=1, key="berat_pengguna")
    with col_tinggi:
        tinggi = st.number_input("Tinggi (cm)", min_value=100, max_value=230, value=170, step=1, key="tinggi_pengguna")

    col_usia, col_gender = st.columns(2)
    with col_usia:
        usia = st.number_input("Usia", min_value=10, max_value=100, value=25, step=1, key="usia_pengguna")
    with col_gender:
        jenis_kelamin = st.selectbox("Gender", ["Pria", "Wanita"], key="gender_pengguna")

    aktivitas = st.selectbox("Aktivitas Fisik", list(AKTIVITAS_KONFIG.keys()), index=2, key="aktivitas_pengguna")
    tujuan = st.selectbox("Tujuan Nutrisi", list(TUJUAN_KONFIG.keys()), index=1, key="tujuan_pengguna")

    if tujuan == "Kustom":
        faktor_kalori_kustom = st.slider("Penyesuaian Kalori (%)", min_value=70, max_value=130, value=100, step=5) / 100.0
        p_raw = st.slider("Protein (%)", min_value=10, max_value=50, value=25, step=5)
        k_raw = st.slider("Karbohidrat (%)", min_value=15, max_value=70, value=45, step=5)
        l_raw = max(100 - p_raw - k_raw, 5)
        total_raw = p_raw + k_raw + l_raw
        pct_p = round(p_raw * 100 / total_raw)
        pct_k = round(k_raw * 100 / total_raw)
        pct_l = 100 - pct_p - pct_k
    else:
        faktor_kalori_kustom = TUJUAN_KONFIG[tujuan]["faktor_kalori"]
        pct_p, pct_k, pct_l = TUJUAN_KONFIG[tujuan]["rasio"]

    koreksi_kj = st.checkbox("Koreksi otomatis satuan kJ → kkal", value=True, help="Beberapa entri di dataset memiliki nilai kalori dalam satuan kJ (~4,18x nilai makro). Aktifkan untuk konversi otomatis ke kkal.")

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    if st.button("ANALISIS & TERAPKAN", width="stretch", type="primary"):
        st.session_state["profil_tersimpan"] = True
        st.toast("Profil & target nutrisi berhasil diperbarui!", icon="✅")

    jumlah_meal = len(st.session_state["meal_plan"])
    if jumlah_meal > 0:
        render_html(
            f"""
            <div style="margin-top:16px; padding:12px 14px; background:#202830; border:1px solid #303A45; border-radius:12px;">
                <div style="color:#C4F43B; font-size:11px; font-weight:700; letter-spacing:0.6px;">RENCANA MENU AKTIF</div>
                <div style="color:#E8EDF2; font-size:13px; font-weight:600; margin-top:4px;">{jumlah_meal} item makanan tersimpan</div>
            </div>
            """
        )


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


# =========================================================
# 8. HALAMAN DASHBOARD
# =========================================================

if halaman == "Dashboard":
    render_hero(
        TUJUAN_KONFIG[tujuan]["tag"],
        f"Halo, {nama_tampil} — Nutrition Tracker",
        TUJUAN_KONFIG[tujuan]["deskripsi"]
        + " Pantau kebutuhan energi, keseimbangan makronutrien, dan pilih makanan terbaik dari dataset.",
        badge_kanan=f"Aktivitas: {aktivitas}",
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        selisih_tdee = target_kalori_harian - tdee
        catatan_kal = (
            f"Sesuai TDEE ({format_angka(tdee)} kkal)"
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
        render_header("Komposisi Energi Harian", "Proporsi BMR dan energi aktivitas fisik Anda")
        energi_aktivitas = max(tdee - bmr, 0.0)
        df_energi = pd.DataFrame(
            {
                "Komponen": ["BMR (Metabolisme Basal)", "Energi Aktivitas Fisik"],
                "Kalori": [round(bmr), round(energi_aktivitas)],
            }
        )

        donut = (
            alt.Chart(df_energi)
            .mark_arc(innerRadius=62, outerRadius=100, cornerRadius=6)
            .encode(
                theta=alt.Theta("Kalori:Q"),
                color=alt.Color(
                    "Komponen:N",
                    scale=alt.Scale(
                        domain=["BMR (Metabolisme Basal)", "Energi Aktivitas Fisik"],
                        range=["#A8D927", "#1E293B"],
                    ),
                    legend=alt.Legend(orient="bottom", title=None, labelFontSize=12),
                ),
                tooltip=[
                    alt.Tooltip("Komponen:N", title="Komponen"),
                    alt.Tooltip("Kalori:Q", title="Energi (kkal)", format=",.0f"),
                ],
            )
            .properties(height=255)
        )
        st.altair_chart(donut, width="stretch")

        render_kv_card(
            "Ringkasan Metabolisme",
            [
                ("BMR (Energi Istirahat)", f"{format_angka(bmr)} kkal"),
                ("TDEE (Pengeluaran Harian)", f"{format_angka(tdee)} kkal"),
                ("Target Harian Dipilih", f"{format_angka(target_kalori_harian)} kkal"),
                ("Estimasi Kebutuhan Air", f"{kebutuhan_air_liter:.1f} liter / hari"),
            ],
        )

    with kanan:
        render_header("Target Makronutrien Harian", "Distribusi protein, karbohidrat, dan lemak sesuai tujuan")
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
            f"Kombinasi target menggunakan rasio <b>{pct_p}% Protein</b>, <b>{pct_k}% Karbohidrat</b>, dan <b>{pct_l}% Lemak</b>. Anda dapat mengubah tujuan atau rasio melalui panel sidebar."
        )

    st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
    render_header("Top 3 Rekomendasi Sesuai Target", "Makanan dengan skor kecocokan tertinggi terhadap target nutrisi per porsi")

    if error_dataset:
        st.warning(error_dataset)
    else:
        rekomendasi = ambil_rekomendasi(df, target_nutrisi_porsi, jumlah=3)
        if rekomendasi.empty:
            st.info("Belum ada rekomendasi makanan.")
        else:
            kolom_menu = st.columns(3, gap="medium")
            for i, (_, makanan) in enumerate(rekomendasi.iterrows()):
                with kolom_menu[i]:
                    render_food_card(makanan, f"TOP {i + 1}")
                    if st.button("+ Tambah ke Menu", key=f"dash_add_{i}", width="stretch"):
                        tambah_ke_meal_plan(makanan, "Makan Siang")
                        st.toast(f"Ditambahkan: {makanan['food_name']}", icon="🥗")

    render_footer()


# =========================================================
# 9. HALAMAN REKOMENDASI MAKANAN & MEAL PLANNER
# =========================================================

elif halaman == "Rekomendasi Makanan":
    render_header(
        "Rekomendasi Makanan & Rencana Menu",
        "Algoritma hybrid memadukan kedekatan kalori/gram dengan kesesuaian rasio makronutrien.",
    )

    if error_dataset:
        st.error(error_dataset)
    else:
        tab_rek, tab_plan = st.tabs(["Pencarian Rekomendasi", f"Rencana Menu Harian ({len(st.session_state['meal_plan'])})"])

        with tab_rek:
            f1, f2, f3, f4 = st.columns([1.2, 1.2, 1.3, 0.8])
            with f1:
                mode_porsi = st.selectbox(
                    "Mode Target",
                    ["Porsi Utama (33% harian)", "Camilan / Snack (15% harian)", "Target Harian Penuh (100%)"],
                )
            with f2:
                daftar_grup = ["Semua"] + sorted(df["grup_makanan"].unique().tolist())
                grup_dipilih = st.selectbox("Kelompok Makanan", daftar_grup)
            with f3:
                kata_kunci = st.text_input("Cari Nama / Kategori", placeholder="Misal: chicken, yogurt, banana...")
            with f4:
                jumlah_menu = st.selectbox("Tampilkan", [6, 9, 12, 18], index=0)

            skala_mode = {
                "Porsi Utama (33% harian)": 1 / 3,
                "Camilan / Snack (15% harian)": 0.15,
                "Target Harian Penuh (100%)": 1.0,
            }[mode_porsi]

            target_aktif = [
                target_kalori_harian * skala_mode,
                protein_harian * skala_mode,
                karbo_harian * skala_mode,
                lemak_harian * skala_mode,
            ]

            t1, t2, t3, t4 = st.columns(4)
            with t1:
                render_stat_card("Target Kalori", format_angka(target_aktif[0]), "kkal", mode_porsi)
            with t2:
                render_stat_card("Target Protein", f"{target_aktif[1]:.1f}", "gram", "Acuan pencarian")
            with t3:
                render_stat_card("Target Karbo", f"{target_aktif[2]:.1f}", "gram", "Acuan pencarian")
            with t4:
                render_stat_card("Target Lemak", f"{target_aktif[3]:.1f}", "gram", "Acuan pencarian")

            st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
            hasil = ambil_rekomendasi(
                df,
                target_aktif,
                jumlah=jumlah_menu,
                grup_filter=grup_dipilih,
                kata_kunci=kata_kunci,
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
                                        f"Kedekatan porsi: {makanan['skor_kedekatan']*100:.0f}% | "
                                        f"Rasio makro: {makanan['skor_rasio']*100:.0f}% | "
                                        f"Vit C: {makanan['vitamin_c']:.1f} mg"
                                    )
                                with c_btn:
                                    if st.button("+ Tambah ke Menu", key=f"rek_add_{rank}_{makanan['food_name']}", width="stretch"):
                                        tambah_ke_meal_plan(makanan, waktu_pilih)
                                        st.toast(f"Ditambahkan ke {waktu_pilih}: {makanan['food_name']}", icon="✅")

        with tab_plan:
            if not st.session_state["meal_plan"]:
                render_info_box("Rencana menu harian Anda masih kosong. Tambahkan makanan dari tab <b>Pencarian Rekomendasi</b> atau dari <b>Dashboard</b> untuk menyimulasikan total asupan harian Anda.")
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
    render_header("Analisis Nutrisi & Eksplorasi Dataset", "Visualisasi interaktif perbandingan target nutrisi terhadap dataset makanan.")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_stat_card("BMR", format_angka(bmr), "kkal", "Energi basal")
    with c2:
        render_stat_card("TDEE", format_angka(tdee), "kkal", "Kebutuhan pemeliharaan")
    with c3:
        render_stat_card("Target Harian", format_angka(target_kalori_harian), "kkal", f"Tujuan: {tujuan}")
    with c4:
        jumlah_kj = int(df["terindikasi_kj"].sum()) if df is not None else 0
        render_stat_card("Total Makanan Valid", f"{len(df) if df is not None else 0}", "item", f"{jumlah_kj} entri terindikasi satuan kJ")

    if error_dataset:
        st.error(error_dataset)
    else:
        st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
        hasil_top = ambil_rekomendasi(df, target_nutrisi_porsi, jumlah=8)

        col_chart1, col_chart2 = st.columns([1.25, 1], gap="large")
        with col_chart1:
            render_header("Perbandingan Kalori Top 8 vs Target Porsi", "Garis putus-putus menunjukkan target kalori per porsi utama")
            if not hasil_top.empty:
                hasil_top = hasil_top.copy()
                hasil_top["Status"] = np.where(hasil_top["calories"] <= porsi_utama, "Di bawah / sesuai target", "Di atas target")

                bar_chart = (
                    alt.Chart(hasil_top)
                    .mark_bar(cornerRadiusEnd=6)
                    .encode(
                        x=alt.X("calories:Q", title="Kalori (kkal)"),
                        y=alt.Y("food_name:N", sort="-x", title=None),
                        color=alt.Color(
                            "Status:N",
                            scale=alt.Scale(
                                domain=["Di bawah / sesuai target", "Di atas target"],
                                range=["#94CC16", "#7C3AED"],
                            ),
                            legend=alt.Legend(orient="bottom", title=None),
                        ),
                        tooltip=[
                            alt.Tooltip("food_name:N", title="Makanan"),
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
                st.altair_chart(bar_chart + rule, width="stretch")

        with col_chart2:
            render_header("Ringkasan Target Makronutrien", "Target harian dan per porsi utama")
            data_makro = pd.DataFrame(
                {
                    "Makronutrien": ["Protein", "Karbohidrat", "Lemak"],
                    "Persentase (%)": [pct_p, pct_k, pct_l],
                    "Harian (g)": [round(protein_harian, 1), round(karbo_harian, 1), round(lemak_harian, 1)],
                    "Per Porsi (g)": [round(protein_porsi, 1), round(karbo_porsi, 1), round(lemak_porsi, 1)],
                }
            )
            st.dataframe(data_makro, width="stretch", hide_index=True)

            makro_pie = (
                alt.Chart(data_makro)
                .mark_arc(innerRadius=48, outerRadius=86, cornerRadius=5)
                .encode(
                    theta=alt.Theta("Persentase (%):Q"),
                    color=alt.Color(
                        "Makronutrien:N",
                        scale=alt.Scale(
                            domain=["Protein", "Karbohidrat", "Lemak"],
                            range=["#94CC16", "#7C3AED", "#F59E0B"],
                        ),
                        legend=alt.Legend(orient="bottom", title=None),
                    ),
                    tooltip=["Makronutrien", "Persentase (%)", "Harian (g)", "Per Porsi (g)"],
                )
                .properties(height=210)
            )
            st.altair_chart(makro_pie, width="stretch")

        st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
        render_header("Peta Sebaran Dataset (Kalori vs Protein)", "Arahkan kursor pada titik untuk melihat detail kalori, makro, dan vitamin")

        scatter = (
            alt.Chart(df)
            .mark_circle(size=75, opacity=0.78)
            .encode(
                x=alt.X("calories:Q", title="Kalori (kkal)"),
                y=alt.Y("protein:Q", title="Protein (g)"),
                color=alt.Color("grup_makanan:N", title="Kelompok Makanan"),
                tooltip=[
                    alt.Tooltip("food_name:N", title="Makanan"),
                    alt.Tooltip("grup_makanan:N", title="Kelompok"),
                    alt.Tooltip("calories:Q", title="Kalori (kkal)", format=".0f"),
                    alt.Tooltip("protein:Q", title="Protein (g)", format=".1f"),
                    alt.Tooltip("carbs:Q", title="Karbo (g)", format=".1f"),
                    alt.Tooltip("fat:Q", title="Lemak (g)", format=".1f"),
                    alt.Tooltip("vitamin_c:Q", title="Vitamin C (mg)", format=".1f"),
                ],
            )
            .interactive()
            .properties(height=360)
        )
        st.altair_chart(scatter, width="stretch")

        render_header("Eksplorasi Dataset Makanan", "Cari dan urutkan seluruh data makanan yang tersedia")
        cari_tbl = st.text_input("Filter cepat tabel", placeholder="Ketik nama makanan atau kelompok...", key="cari_tabel")
        df_tampil = df.copy()
        if cari_tbl.strip():
            q = cari_tbl.strip().lower()
            df_tampil = df_tampil[
                df_tampil["food_name"].str.lower().str.contains(q, regex=False)
                | df_tampil["grup_makanan"].str.lower().str.contains(q, regex=False)
            ]

        st.dataframe(
            df_tampil[["food_name", "grup_makanan", "calories", "protein", "carbs", "fat", "iron", "vitamin_c"]],
            width="stretch",
            hide_index=True,
            column_config={
                "food_name": st.column_config.TextColumn("Nama Makanan"),
                "grup_makanan": st.column_config.TextColumn("Kelompok"),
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
            render_stat_card("BMR (Istirahat)", format_angka(bmr), "kkal", "Rumus Mifflin-St Jeor")
        with c2:
            render_stat_card("TDEE (Pemeliharaan)", format_angka(tdee), "kkal", "BMR × Faktor Aktivitas")

        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
        c3, c4 = st.columns(2)
        with c3:
            render_stat_card("BMI", f"{bmi:.1f}", "kg/m²", kategori_bmi_teks)
        with c4:
            render_stat_card("Target Kalori Harian", format_angka(target_kalori_harian), "kkal", f"Rasio {pct_p}/{pct_k}/{pct_l}")

    st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
    render_header("Simulasi TDEE Berdasarkan Tingkat Aktivitas", "Lihat bagaimana perubahan intensitas aktivitas memengaruhi kebutuhan kalori harian Anda")

    simulasi_rows = []
    for nama_akt, (faktor_akt, ket_akt) in AKTIVITAS_KONFIG.items():
        tdee_sim = bmr * faktor_akt
        simulasi_rows.append(
            {
                "Tingkat Aktivitas": nama_akt,
                "Faktor": faktor_akt,
                "TDEE (kkal)": round(tdee_sim),
                "Defisit -15% (kkal)": round(tdee_sim * 0.85),
                "Surplus +15% (kkal)": round(tdee_sim * 1.15),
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
            tooltip=["Tingkat Aktivitas", "TDEE (kkal)", "Defisit -15% (kkal)", "Surplus +15% (kkal)", "Keterangan"],
        )
        .properties(height=270)
    )
    st.altair_chart(sim_chart, width="stretch")
    st.dataframe(df_sim, width="stretch", hide_index=True)

    render_footer()


# =========================================================
# 12. HALAMAN TENTANG SISTEM
# =========================================================

elif halaman == "Tentang Sistem":
    render_hero(
        "SMART NUTRITION SYSTEM",
        "Tentang NutriFit",
        "NutriFit menggabungkan perhitungan kebutuhan energi klinis (Mifflin-St Jeor), pemodelan tujuan makronutrien, validasi kualitas data nutrisi, dan pencocokan makanan hybrid untuk membantu perencanaan makan sehari-hari.",
        badge_kanan=f"Dataset: {len(df) if df is not None else 0} item",
    )

    k1, k2 = st.columns(2, gap="large")
    with k1:
        render_kv_card(
            "Metodologi Perhitungan",
            [
                ("01. BMR", "Rumus Mifflin-St Jeor berdasarkan berat, tinggi, usia, dan gender."),
                ("02. TDEE", "BMR dikalikan faktor aktivitas (1.2 hingga 1.9)."),
                ("03. Goal-Aware Target", "Menyesuaikan defisit (-15%), pemeliharaan, atau surplus (+15%)."),
            ],
        )
    with k2:
        render_kv_card(
            "Metode Rekomendasi & Kualitas Data",
            [
                ("04. Hybrid Scoring", "65% kedekatan besaran target + 35% Cosine Similarity rasio makro."),
                ("05. Deteksi Satuan kJ", "Otomatis mendeteksi entri berkalori kJ (~4,18x makro) dan mengonversinya."),
                ("06. Mikronutrien", "Memanfaatkan kolom zat besi (iron) & vitamin C untuk simulasi menu."),
            ],
        )

    render_info_box(
        "<b>Catatan Penggunaan:</b> Nilai BMR, TDEE, BMI, dan rekomendasi makanan bersifat estimasi edukatif berdasarkan data <i>Food_Nutrition_Dataset.csv</i>. Hasil ini bukan diagnosis medis dan tidak menggantikan konsultasi dengan dokter atau ahli gizi."
    )
    render_footer()
