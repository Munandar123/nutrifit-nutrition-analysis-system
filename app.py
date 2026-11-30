import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics.pairwise import cosine_similarity


# =========================================================
# 1. KONFIGURASI HALAMAN
# =========================================================

st.set_page_config(
    page_title="NutriFit | Nutrition Dashboard",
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

    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    /* =========================
       GLOBAL
    ========================= */

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif !important;
    }

    .stApp {
        background-color: #F4F6F8 !important;
        color: #17212B !important;
    }

    [data-testid="stAppViewContainer"] {
        background-color: #F4F6F8 !important;
    }

    /* PERBAIKAN: Menyembunyikan header bawaan streamlit agar tidak memotong konten */
    [data-testid="stHeader"] {
        background-color: transparent !important;
        display: none !important;
    }

    /* PERBAIKAN: Menambah padding atas agar konten tidak mepet ke atas */
    .block-container {
        padding-top: 4rem !important;
        padding-bottom: 3rem;
        max-width: 1500px;
    }

    /* Semua teks utama gelap */
    .stApp p,
    .stApp label,
    .stApp span,
    .stApp div {
        color: inherit;
    }

    h1, h2, h3, h4 {
        color: #17212B !important;
        font-weight: 700 !important;
    }

    p {
        color: #596675;
    }

    /* =========================
       SIDEBAR
    ========================= */

    [data-testid="stSidebar"] {
        background-color: #151A20 !important;
        border-right: 1px solid #252C35;
        min-width: 270px;
    }

    [data-testid="stSidebar"] > div:first-child {
        background-color: #151A20 !important;
    }

    [data-testid="stSidebar"] * {
        color: #E8EDF2 !important;
    }

    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: #FFFFFF !important;
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #B5BEC9 !important;
    }

    /* Logo */
    .brand {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 8px 0 25px 0;
    }

    .brand-icon {
        width: 43px;
        height: 43px;
        background: #C4F43B;
        color: #151A20 !important;
        border-radius: 13px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 24px;
        font-weight: 800;
    }

    .brand-name {
        font-size: 25px;
        font-weight: 800;
        color: #FFFFFF !important;
        letter-spacing: -1px;
    }

    .brand-name span {
        color: #C4F43B !important;
    }

    .sidebar-label {
        font-size: 11px;
        color: #7D8997 !important;
        font-weight: 700;
        letter-spacing: 1.5px;
        margin: 15px 0 10px 0;
    }

    /* Radio menu */
    [data-testid="stSidebar"] div[role="radiogroup"] {
        gap: 7px;
    }

    [data-testid="stSidebar"] div[role="radiogroup"] label {
        background-color: transparent;
        border-radius: 10px;
        padding: 12px 14px;
        margin: 0;
        border: 1px solid transparent;
        transition: 0.2s ease;
    }

    [data-testid="stSidebar"] div[role="radiogroup"] label:hover {
        background-color: #252D35;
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
        font-weight: 500;
    }

    /* =========================
       INPUT SIDEBAR
    ========================= */

    [data-testid="stSidebar"] input,
    [data-testid="stSidebar"] textarea {
        background-color: #252D35 !important;
        color: #FFFFFF !important;
        border: 1px solid #414B56 !important;
        border-radius: 9px !important;
    }

    [data-testid="stSidebar"] input::placeholder {
        color: #929EAB !important;
    }

    [data-testid="stSidebar"] [data-baseweb="select"] > div {
        background-color: #252D35 !important;
        border: 1px solid #414B56 !important;
        border-radius: 9px !important;
    }

    [data-testid="stSidebar"] [data-baseweb="select"] * {
        color: #FFFFFF !important;
    }

    [data-testid="stSidebar"] [data-testid="stNumberInput"] button {
        background-color: #252D35 !important;
        border-color: #414B56 !important;
    }

    [data-testid="stSidebar"] [data-testid="stNumberInput"] button svg {
        fill: #FFFFFF !important;
    }

    /* =========================
       TOMBOL
    ========================= */

    .stButton > button {
        background-color: #C4F43B !important;
        color: #151A20 !important;
        border: 1px solid #C4F43B !important;
        border-radius: 10px !important;
        font-weight: 700 !important;
        padding: 11px 20px !important;
        transition: 0.2s ease;
    }

    .stButton > button p {
        color: #151A20 !important;
        font-weight: 700 !important;
    }

    .stButton > button:hover {
        background-color: #B3E52B !important;
        border-color: #B3E52B !important;
        transform: translateY(-2px);
    }

    [data-testid="stSidebar"] .stButton > button {
        width: 100%;
        background-color: #C4F43B !important;
        color: #151A20 !important;
    }

    /* =========================
       INPUT UTAMA
    ========================= */

    .stApp input,
    .stApp textarea {
        background-color: #FFFFFF !important;
        color: #17212B !important;
        border: 1px solid #DCE2E8 !important;
        border-radius: 9px !important;
    }

    .stApp input::placeholder {
        color: #8793A1 !important;
    }

    .stApp [data-baseweb="select"] > div {
        background-color: #FFFFFF !important;
        border: 1px solid #DCE2E8 !important;
        border-radius: 9px !important;
    }

    .stApp [data-baseweb="select"] * {
        color: #17212B !important;
    }

    [data-baseweb="popover"] {
        background-color: #FFFFFF !important;
    }

    [data-baseweb="popover"] * {
        color: #17212B !important;
    }

    /* =========================
       KARTU DASHBOARD
    ========================= */

    .dashboard-card {
        background: #FFFFFF;
        border: 1px solid #E5EAF0;
        border-radius: 16px;
        padding: 22px;
        box-shadow: 0 4px 18px rgba(20, 35, 50, 0.035);
        height: 100%;
    }

    .card-label {
        font-size: 13px;
        color: #7A8795 !important;
        font-weight: 500;
        margin-bottom: 10px;
    }

    .card-value {
        font-size: 29px;
        color: #17212B !important;
        font-weight: 800;
        letter-spacing: -1px;
    }

    .card-unit {
        font-size: 13px;
        color: #7A8795 !important;
        font-weight: 500;
    }

    .card-note {
        font-size: 12px;
        color: #7A8795 !important;
        margin-top: 8px;
    }

    .section-title {
        font-size: 21px;
        color: #17212B !important;
        font-weight: 800;
        margin-bottom: 5px;
    }

    .section-subtitle {
        font-size: 13px;
        color: #7A8795 !important;
        margin-bottom: 18px;
    }

    .hero {
        background: #FFFFFF;
        border: 1px solid #E5EAF0;
        border-radius: 18px;
        padding: 30px;
        margin-bottom: 25px;
    }

    .hero-title {
        font-size: 31px;
        color: #17212B !important;
        font-weight: 800;
        letter-spacing: -1px;
        margin-bottom: 8px;
    }

    .hero-text {
        font-size: 14px;
        line-height: 1.8;
        color: #718096 !important;
        max-width: 700px;
    }

    .green-pill {
        display: inline-block;
        background: #EFF8D8;
        color: #567A13 !important;
        font-size: 11px;
        font-weight: 700;
        padding: 7px 12px;
        border-radius: 20px;
        letter-spacing: 0.5px;
        margin-bottom: 15px;
    }

    .profile-box {
        background: #FFFFFF;
        border: 1px solid #E5EAF0;
        border-radius: 16px;
        padding: 22px;
        margin-bottom: 16px;
    }

    .food-name {
        font-size: 15px;
        color: #17212B !important;
        font-weight: 700;
    }

    .food-detail {
        font-size: 12px;
        color: #7A8795 !important;
    }

    .info-box {
        background: #EFF8D8;
        border-left: 4px solid #A8D927;
        border-radius: 8px;
        padding: 14px 18px;
        color: #405A1B !important;
        font-size: 13px;
        line-height: 1.7;
    }

    .footer {
        border-top: 1px solid #E1E6EB;
        margin-top: 35px;
        padding-top: 20px;
        font-size: 12px;
        color: #8A96A3 !important;
        text-align: center;
    }

    /* =========================
       METRIC STREAMLIT
    ========================= */

    [data-testid="stMetric"] {
        background: #FFFFFF !important;
        border: 1px solid #E5EAF0 !important;
        border-radius: 14px !important;
        padding: 20px !important;
        box-shadow: 0 4px 18px rgba(20, 35, 50, 0.035);
    }

    [data-testid="stMetricLabel"] {
        color: #7A8795 !important;
        font-size: 13px !important;
    }

    [data-testid="stMetricValue"] {
        color: #17212B !important;
        font-weight: 800 !important;
        font-size: 26px !important;
    }

    [data-testid="stMetricDelta"] {
        font-size: 12px !important;
    }

    /* =========================
       TABEL
    ========================= */

    [data-testid="stDataFrame"] {
        border: 1px solid #E5EAF0;
        border-radius: 12px;
        overflow: hidden;
    }

    /* PERBAIKAN: Menata posisi tombol menu (Deploy/Titik Tiga) di pojok kanan atas */
    [data-testid="stToolbar"] {
        right: 2rem;
        top: 1rem;
        z-index: 999;
    }
    
    /* PERBAIKAN: Memastikan tombol sidebar (titik dua) tidak tabrakan */
    [data-testid="collapsedControl"] {
        top: 1rem;
        left: 1rem;
        z-index: 999;
    }

    /* =========================
       RESPONSIVE
    ========================= */

    @media (max-width: 768px) {
        .block-container {
            padding: 1rem 1rem 2rem 1rem;
        }

        .hero {
            padding: 20px;
        }

        .hero-title {
            font-size: 25px;
        }

        .card-value {
            font-size: 24px;
        }
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# 3. FUNGSI DATA DAN PERHITUNGAN
# =========================================================

FITUR = ["calories", "protein", "carbs", "fat"]

KAMUS = {
    "milk": "Susu", "strawberry": "Stroberi", "grape": "Anggur", "leaves": "Daun",
    "canned": "Kalengan", "kefir": "Kefir", "lowfat": "Rendah Lemak", "whole": "Utuh",
    "tomato": "Tomat", "juice": "Jus", "cocktail": "Koktail", "raw": "Mentah",
    "cooked": "Matang", "baked": "Panggang", "apple": "Apel", "banana": "Pisang",
    "orange": "Jeruk", "chicken": "Ayam", "beef": "Daging Sapi", "bread": "Roti",
    "cheese": "Keju", "soup": "Sup", "salad": "Salad", "pepper": "Cabai",
    "sweet": "Manis", "potato": "Kentang", "fried": "Goreng", "grilled": "Bakar",
    "flavored": "Berperisa", "reduced": "Rendah", "fat": "Lemak", "vegetable": "Sayur",
    "dairy": "Susu", "egg": "Telur", "product": "Produk", "rice": "Nasi",
    "fish": "Ikan", "salmon": "Salmon", "tuna": "Tuna", "yogurt": "Yogurt",
    "oatmeal": "Oatmeal", "almond": "Almond", "quinoa": "Quinoa", "pasta": "Pasta",
    "pork": "Daging Babi", "turkey": "Kalkun", "shrimp": "Udang", "carrot": "Wortel",
    "broccoli": "Brokoli", "spinach": "Bayam", "onion": "Bawang", "garlic": "Bawang Putih",
    "corn": "Jagung", "bean": "Kacang", "lentil": "Lentil", "tofu": "Tahu",
    "cereal": "Sereal", "pancake": "Panekuk", "muffin": "Muffin", "cookie": "Kue Kering",
    "chocolate": "Cokelat", "vanilla": "Vanila", "frozen": "Beku", "dried": "Kering",
    "roasted": "Panggang", "boiled": "Rebus", "steamed": "Kukus",
}


def terjemahkan_menu(nama):
    hasil = str(nama)

    for inggris, indonesia in sorted(
        KAMUS.items(),
        key=lambda item: len(item[0]),
        reverse=True,
    ):
        hasil = re.sub(
            rf"\b{re.escape(inggris)}\b",
            indonesia,
            hasil,
            flags=re.IGNORECASE,
        )

    return hasil


@st.cache_data
def load_data():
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

    df.columns = (
        df.columns
        .astype(str)
        .str.strip()
        .str.lower()
    )

    kolom_wajib = ["food_name"] + FITUR
    kolom_hilang = [kolom for kolom in kolom_wajib if kolom not in df.columns]

    if kolom_hilang:
        return None, (
            "Kolom dataset belum sesuai. Kolom yang dibutuhkan: "
            + ", ".join(kolom_wajib)
            + ". Kolom yang tidak ditemukan: "
            + ", ".join(kolom_hilang)
        )

    df = df[kolom_wajib].copy()

    for kolom in FITUR:
        df[kolom] = pd.to_numeric(df[kolom], errors="coerce")

    df = df.dropna(subset=kolom_wajib)
    df = df[(df[FITUR] >= 0).all(axis=1)]
    df = df.drop_duplicates(subset=["food_name"])

    if df.empty:
        return None, "Dataset tidak memiliki data makanan yang valid."

    df["food_name_id"] = df["food_name"].apply(terjemahkan_menu)

    return df, None


def hitung_kebutuhan_kalori(usia, jenis_kelamin, berat, tinggi, faktor_aktivitas):
    if jenis_kelamin == "Pria":
        bmr = (10 * berat) + (6.25 * tinggi) - (5 * usia) + 5
    else:
        bmr = (10 * berat) + (6.25 * tinggi) - (5 * usia) - 161
    tdee = bmr * faktor_aktivitas
    return bmr, tdee


def hitung_bmi(berat, tinggi):
    tinggi_meter = tinggi / 100
    return berat / (tinggi_meter ** 2)


def kategori_bmi(bmi):
    if bmi < 18.5: return "Berat badan kurang"
    elif bmi < 25: return "Berat badan normal"
    elif bmi < 30: return "Berat badan berlebih"
    return "Obesitas"


def format_angka(angka):
    return f"{angka:,.0f}".replace(",", ".")


def ambil_rekomendasi(df, target_nutrisi, jumlah=5):
    if df is None or df.empty:
        return pd.DataFrame()

    scaler = MinMaxScaler()
    data_nutrisi = df[FITUR].astype(float)
    data_scaled = scaler.fit_transform(data_nutrisi)

    target = np.array([target_nutrisi], dtype=float)
    target_scaled = scaler.transform(target)

    scores = cosine_similarity(target_scaled, data_scaled)[0]

    hasil = df.copy()
    hasil["similarity"] = scores
    hasil = hasil.sort_values(by="similarity", ascending=False)

    return hasil.head(jumlah).reset_index(drop=True)


# =========================================================
# 4. FUNGSI KOMPONEN TAMPILAN (DIPISAH UNTUK MENCEGAH CRASH)
# =========================================================

def tampilkan_header(judul, deskripsi):
    st.markdown(f'<div class="section-title">{judul}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="section-subtitle">{deskripsi}</div>', unsafe_allow_html=True)

def tampilkan_kartu(judul, nilai, satuan="", catatan=""):
    st.markdown(f'<div class="card-label">{judul}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="card-value">{nilai} <span class="card-unit">{satuan}</span></div>', unsafe_allow_html=True)
    st.markdown(f'<div class="card-note">{catatan}</div>', unsafe_allow_html=True)

def tampilkan_hero(pill, judul, teks):
    st.markdown(f'<div class="hero"><div class="green-pill">{pill}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="hero-title">{judul}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="hero-text">{teks}</div></div>', unsafe_allow_html=True)

def tampilkan_footer():
    st.markdown('<div class="footer">NutriFit Personal Nutrition Dashboard &nbsp; • &nbsp; Smart Nutrition Recommendation</div>', unsafe_allow_html=True)

# =========================================================
# 5. HEADER DAN IDENTITAS
# =========================================================

with st.sidebar:
    st.markdown('<div class="brand"><div class="brand-icon">N</div><div class="brand-name">Nutri<span>Fit</span></div></div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-label">MENU UTAMA</div>', unsafe_allow_html=True)
    
    halaman = st.radio(
        "Navigasi",
        ["Dashboard", "Profil Pengguna", "Rekomendasi Makanan", "Analisis Nutrisi", "Tentang Sistem"],
        label_visibility="collapsed",
        key="menu_navigasi",
    )
    
    st.markdown("---")
    st.markdown('<div class="sidebar-label">PROFIL PENGGUNA</div>', unsafe_allow_html=True)

    nama = st.text_input("Nama", placeholder="Masukkan nama Anda", key="nama_pengguna")

    col_berat, col_tinggi = st.columns(2)
    with col_berat:
        berat = st.number_input("Berat (kg)", min_value=30, max_value=200, value=70, step=1, key="berat_pengguna")
    with col_tinggi:
        tinggi = st.number_input("Tinggi (cm)", min_value=100, max_value=250, value=170, step=1, key="tinggi_pengguna")

    usia = st.number_input("Usia (tahun)", min_value=10, max_value=100, value=25, step=1, key="usia_pengguna")
    jenis_kelamin = st.selectbox("Jenis Kelamin", ["Pria", "Wanita"], key="gender_pengguna")
    aktivitas = st.selectbox("Aktivitas Fisik", ["Sangat Jarang", "Jarang", "Cukup", "Aktif", "Sangat Aktif"], key="aktivitas_pengguna")

    faktor_aktivitas = {"Sangat Jarang": 1.2, "Jarang": 1.375, "Cukup": 1.55, "Aktif": 1.725, "Sangat Aktif": 1.9}[aktivitas]

    st.markdown("<br>", unsafe_allow_html=True)
    tombol_analisis = st.button("ANALISIS SEKARANG", use_container_width=True, type="primary")
    if tombol_analisis: st.session_state["profil_dianalisis"] = True

    st.markdown("""
        <div style="margin-top: 30px; padding: 15px; background: #202830; border: 1px solid #303A45; border-radius: 12px;">
            <div style="color: #C4F43B; font-size: 12px; font-weight: 700; margin-bottom: 6px;">NUTRIFIT PERSONAL</div>
            <div style="color: #B5BEC9; font-size: 11px; line-height: 1.7;">Analisis nutrisi dan rekomendasi makanan berdasarkan profil pengguna.</div>
        </div>
    """, unsafe_allow_html=True)


# =========================================================
# 6. PERHITUNGAN PROFIL
# =========================================================

bmr, tdee = hitung_kebutuhan_kalori(usia, jenis_kelamin, berat, tinggi, faktor_aktivitas)
bmi = hitung_bmi(berat, tinggi)
kategori = kategori_bmi(bmi)

protein_harian = (tdee * 0.20) / 4
karbo_harian = (tdee * 0.50) / 4
lemak_harian = (tdee * 0.30) / 9

porsi = tdee / 3
protein_porsi = protein_harian / 3
karbo_porsi = karbo_harian / 3
lemak_porsi = lemak_harian / 3

target_nutrisi = [porsi, protein_porsi, karbo_porsi, lemak_porsi]
df, error_dataset = load_data()


# =========================================================
# 7. DASHBOARD UTAMA
# =========================================================

if halaman == "Dashboard":
    tampilkan_hero("PERSONAL NUTRITION DASHBOARD", "Nutrition Tracker Dashboard", "Pantau kebutuhan energi, pahami komposisi nutrisi, dan temukan pilihan makanan yang sesuai dengan kebutuhan harian Anda.")

    c1, c2, c3, c4 = st.columns(4)
    with c1: 
        with st.container():
            st.markdown('<div class="dashboard-card">', unsafe_allow_html=True)
            tampilkan_kartu("Kebutuhan Kalori Harian", format_angka(tdee), "kkal", "Estimasi kebutuhan energi")
            st.markdown('</div>', unsafe_allow_html=True)
    with c2: 
        with st.container():
            st.markdown('<div class="dashboard-card">', unsafe_allow_html=True)
            tampilkan_kartu("Kalori per Porsi", format_angka(porsi), "kkal", "Target untuk satu dari 3 porsi utama")
            st.markdown('</div>', unsafe_allow_html=True)
    with c3: 
        with st.container():
            st.markdown('<div class="dashboard-card">', unsafe_allow_html=True)
            tampilkan_kartu("Protein Harian", f"{protein_harian:.0f}", "gram", "20% dari kebutuhan energi")
            st.markdown('</div>', unsafe_allow_html=True)
    with c4: 
        with st.container():
            st.markdown('<div class="dashboard-card">', unsafe_allow_html=True)
            tampilkan_kartu("Indeks Massa Tubuh", f"{bmi:.1f}", "", kategori)
            st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    kiri, kanan = st.columns([1, 1.6], gap="large")

    with kiri:
        st.markdown('<div class="section-title">Daily Calorie Intake</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-subtitle">Estimasi kebutuhan energi harian</div>', unsafe_allow_html=True)

        fig, ax = plt.subplots(figsize=(5, 3.5))
        fig.patch.set_facecolor("#FFFFFF")
        ax.set_facecolor("#FFFFFF")
        ax.pie([tdee * 0.75, tdee * 0.25], colors=["#A8D927", "#E9EDF2"], startangle=90, counterclock=False, wedgeprops={"width": 0.22, "edgecolor": "#FFFFFF", "linewidth": 4})
        ax.text(0, 0.08, format_angka(tdee), ha="center", va="center", fontsize=24, fontweight="bold", color="#17212B")
        ax.text(0, -0.18, "kkal / hari", ha="center", va="center", fontsize=10, color="#7A8795")
        ax.set_aspect("equal")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        with st.container():
            st.markdown('<div class="profile-box">', unsafe_allow_html=True)
            st.markdown(f'<div style="display:flex; justify-content:space-between; margin-bottom:12px;"><span style="color:#596675;">BMR</span><b style="color:#17212B;">{format_angka(bmr)} kkal</b></div>', unsafe_allow_html=True)
            st.markdown(f'<div style="display:flex; justify-content:space-between; margin-bottom:12px;"><span style="color:#596675;">TDEE</span><b style="color:#17212B;">{format_angka(tdee)} kkal</b></div>', unsafe_allow_html=True)
            st.markdown(f'<div style="display:flex; justify-content:space-between;"><span style="color:#596675;">Target per porsi</span><b style="color:#17212B;">{format_angka(porsi)} kkal</b></div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

    with kanan:
        st.markdown('<div class="section-title">Macronutrient Breakdown</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-subtitle">Target makronutrien harian</div>', unsafe_allow_html=True)

        makro = [("Protein", protein_harian, 20, "#A8D927"), ("Karbohidrat", karbo_harian, 50, "#8D5AE8"), ("Lemak", lemak_harian, 30, "#F3B94F")]
        for nama_makro, gram, persen, warna in makro:
            st.markdown(f'''
                <div style="margin-bottom:25px;">
                    <div style="display:flex; justify-content:space-between; margin-bottom:8px;">
                        <span style="color:#344054; font-size:14px; font-weight:600;">{nama_makro}</span>
                        <span style="color:#667085; font-size:13px;">{gram:.0f} g &nbsp; | &nbsp; {persen}%</span>
                    </div>
                    <div style="width:100%; height:12px; background:#E9EDF2; border-radius:20px; overflow:hidden;">
                        <div style="width:{persen}%; height:100%; background:{warna}; border-radius:20px;"></div>
                    </div>
                </div>
            ''', unsafe_allow_html=True)
            
        st.markdown('<div class="info-box">Target makronutrien menggunakan pembagian energi 20% protein, 50% karbohidrat, dan 30% lemak. Nilai ini merupakan estimasi awal.</div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-title">Rekomendasi Makanan</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-subtitle">Pilihan makanan berdasarkan target nutrisi Anda</div>', unsafe_allow_html=True)

    if error_dataset:
        st.warning(error_dataset)
    else:
        rekomendasi = ambil_rekomendasi(df, target_nutrisi, jumlah=3)
        if rekomendasi.empty:
            st.info("Belum ada rekomendasi makanan.")
        else:
            kolom_menu = st.columns(3)
            for i, (_, makanan) in enumerate(rekomendasi.iterrows()):
                with kolom_menu[i]:
                    with st.container():
                        st.markdown('<div class="dashboard-card">', unsafe_allow_html=True)
                        st.markdown(f'<div class="green-pill">MENU {i + 1}</div>', unsafe_allow_html=True)
                        st.markdown(f'<div class="food-name">{makanan["food_name_id"]}</div>', unsafe_allow_html=True)
                        st.markdown(f'<div class="food-detail">{makanan["calories"]:.0f} kkal</div>', unsafe_allow_html=True)
                        st.markdown('<hr style="border:0; border-top:1px solid #E9EDF2;">', unsafe_allow_html=True)
                        st.markdown(f'<div class="food-detail">Protein: {makanan["protein"]:.1f} g</div>', unsafe_allow_html=True)
                        st.markdown(f'<div class="food-detail">Karbohidrat: {makanan["carbs"]:.1f} g</div>', unsafe_allow_html=True)
                        st.markdown(f'<div class="food-detail">Lemak: {makanan["fat"]:.1f} g</div>', unsafe_allow_html=True)
                        st.markdown('</div>', unsafe_allow_html=True)

    tampilkan_footer()


# =========================================================
# 8. HALAMAN PROFIL PENGGUNA
# =========================================================

elif halaman == "Profil Pengguna":
    tampilkan_header("Profil Pengguna", "Informasi profil dan estimasi kebutuhan energi harian Anda.")
    
    col_profil, col_hasil = st.columns([1, 1.3], gap="large")

    with col_profil:
        st.markdown('<div class="section-title">Informasi Personal</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-subtitle">Profil yang digunakan dalam perhitungan</div>', unsafe_allow_html=True)
        
        with st.container():
            st.markdown('<div class="profile-box">', unsafe_allow_html=True)
            st.markdown('<div style="color:#7A8795; font-size:12px; margin-bottom:5px;">NAMA PENGGUNA</div>', unsafe_allow_html=True)
            st.markdown(f'<div style="color:#17212B; font-size:24px; font-weight:800; margin-bottom:20px;">{nama.strip() if nama.strip() else "Pengguna NutriFit"}</div>', unsafe_allow_html=True)
            st.markdown(f'<div style="display:flex; justify-content:space-between; margin-bottom:13px;"><span style="color:#596675;">Jenis Kelamin</span><b style="color:#17212B;">{jenis_kelamin}</b></div>', unsafe_allow_html=True)
            st.markdown(f'<div style="display:flex; justify-content:space-between; margin-bottom:13px;"><span style="color:#596675;">Usia</span><b style="color:#17212B;">{usia} tahun</b></div>', unsafe_allow_html=True)
            st.markdown(f'<div style="display:flex; justify-content:space-between; margin-bottom:13px;"><span style="color:#596675;">Berat Badan</span><b style="color:#17212B;">{berat} kg</b></div>', unsafe_allow_html=True)
            st.markdown(f'<div style="display:flex; justify-content:space-between; margin-bottom:13px;"><span style="color:#596675;">Tinggi Badan</span><b style="color:#17212B;">{tinggi} cm</b></div>', unsafe_allow_html=True)
            st.markdown(f'<div style="display:flex; justify-content:space-between;"><span style="color:#596675;">Aktivitas</span><b style="color:#17212B;">{aktivitas}</b></div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

    with col_hasil:
        st.markdown('<div class="section-title">Hasil Perhitungan</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-subtitle">Estimasi kebutuhan energi dan status BMI</div>', unsafe_allow_html=True)

        c1, c2 = st.columns(2)
        with c1: 
            with st.container():
                st.markdown('<div class="dashboard-card">', unsafe_allow_html=True)
                tampilkan_kartu("BMR", format_angka(bmr), "kkal", "Energi saat istirahat")
                st.markdown('</div>', unsafe_allow_html=True)
        with c2: 
            with st.container():
                st.markdown('<div class="dashboard-card">', unsafe_allow_html=True)
                tampilkan_kartu("TDEE", format_angka(tdee), "kkal", "Estimasi energi harian")
                st.markdown('</div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        c3, c4 = st.columns(2)
        with c3: 
            with st.container():
                st.markdown('<div class="dashboard-card">', unsafe_allow_html=True)
                tampilkan_kartu("BMI", f"{bmi:.1f}", "", kategori)
                st.markdown('</div>', unsafe_allow_html=True)
        with c4: 
            with st.container():
                st.markdown('<div class="dashboard-card">', unsafe_allow_html=True)
                tampilkan_kartu("Target Kalori", format_angka(porsi), "kkal", "Per porsi utama")
                st.markdown('</div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(f'<div class="info-box">Kebutuhan energi harian Anda diperkirakan sebesar {format_angka(tdee)} kkal. Perhitungan menggunakan rumus Mifflin-St Jeor dan faktor aktivitas yang dipilih pada sidebar.</div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-title">Target Makronutrien</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-subtitle">Perkiraan kebutuhan protein, karbohidrat, dan lemak</div>', unsafe_allow_html=True)

    m1, m2, m3 = st.columns(3)
    with m1: 
        with st.container():
            st.markdown('<div class="dashboard-card">', unsafe_allow_html=True)
            tampilkan_kartu("Protein", f"{protein_harian:.1f}", "gram / hari", "20% energi harian")
            st.markdown('</div>', unsafe_allow_html=True)
    with m2: 
        with st.container():
            st.markdown('<div class="dashboard-card">', unsafe_allow_html=True)
            tampilkan_kartu("Karbohidrat", f"{karbo_harian:.1f}", "gram / hari", "50% energi harian")
            st.markdown('</div>', unsafe_allow_html=True)
    with m3: 
        with st.container():
            st.markdown('<div class="dashboard-card">', unsafe_allow_html=True)
            tampilkan_kartu("Lemak", f"{lemak_harian:.1f}", "gram / hari", "30% energi harian")
            st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="info-box">BMR dan TDEE adalah estimasi, bukan pengukuran langsung. Kebutuhan energi aktual dapat berbeda berdasarkan kondisi kesehatan, komposisi tubuh, dan tujuan pengguna.</div>', unsafe_allow_html=True)
    tampilkan_footer()


# =========================================================
# 9. HALAMAN REKOMENDASI MAKANAN
# =========================================================

elif halaman == "Rekomendasi Makanan":
    tampilkan_header("Rekomendasi Makanan", "Temukan pilihan makanan berdasarkan kemiripan kandungan nutrisi.")

    if error_dataset:
        st.error(error_dataset)
    else:
        tampilkan_hero("PERSONAL FOOD MATCH", f"Rekomendasi untuk {nama.strip() if nama.strip() else 'Anda'}", "Sistem membandingkan kandungan kalori, protein, karbohidrat, dan lemak dari dataset dengan target nutrisi per porsi Anda.")

        st.markdown('<div class="section-title">Target Nutrisi per Porsi</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-subtitle">Nilai acuan untuk pencarian makanan</div>', unsafe_allow_html=True)

        t1, t2, t3, t4 = st.columns(4)
        with t1: 
            with st.container():
                st.markdown('<div class="dashboard-card">', unsafe_allow_html=True)
                tampilkan_kartu("Kalori", format_angka(porsi), "kkal", "Target per porsi")
                st.markdown('</div>', unsafe_allow_html=True)
        with t2: 
            with st.container():
                st.markdown('<div class="dashboard-card">', unsafe_allow_html=True)
                tampilkan_kartu("Protein", f"{protein_porsi:.1f}", "gram", "Target per porsi")
                st.markdown('</div>', unsafe_allow_html=True)
        with t3: 
            with st.container():
                st.markdown('<div class="dashboard-card">', unsafe_allow_html=True)
                tampilkan_kartu("Karbohidrat", f"{karbo_porsi:.1f}", "gram", "Target per porsi")
                st.markdown('</div>', unsafe_allow_html=True)
        with t4: 
            with st.container():
                st.markdown('<div class="dashboard-card">', unsafe_allow_html=True)
                tampilkan_kartu("Lemak", f"{lemak_porsi:.1f}", "gram", "Target per porsi")
                st.markdown('</div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        jumlah_menu = st.selectbox("Jumlah rekomendasi", [5, 10, 15, 20], index=0)
        hasil = ambil_rekomendasi(df, target_nutrisi, jumlah=jumlah_menu)

        if hasil.empty:
            st.info("Tidak ada rekomendasi yang tersedia.")
        else:
            st.markdown('<div class="section-title">Daftar Rekomendasi</div>', unsafe_allow_html=True)
            for i, makanan in hasil.iterrows():
                with st.container():
                    c1, c2 = st.columns([1.5, 1])
                    with c1:
                        st.markdown('<div class="profile-box">', unsafe_allow_html=True)
                        st.markdown(f'<div class="green-pill">REKOMENDASI {i + 1}</div>', unsafe_allow_html=True)
                        st.markdown(f'<div style="font-size:20px; color:#17212B; font-weight:800; margin-bottom:8px;">{makanan["food_name_id"]}</div>', unsafe_allow_html=True)
                        st.markdown(f'<div style="color:#7A8795; font-size:13px;">Skor kemiripan: {makanan["similarity"]:.4f}</div>', unsafe_allow_html=True)
                        st.markdown('</div>', unsafe_allow_html=True)
                    with c2:
                        st.markdown('<div class="profile-box">', unsafe_allow_html=True)
                        st.markdown(f'<div style="display:flex; justify-content:space-between; margin-bottom:12px;"><span style="color:#596675;">Kalori</span><b style="color:#17212B;">{makanan["calories"]:.0f} kkal</b></div>', unsafe_allow_html=True)
                        st.markdown(f'<div style="display:flex; justify-content:space-between; margin-bottom:12px;"><span style="color:#596675;">Protein</span><b style="color:#17212B;">{makanan["protein"]:.1f} g</b></div>', unsafe_allow_html=True)
                        st.markdown(f'<div style="display:flex; justify-content:space-between; margin-bottom:12px;"><span style="color:#596675;">Karbohidrat</span><b style="color:#17212B;">{makanan["carbs"]:.1f} g</b></div>', unsafe_allow_html=True)
                        st.markdown(f'<div style="display:flex; justify-content:space-between;"><span style="color:#596675;">Lemak</span><b style="color:#17212B;">{makanan["fat"]:.1f} g</b></div>', unsafe_allow_html=True)
                        st.markdown('</div>', unsafe_allow_html=True)

            st.markdown('<div class="info-box">Skor kemiripan menunjukkan seberapa dekat profil nutrisi makanan dengan target nutrisi per porsi. Skor bukan penilaian kualitas makanan atau jaminan bahwa makanan tersebut paling sehat untuk semua orang.</div>', unsafe_allow_html=True)

    tampilkan_footer()


# =========================================================
# 10. HALAMAN ANALISIS NUTRISI
# =========================================================

elif halaman == "Analisis Nutrisi":
    tampilkan_header("Analisis Nutrisi", "Lihat perbandingan kebutuhan energi dan komposisi nutrisi.")

    c1, c2, c3 = st.columns(3)
    with c1: 
        with st.container():
            st.markdown('<div class="dashboard-card">', unsafe_allow_html=True)
            tampilkan_kartu("BMR", format_angka(bmr), "kkal", "Energi basal")
            st.markdown('</div>', unsafe_allow_html=True)
    with c2: 
        with st.container():
            st.markdown('<div class="dashboard-card">', unsafe_allow_html=True)
            tampilkan_kartu("TDEE", format_angka(tdee), "kkal", "Kebutuhan harian")
            st.markdown('</div>', unsafe_allow_html=True)
    with c3: 
        with st.container():
            st.markdown('<div class="dashboard-card">', unsafe_allow_html=True)
            tampilkan_kartu("Target per Porsi", format_angka(porsi), "kkal", "Satu dari 3 porsi utama")
            st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    if error_dataset:
        st.error(error_dataset)
    else:
        hasil = ambil_rekomendasi(df, target_nutrisi, jumlah=5)
        st.markdown('<div class="section-title">Kalori vs Target</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-subtitle">Perbandingan kalori lima makanan teratas dengan target per porsi</div>', unsafe_allow_html=True)

        if not hasil.empty:
            fig, ax = plt.subplots(figsize=(10, 4))
            fig.patch.set_facecolor("#FFFFFF")
            ax.set_facecolor("#FFFFFF")
            
            nama_makanan = hasil["food_name_id"].astype(str)
            kalori = hasil["calories"].astype(float)
            warna = ["#A8D927" if nilai <= porsi else "#8D5AE8" for nilai in kalori]

            bars = ax.barh(nama_makanan, kalori, color=warna, height=0.55)
            ax.axvline(x=porsi, color="#344054", linestyle="--", linewidth=1.5, label=f"Target {porsi:.0f} kkal")

            batas_kanan = max(float(kalori.max()) * 1.25, porsi * 1.25, 100)
            ax.set_xlim(0, batas_kanan)

            for bar in bars:
                lebar = bar.get_width()
                ax.text(lebar + batas_kanan * 0.015, bar.get_y() + bar.get_height() / 2, f"{lebar:.0f} kkal", ha="left", va="center", color="#344054", fontsize=9)

            ax.set_xlabel("Kalori (kkal)", color="#667085", fontsize=10)
            ax.tick_params(axis="both", colors="#667085", labelsize=9)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_visible(False)
            ax.spines["bottom"].set_color("#E5EAF0")
            ax.grid(axis="x", linestyle="--", alpha=0.2)
            ax.set_axisbelow(True)
            ax.legend(loc="lower right", frameon=False, fontsize=9)

            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-title">Komposisi Makronutrien</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-subtitle">Distribusi target energi harian</div>', unsafe_allow_html=True)

        kiri, kanan = st.columns([1, 1.2], gap="large")

        with kiri:
            fig, ax = plt.subplots(figsize=(5, 4))
            fig.patch.set_facecolor("#FFFFFF")
            ax.set_facecolor("#FFFFFF")
            ax.pie([20, 50, 30], labels=["Protein", "Karbohidrat", "Lemak"], autopct="%1.0f%%", startangle=90, colors=["#A8D927", "#8D5AE8", "#F3B94F"], textprops={"color": "#344054", "fontsize": 10}, wedgeprops={"edgecolor": "#FFFFFF", "linewidth": 3})
            ax.set_aspect("equal")
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        with kanan:
            data_makro = pd.DataFrame({
                "Makronutrien": ["Protein", "Karbohidrat", "Lemak"],
                "Target Harian (gram)": [protein_harian, karbo_harian, lemak_harian],
                "Target per Porsi (gram)": [protein_porsi, karbo_porsi, lemak_porsi],
            })
            st.dataframe(data_makro, use_container_width=True, hide_index=True)
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown(f'<div class="info-box">Total kebutuhan energi harian: {format_angka(tdee)} kkal. Target makronutrien dihitung dari pembagian 20% protein, 50% karbohidrat, dan 30% lemak.</div>', unsafe_allow_html=True)

    tampilkan_footer()


# =========================================================
# 11. HALAMAN TENTANG SISTEM
# =========================================================

elif halaman == "Tentang Sistem":
    tampilkan_header("Tentang NutriFit", "Informasi mengenai sistem, metode perhitungan, dan cara penggunaan.")
    
    tampilkan_hero("SMART NUTRITION SYSTEM", "Apa itu NutriFit?", "NutriFit adalah sistem rekomendasi makanan yang membantu pengguna memahami estimasi kebutuhan energi dan kandungan nutrisi makanan berdasarkan profil pribadi. Sistem menggunakan data nutrisi makanan untuk menampilkan pilihan yang mendekati target nutrisi pengguna.")

    kolom1, kolom2 = st.columns(2, gap="large")

    with kolom1:
        with st.container():
            st.markdown('<div class="profile-box">', unsafe_allow_html=True)
            st.markdown('<div style="font-size:18px; color:#17212B; font-weight:800; margin-bottom:12px;">01. Perhitungan BMR</div>', unsafe_allow_html=True)
            st.markdown('<div style="color:#718096; font-size:13px; line-height:1.9;">Basal Metabolic Rate (BMR) dihitung menggunakan rumus Mifflin-St Jeor berdasarkan berat badan, tinggi badan, usia, dan jenis kelamin.</div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)
        with st.container():
            st.markdown('<div class="profile-box">', unsafe_allow_html=True)
            st.markdown('<div style="font-size:18px; color:#17212B; font-weight:800; margin-bottom:12px;">02. Perhitungan TDEE</div>', unsafe_allow_html=True)
            st.markdown('<div style="color:#718096; font-size:13px; line-height:1.9;">Total Daily Energy Expenditure (TDEE) diperoleh dengan mengalikan BMR dengan faktor aktivitas fisik pengguna.</div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

    with kolom2:
        with st.container():
            st.markdown('<div class="profile-box">', unsafe_allow_html=True)
            st.markdown('<div style="font-size:18px; color:#17212B; font-weight:800; margin-bottom:12px;">03. Analisis Nutrisi</div>', unsafe_allow_html=True)
            st.markdown('<div style="color:#718096; font-size:13px; line-height:1.9;">Sistem menggunakan kandungan kalori, protein, karbohidrat, dan lemak dari dataset untuk membandingkan makanan dengan target pengguna.</div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)
        with st.container():
            st.markdown('<div class="profile-box">', unsafe_allow_html=True)
            st.markdown('<div style="font-size:18px; color:#17212B; font-weight:800; margin-bottom:12px;">04. Metode Rekomendasi</div>', unsafe_allow_html=True)
            st.markdown('<div style="color:#718096; font-size:13px; line-height:1.9;">MinMaxScaler digunakan untuk normalisasi fitur. Cosine Similarity kemudian menghitung kemiripan antara target nutrisi dan kandungan makanan.</div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="info-box"><b>Catatan penggunaan:</b> Hasil perhitungan merupakan estimasi untuk membantu memahami kebutuhan nutrisi. Hasil bukan diagnosis medis, bukan pengganti konsultasi dengan dokter atau ahli gizi, dan tidak mempertimbangkan seluruh kondisi kesehatan.</div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    
    with st.container():
        st.markdown('<div class="profile-box">', unsafe_allow_html=True)
        st.markdown('<div style="color:#17212B; font-size:16px; font-weight:800; margin-bottom:10px;">Dataset yang digunakan</div>', unsafe_allow_html=True)
        st.markdown('<div style="color:#718096; font-size:13px; line-height:1.9;">NutriFit membaca data makanan dari file <b>Food_Nutrition_Dataset.csv</b>. Dataset harus memiliki kolom food_name, calories, protein, carbs, dan fat.</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
        
    tampilkan_footer()