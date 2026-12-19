import os
import json
import joblib
import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FOLDER_MODEL = os.path.join(BASE_DIR, "model_projek")

st.set_page_config(
    page_title="Klasifikasi Gambar (KNN & Random Forest)",
    page_icon="🔍",
    layout="wide",
)


@st.cache_resource
def muat_artefak():
    scaler = joblib.load(os.path.join(FOLDER_MODEL, "scaler.joblib"))
    knn = joblib.load(os.path.join(FOLDER_MODEL, "model_knn.joblib"))
    rf = joblib.load(os.path.join(FOLDER_MODEL, "model_rf.joblib"))

    with open(os.path.join(FOLDER_MODEL, "konfigurasi.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)

    return scaler, knn, rf, cfg


def ekstrak_fitur_convex_hull(gambar_pil, jumlah_fitur_target):
    img_np = np.array(gambar_pil.convert("RGB"))
    img_cv = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    img_hull = img_np.copy()

    luas_kontur_total = 0.0
    luas_hull_total = 0.0
    keliling_hull_total = 0.0

    for cnt in contours:
        if cv2.contourArea(cnt) >= 100:
            hull = cv2.convexHull(cnt)
            luas_kontur_total += cv2.contourArea(cnt)
            luas_hull_total += cv2.contourArea(hull)
            keliling_hull_total += cv2.arcLength(hull, True)
            cv2.drawContours(img_hull, [cnt], -1, (0, 255, 0), 2)
            cv2.drawContours(img_hull, [hull], -1, (255, 0, 0), 3)

    solidity = luas_kontur_total / (luas_hull_total + 1e-7)

    fitur_dasar = [luas_kontur_total, luas_hull_total, keliling_hull_total, solidity]
    if len(fitur_dasar) < jumlah_fitur_target:
        fitur = np.pad(fitur_dasar, (0, jumlah_fitur_target - len(fitur_dasar)))
    else:
        fitur = np.array(fitur_dasar[:jumlah_fitur_target], dtype=np.float32)

    return fitur.reshape(1, -1), thresh, img_hull


def prediksi(fitur_raw, nama_model, scaler, knn, rf):
    fitur_scaled = scaler.transform(fitur_raw)

    if nama_model == "KNN (Euclidean, K=7)":
        proba = knn.predict_proba(fitur_scaled)[0]
    else:
        proba = rf.predict_proba(fitur_scaled)[0]

    return float(proba[0]), float(proba[1])


try:
    scaler, knn, rf, cfg = muat_artefak()
    jumlah_fitur = cfg["jumlah_fitur"]
except FileNotFoundError:
    st.error(
        f"Folder atau file model tidak ditemukan di `{FOLDER_MODEL}`. "
        "Pastikan `scaler.joblib`, `model_knn.joblib`, `model_rf.joblib`, "
        "dan `konfigurasi.json` sudah diunggah ke folder `model_projek/`."
    )
    st.stop()

st.title("🔍 Deteksi & Klasifikasi (Convex Hull + KNN / Random Forest)")
st.write(
    "Unggah gambar untuk melihat hasil ekstraksi **Convex Hull** sekaligus "
    "prediksi kelas (**Real** atau **Fake**) menggunakan model **KNN** dan **Random Forest**."
)

daftar_model = list(cfg["akurasi"].keys())
idx_default = (
    daftar_model.index(cfg["model_terbaik"])
    if cfg["model_terbaik"] in daftar_model
    else 0
)

with st.sidebar:
    st.header("Pengaturan")
    pilihan = st.radio("Pilih model klasifikasi", daftar_model, index=idx_default)
    st.caption("Akurasi pada data uji:")
    for nama, ak in cfg["akurasi"].items():
        st.write(f"- **{nama}**: {ak * 100:.2f}%")

file_gambar = st.file_uploader("Unggah gambar", type=["jpg", "jpeg", "png", "bmp"])

if file_gambar is not None:
    gambar = ImageOps.exif_transpose(Image.open(file_gambar))

    with st.spinner("Mengekstraksi fitur & menjalankan prediksi..."):
        fitur_raw, thresh_img, hull_img = ekstrak_fitur_convex_hull(gambar, jumlah_fitur)
        p_real, p_fake = prediksi(fitur_raw, pilihan, scaler, knn, rf)

    kol_g1, kol_g2, kol_g3 = st.columns(3)
    with kol_g1:
        st.subheader("Gambar Asli")
        st.image(gambar, use_container_width=True)
    with kol_g2:
        st.subheader("Thresholding")
        st.image(thresh_img, use_container_width=True)
    with kol_g3:
        st.subheader("Convex Hull")
        st.image(hull_img, use_container_width=True)

    st.divider()

    if p_real >= p_fake:
        st.success(f"Prediksi ({pilihan}): **REAL** ({p_real * 100:.1f}%)")
    else:
        st.error(f"Prediksi ({pilihan}): **FAKE** ({p_fake * 100:.1f}%)")

    m1, m2 = st.columns(2)
    m1.metric("Real", f"{p_real * 100:.1f}%")
    m2.metric("Fake", f"{p_fake * 100:.1f}%")
    st.progress(float(p_real))
    st.caption("Keterangan warna: Hijau = Kontur Asli | Merah = Convex Hull")
else:
    st.info("Silakan unggah gambar untuk memulai.")
