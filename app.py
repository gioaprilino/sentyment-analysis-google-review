# app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import re
import urllib.parse
import json
import os
import base64
import requests
from google_play_scraper import reviews, Sort
from collections import Counter
import matplotlib.pyplot as plt

# === Konfigurasi ===
st.set_page_config(page_title="Analisis Sentimen Play Store", layout="wide")

# === Baca metrik evaluasi di sidebar ===
if os.path.exists("metrics.json"):
    with open("metrics.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)
    with st.sidebar:
        st.markdown("### 📊 Evaluasi Model")
        st.write(f"**Akurasi:** `{metrics['accuracy']:.2%}`")
        for label in ["positif", "netral", "negatif"]:
            f1 = metrics['f1_per_class'][label]
            st.write(f"- `{label.capitalize()}`: `{f1:.2%}`")
        st.caption("Model dilatih dari dataset ulasan DANA.")
        st.divider()
else:
    with st.sidebar:
        st.warning("⚠️ Jalankan `train_model.py` terlebih dahulu.")

# === Cek model ===
if not os.path.exists("sentiment_model.pkl") or not os.path.exists("tfidf_vectorizer.pkl"):
    st.error("❌ Model tidak ditemukan! Jalankan `train_model.py`.")
    st.stop()

model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

# === Preprocessing (sama dengan train_model.py) ===
def clean_text(text):
    if pd.isna(text) or str(text).strip() == "":
        return ""
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#', '', text)
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

try:
    from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
    stop_factory = StopWordRemoverFactory()
    stop_remover = stop_factory.create_stop_word_remover()
    stemmer_factory = StemmerFactory()
    stemmer = stemmer_factory.create_stemmer()
    def preprocess(text):
        text = clean_text(text)
        if text == "": return ""
        text = stop_remover.remove(text)
        text = stemmer.stem(text)
        return text
except:
    def preprocess(text):
        return clean_text(text)

# === Scraping ===
@st.cache_data(ttl=3600)
def fetch_reviews(app_id, n=100):
    try:
        result, _ = reviews(app_id, lang='id', country='id', sort=Sort.NEWEST, count=n)
        if not result:
            return pd.DataFrame()
        df = pd.DataFrame(result)[['content', 'score', 'at']]
        df['cleaned'] = df['content'].apply(preprocess)
        return df
    except Exception as e:
        st.error(f"Error: {str(e)}")
        return pd.DataFrame()

# === Prediksi ===
def predict_sentiment_batch(df):
    texts = df['cleaned'].fillna("")
    X = vectorizer.transform(texts)
    preds = model.predict(X)
    probs = model.predict_proba(X)
    df['sentimen'] = preds
    df['confidence'] = np.max(probs, axis=1)
    return df

# === UI Utama ===
st.title("🔍 Analisis Sentimen Ulasan Google Play Store")
st.markdown("Masukkan **App ID** atau **Link Play Store** untuk analisis.")

input_type = st.radio("Input:", ("App ID", "Link Play Store"), horizontal=True)
user_input = st.text_input("Contoh: `id.dana.danabijak`")

if not user_input:
    st.info("👆 Masukkan input terlebih dahulu.")
    st.stop()

# Ekstrak App ID
if input_type == "Link Play Store":
    parsed = urllib.parse.urlparse(user_input)
    app_id = urllib.parse.parse_qs(parsed.query).get('id', [None])[0]
    if not app_id:
        app_id = user_input.strip().split('/')[-1]
else:
    app_id = user_input.strip()

if len(app_id) < 3:
    st.error("❌ App ID tidak valid.")
    st.stop()

n_reviews = st.slider("Jumlah ulasan:", 10, 200, 50, step=10)

if st.button("🚀 Analisis"):
    with st.spinner("Mengambil ulasan..."):
        df_raw = fetch_reviews(app_id, n_reviews)
    if df_raw.empty:
        st.error("Tidak ada ulasan.")
        st.stop()

    with st.spinner("Menganalisis sentimen..."):
        df_result = predict_sentiment_batch(df_raw)

    st.subheader("✏️ Koreksi Label (Opsional)")
    editable_df = st.data_editor(
        df_result[['content', 'sentimen']].rename(columns={'sentimen': 'pelabelan 3 kelas'}),
        width="stetch",
        num_rows="dynamic"
    )

    # Simpan perubahan ke GitHub
    if st.button("✅ Konfirmasi Perubahan"):
        # Siapkan data baru
        new_data = editable_df.copy()
        new_data['userName'] = 'user-corrected'
        new_data['score'] = 5  # opsional, bisa ambil dari df_result
        new_data['at'] = pd.Timestamp.now()

        # Baca active_dataset.csv dari GitHub (opsional, tapi kita asumsikan overwrite)
        csv_content = new_data.to_csv(index=False)

        # Kirim ke GitHub
        GITHUB_TOKEN = st.secrets.get("GITHUB_TOKEN", "")
        if not GITHUB_TOKEN:
            st.error("❌ `GITHUB_TOKEN` belum diatur di Streamlit Secrets.")
            st.stop()

        REPO = st.secrets.get("GITHUB_REPO", "")  # misal: "username/repo-name"
        if not REPO:
            st.error("❌ `GITHUB_REPO` belum diatur di Streamlit Secrets.")
            st.stop()

        FILE_PATH = "active_dataset.csv"
        url = f"https://api.github.com/repos/{REPO}/contents/{FILE_PATH}"
        headers = {"Authorization": f"token {GITHUB_TOKEN}"}

        # Dapatkan SHA file (jika ada)
        resp_get = requests.get(url, headers=headers)
        sha = ""
        if resp_get.status_code == 200:
            sha = resp_get.json().get("sha", "")

        # Encode content
        content_b64 = base64.b64encode(csv_content.encode("utf-8")).decode("utf-8")

        payload = {
            "message": "Update active_dataset.csv from Streamlit UI",
            "content": content_b64,
            "branch": "main"
        }
        if sha:
            payload["sha"] = sha

        resp = requests.put(url, json=payload, headers=headers)
        if resp.status_code in [200, 201]:
            st.success("✅ Perubahan dikirim ke GitHub! GitHub Action akan segera memperbarui model.")
        else:
            st.error(f"❌ Gagal: {resp.json()}")