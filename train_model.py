# train_model.py
"""
Pelatihan model analisis sentimen berdasarkan datasetdana.csv.
Output:
- sentiment_model.pkl
- tfidf_vectorizer.pkl
- metrics.json (berisi akurasi, precision, recall, F1-score per kelas)
"""

import pandas as pd
import re
import joblib
import json
import os
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report
)

# === 1. Muat dataset ===
print("📚 Memuat dataset...")
df = pd.read_csv("combined_dataset.csv")

# Validasi kolom
if 'content' not in df.columns or 'pelabelan 3 kelas' not in df.columns:
    raise ValueError("Kolom 'content' atau 'pelabelan 3 kelas' tidak ditemukan!")

# === 2. Preprocessing ===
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

# Sastrawi
stop_factory = StopWordRemoverFactory()
stop_remover = stop_factory.create_stop_word_remover()
stemmer_factory = StemmerFactory()
stemmer = stemmer_factory.create_stemmer()

def preprocess(text):
    text = clean_text(text)
    if text == "":
        return ""
    text = stop_remover.remove(text)
    text = stemmer.stem(text)
    return text

print("🧹 Membersihkan teks...")
df['cleaned'] = df['content'].apply(preprocess)
df = df[df['cleaned'] != ""]

# Standarisasi label
df['label'] = df['pelabelan 3 kelas'].str.lower().str.strip()
valid_labels = {'positif', 'negatif', 'netral'}
df = df[df['label'].isin(valid_labels)]

print(f"✅ Tersisa {len(df)} ulasan setelah preprocessing.")

# === 3. Vectorisasi TF-IDF ===
X = df['cleaned']
y = df['label']

print("🔢 Melakukan TF-IDF...")
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
X_tfidf = vectorizer.fit_transform(X)

# === 4. Split data ===
X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf, y, test_size=0.2, random_state=42, stratify=y
)

# === 5. Pelatihan model ===
print("🧠 Melatih model SVM...")
model = SVC(kernel='linear', probability=True, random_state=42)
model.fit(X_train, y_train)

# === 6. Evaluasi ===
y_pred = model.predict(X_test)

# Metrik utama
acc = accuracy_score(y_test, y_pred)
precision, recall, f1, _ = precision_recall_fscore_support(
    y_test, y_pred, average=None, labels=['negatif', 'netral', 'positif']
)

# Classification report
report = classification_report(
    y_test, y_pred, target_names=['negatif', 'netral', 'positif']
)
print("\n📋 Classification Report:")
print(report)

# Simpan metrik ke JSON
metrics = {
    "accuracy": float(acc),
    "precision_per_class": {
        "negatif": float(precision[0]),
        "netral": float(precision[1]),
        "positif": float(precision[2]),
    },
    "recall_per_class": {
        "negatif": float(recall[0]),
        "netral": float(recall[1]),
        "positif": float(recall[2]),
    },
    "f1_per_class": {
        "negatif": float(f1[0]),
        "netral": float(f1[1]),
        "positif": float(f1[2]),
    }
}

with open("metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=4, ensure_ascii=False)

print(f"🎯 Akurasi: {acc:.2%}")
print("📁 Model, vectorizer, dan metrik telah disimpan!")

# === 7. Simpan artefak ===
joblib.dump(model, "sentiment_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")