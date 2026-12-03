import os
import re
import joblib
import pandas as pd
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# Pastikan folder 'models' tersedia
os.makedirs("models", exist_ok=True)

# ==========================================
# 1. LOAD DATASET DARI FOLDER 'dataset/'
# ==========================================
file_path = "dataset/Mental Health Sentiment Analysis Dataset.csv"

df = None
for enc in ["utf-8", "latin1", "cp1252"]:
    try:
        temp_df = pd.read_csv(file_path, encoding=enc)
        if len(temp_df.columns) == 1:
            temp_df = pd.read_csv(file_path, encoding=enc, sep=";")
        df = temp_df
        print(f"Berhasil membaca dataset dengan encoding: {enc}")
        break
    except UnicodeDecodeError:
        continue

if df is None:
    raise ValueError("Gagal membaca file CSV dengan encoding standar.")

# Rapikan nama kolom (hapus spasi tersembunyi jika ada)
df.columns = df.columns.str.strip()
print("Kolom ditemukan:", df.columns.tolist())

# Bersihkan baris kosong & duplikat
df = df[['Text', 'Sentimen']].dropna().drop_duplicates()

print("=== INFO DATASET ===")
print(f"Total data bersih: {len(df)} baris")
print(df['Sentimen'].value_counts())

# ==========================================
# 2. TEXT PREPROCESSING
# ==========================================
stemmer = StemmerFactory().create_stemmer()
stopword_remover = StopWordRemoverFactory().create_stop_word_remover()

kamus_slang = {
    "gw": "saya", "gue": "saya", "w": "saya", "aku": "saya",
    "bgt": "banget", "udh": "sudah", "sdh": "sudah",
    "gak": "tidak", "ga": "tidak", "nggak": "tidak", "kaga": "tidak",
    "pengen": "ingin", "capek": "lelah", "yg": "yang", "dgn": "dengan"
}

def preprocess_text(teks):
    teks = str(teks)
    teks = re.sub(r'http\S+|www\S+|@\w+|#\w+', '', teks)
    teks = re.sub(r'[^a-zA-Z\s]', ' ', teks)
    teks = teks.lower()
    kata_baku = [kamus_slang.get(k, k) for k in teks.split()]
    teks = " ".join(kata_baku)
    teks = stopword_remover.remove(teks)
    teks = stemmer.stem(teks)
    return teks

print("\nSedang melakukan text preprocessing (mohon tunggu)...")
df['clean_text'] = df['Text'].apply(preprocess_text)

# Simpan hasil preprocessing agar bisa dicek di Excel/CSV
df.to_csv("dataset/dataset_bersih.csv", index=False)

# ==========================================
# 3. SPLIT DATA (80% Latih, 20% Uji)
# ==========================================
X_train, X_test, y_train, y_test = train_test_split(
    df['clean_text'], df['Sentimen'], test_size=0.2, random_state=42, stratify=df['Sentimen']
)

# ==========================================
# 4. EKSTRAKSI FITUR TF-IDF
# ==========================================
tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# ==========================================
# 5. TRAINING LINEAR SVM
# ==========================================
print("Melatih model Linear SVM...")
base_svm = LinearSVC(C=1.0, class_weight='balanced', random_state=42)
model_svm = CalibratedClassifierCV(base_svm)
model_svm.fit(X_train_tfidf, y_train)

# ==========================================
# 6. EVALUASI MODEL
# ==========================================
y_pred = model_svm.predict(X_test_tfidf)
print(f"\n=== HASIL EVALUASI ===")
print(f"Akurasi Model: {accuracy_score(y_test, y_pred) * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# ==========================================
# 7. SIMPAN MODEL KE FOLDER 'models/'
# ==========================================
joblib.dump(tfidf, "models/tfidf_vectorizer.joblib")
joblib.dump(model_svm, "models/svm_mental_health.joblib")
print("\nSelesai! File model tersimpan di folder 'models/'.")