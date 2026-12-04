import os
import json
import pickle
from collections import Counter
import numpy as np

os.makedirs("models", exist_ok=True)

file_input = "dataset/02_cleaned_corpus.json"
file_output = "models/03_tfidf_features.pkl"

# ==============================================================================
# 1. CLASS TF-IDF VECTORIZER (ORIGINAL CODE DENGAN NUMPY)
# ==============================================================================
class TfidfScratch:
    def __init__(self, max_features=None, ngram_range=(1, 2)):
        # Keterangan: max_features=None menggunakan seluruh kosakata unik dari data latih
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.vocab = {}
        self.idf = None

    def _pecah_ngram(self, teks):
        kata_list = teks.split()
        tokens = []
        min_n, max_n = self.ngram_range
        for n in range(min_n, max_n + 1):
            for i in range(len(kata_list) - n + 1):
                tokens.append(" ".join(kata_list[i:i + n]))
        return tokens

    def fit_transform(self, daftar_dokumen):
        jumlah_dokumen = len(daftar_dokumen)
        frekuensi_dokumen = Counter()
        dokumen_tertoken = []

        for dok in daftar_dokumen:
            tokens = self._pecah_ngram(dok)
            dokumen_tertoken.append(tokens)
            for token_unik in set(tokens):
                frekuensi_dokumen[token_unik] += 1

        # Keterangan: Ambil seluruh fitur unik jika max_features=None, atau batasi sejumlah max_features
        if self.max_features is not None:
            fitur_terpilih = frekuensi_dokumen.most_common(self.max_features)
        else:
            fitur_terpilih = frekuensi_dokumen.items()

        self.vocab = {kata: idx for idx, (kata, _) in enumerate(fitur_terpilih)}
        ukuran_vocab = len(self.vocab)

        # Keterangan: Rumus IDF = ln((N + 1) / (df + 1)) + 1
        self.idf = np.zeros(ukuran_vocab, dtype=np.float64)
        for kata, idx in self.vocab.items():
            df = frekuensi_dokumen[kata]
            self.idf[idx] = np.log((jumlah_dokumen + 1) / (df + 1)) + 1.0

        return self._bangun_matriks(dokumen_tertoken)

    def transform(self, daftar_dokumen):
        dokumen_tertoken = [self._pecah_ngram(dok) for dok in daftar_dokumen]
        return self._bangun_matriks(dokumen_tertoken)

    def _bangun_matriks(self, dokumen_tertoken):
        jumlah_dokumen = len(dokumen_tertoken)
        ukuran_vocab = len(self.vocab)
        matriks = np.zeros((jumlah_dokumen, ukuran_vocab), dtype=np.float64)

        for baris_idx, tokens in enumerate(dokumen_tertoken):
            if not tokens:
                continue
            hitungan_kata = Counter(tokens)

            for kata, jumlah_muncul in hitungan_kata.items():
                if kata in self.vocab:
                    kolom_idx = self.vocab[kata]
                    tf = 1.0 + np.log(jumlah_muncul)
                    matriks[baris_idx, kolom_idx] = tf * self.idf[kolom_idx]

            panjang_vektor = np.linalg.norm(matriks[baris_idx])
            if panjang_vektor > 0:
                matriks[baris_idx] /= panjang_vektor

        return matriks

# ==============================================================================
# 2. JALANKAN EKSTRAKSI FITUR PADA DATA LATIH & DATA UJI
# ==============================================================================
if __name__ == "__main__":
    with open(file_input, mode="r", encoding="utf-8") as f:
        dataset = json.load(f)

    X_train_teks = [item["clean_text"] for item in dataset["train"]]
    y_train = np.array([item["label"] for item in dataset["train"]])

    X_test_teks = [item["clean_text"] for item in dataset["test"]]
    y_test = np.array([item["label"] for item in dataset["test"]])

    print("Menghitung matriks bobot TF-IDF...")
    tfidf = TfidfScratch(max_features=None, ngram_range=(1, 2))
    X_train_tfidf = tfidf.fit_transform(X_train_teks)
    X_test_tfidf = tfidf.transform(X_test_teks)

    with open(file_output, mode="wb") as f:
        pickle.dump({
            "tfidf": tfidf,
            "X_train": X_train_tfidf,
            "y_train": y_train,
            "X_test": X_test_tfidf,
            "y_test": y_test
        }, f)

    print("=== TAHAP 3 SELESAI: FEATURE EXTRACTION (FULL VOCAB) ===")
    print(f"Total Fitur Unik Terbentuk : {X_train_tfidf.shape[1]} fitur")
    print(f"Ukuran Matriks Data Latih  : {X_train_tfidf.shape}")
    print(f"Ukuran Matriks Data Uji    : {X_test_tfidf.shape}")
    print(f"Tersimpan di               : {file_output}")