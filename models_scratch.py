import os
import re
import csv
import time
import pickle
from collections import Counter
import numpy as np

os.makedirs("models", exist_ok=True)


# =========================================================
# 1. PREPROCESSING TEKS (PURE PYTHON)
# =========================================================
KAMUS_SLANG = {
    "gw": "saya", "gue": "saya", "w": "saya", "aku": "saya",
    "bgt": "banget", "udh": "sudah", "sdh": "sudah",
    "gak": "tidak", "ga": "tidak", "nggak": "tidak", "kaga": "tidak",
    "pengen": "ingin", "capek": "lelah", "yg": "yang", "dgn": "dengan"
}

STOPWORDS = {
    "dan", "di", "ke", "dari", "yang", "ini", "itu", "untuk", "pada",
    "dengan", "adalah", "atau", "juga", "sudah", "saja", "karena", "ada"
}

def preprocess_text(teks):
    teks = re.sub(r'http\S+|www\S+|@\w+|#\w+', '', str(teks))
    teks = re.sub(r'[^a-zA-Z\s]', ' ', teks).lower()
    kata_bersih = []
    for k in teks.split():
        k = KAMUS_SLANG.get(k, k)
        if k not in STOPWORDS and len(k) > 1:
            kata_bersih.append(k)
    return " ".join(kata_bersih)


# =========================================================
# 2. EKSTRAKSI FITUR TF-IDF (ORIGINAL CODE)
# =========================================================
class TfidfScratch:
    def __init__(self, max_features=2000, ngram_range=(1, 2)):
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.vocab = {}
        self.idf = None

    def _get_tokens(self, text):
        words = text.split()
        tokens = []
        min_n, max_n = self.ngram_range
        for n in range(min_n, max_n + 1):
            for i in range(len(words) - n + 1):
                tokens.append(" ".join(words[i:i + n]))
        return tokens

    def fit_transform(self, corpus):
        n_docs = len(corpus)
        doc_freq = Counter()
        tokenized_docs = []

        for doc in corpus:
            tokens = self._get_tokens(doc)
            tokenized_docs.append(tokens)
            for token in set(tokens):
                doc_freq[token] += 1

        # Ambil fitur paling sering muncul sesuai max_features
        most_common = doc_freq.most_common(self.max_features)
        self.vocab = {word: idx for idx, (word, _) in enumerate(most_common)}
        vocab_size = len(self.vocab)

        # Hitung IDF: log((N + 1) / (df + 1)) + 1
        self.idf = np.zeros(vocab_size, dtype=np.float64)
        for word, idx in self.vocab.items():
            self.idf[idx] = np.log((n_docs + 1) / (doc_freq[word] + 1)) + 1.0

        return self._build_matrix(tokenized_docs)

    def transform(self, corpus):
        tokenized_docs = [self._get_tokens(doc) for doc in corpus]
        return self._build_matrix(tokenized_docs)

    def _build_matrix(self, tokenized_docs):
        n_docs = len(tokenized_docs)
        vocab_size = len(self.vocab)
        matrix = np.zeros((n_docs, vocab_size), dtype=np.float64)

        for row_idx, tokens in enumerate(tokenized_docs):
            if not tokens:
                continue
            counts = Counter(tokens)
            total_tokens = len(tokens)
            for word, count in counts.items():
                if word in self.vocab:
                    col_idx = self.vocab[word]
                    tf = count / total_tokens
                    matrix[row_idx, col_idx] = tf * self.idf[col_idx]

            # Normalisasi L2 per baris dokumen
            norm = np.linalg.norm(matrix[row_idx])
            if norm > 0:
                matrix[row_idx] /= norm

        return matrix


# =========================================================
# 3. ALGORITMA 1: LINEAR SVM (ORIGINAL CODE)
# =========================================================
class LinearSVMScratch:
    def __init__(self, C=1.0, lr=0.05, epochs=400):
        self.C = C
        self.lr = lr
        self.epochs = epochs
        self.w = None
        self.b = 0.0

    def fit(self, X, y):
        n_samples, n_features = X.shape
        # Konversi label 0/1 menjadi -1/+1 untuk rumus margin SVM
        y_svm = np.where(y == 1, 1.0, -1.0)
        self.w = np.zeros(n_features, dtype=np.float64)
        self.b = 0.0

        for _ in range(self.epochs):
            margins = y_svm * (X @ self.w + self.b)
            misclassified = margins < 1.0

            # Sub-gradient Hinge Loss + Regularisasi L2
            dw = self.w - self.C * (X[misclassified].T @ y_svm[misclassified]) / n_samples
            db = -self.C * np.sum(y_svm[misclassified]) / n_samples

            self.w -= self.lr * dw
            self.b -= self.lr * db

    def predict_proba(self, X):
        scores = np.clip(X @ self.w + self.b, -50, 50)
        prob_pos = 1.0 / (1.0 + np.exp(-scores))
        prob_neg = 1.0 - prob_pos
        return np.column_stack((prob_neg, prob_pos))

    def predict(self, X):
        scores = X @ self.w + self.b
        return np.where(scores >= 0, 1, 0)


# =========================================================
# 4. ALGORITMA 2: LOGISTIC REGRESSION (ORIGINAL CODE)
# =========================================================
class LogisticRegressionScratch:
    def __init__(self, C=1.0, lr=0.5, epochs=500):
        self.C = C
        self.lr = lr
        self.epochs = epochs
        self.w = None
        self.b = 0.0

    def _sigmoid(self, z):
        z = np.clip(z, -50, 50)
        return 1.0 / (1.0 + np.exp(-z))

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.w = np.zeros(n_features, dtype=np.float64)
        self.b = 0.0

        for _ in range(self.epochs):
            linear_out = X @ self.w + self.b
            y_pred = self._sigmoid(linear_out)

            # Gradien Binary Cross-Entropy + Regularisasi L2 (1/C)
            error = y_pred - y
            dw = (X.T @ error) / n_samples + (self.w / (self.C * n_samples))
            db = np.sum(error) / n_samples

            self.w -= self.lr * dw
            self.b -= self.lr * db

    def predict_proba(self, X):
        prob_pos = self._sigmoid(X @ self.w + self.b)
        prob_neg = 1.0 - prob_pos
        return np.column_stack((prob_neg, prob_pos))

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# =========================================================
# 5. ALGORITMA 3: COMPLEMENT NAIVE BAYES (ORIGINAL CODE)
# =========================================================
class ComplementNBScratch:
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.weights = None

    def fit(self, X, y):
        n_features = X.shape[1]
        classes = [0, 1]
        self.weights = np.zeros((2, n_features), dtype=np.float64)

        for c in classes:
            # Ambil data dari kelas KOMPLEMEN (lawan dari kelas c)
            X_comp = X[y != c]
            feature_count_comp = np.sum(X_comp, axis=0)
            total_count_comp = np.sum(feature_count_comp)

            # Hitung log probabilitas komplemen dengan Laplace Smoothing
            log_prob = np.log((feature_count_comp + self.alpha) / (total_count_comp + self.alpha * n_features))
            # Normalisasi bobot L1
            self.weights[c] = log_prob / np.sum(np.abs(log_prob))

    def predict_proba(self, X):
        # Semakin kecil kemiripan dengan kelas lawan, semakin tinggi skor kelas c
        scores = -(X @ self.weights.T)
        # Softmax untuk mengubah skor menjadi persentase probabilitas
        exp_scores = np.exp(scores - np.max(scores, axis=1, keepdims=True))
        return exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

    def predict(self, X):
        scores = -(X @ self.weights.T)
        return np.argmax(scores, axis=1)


# =========================================================
# 6. FUNGSI EVALUASI & SPLIT DATA MANUAL (ORIGINAL CODE)
# =========================================================
def train_test_split_scratch(X_text, y, test_size=0.2, seed=42):
    np.random.seed(seed)
    indices = np.arange(len(X_text))
    np.random.shuffle(indices)
    split_idx = int(len(X_text) * (1 - test_size))
    train_idx, test_idx = indices[:split_idx], indices[split_idx:]
    return (
        [X_text[i] for i in train_idx],
        [X_text[i] for i in test_idx],
        y[train_idx],
        y[test_idx]
    )

def hitung_metrik(y_true, y_pred):
    accuracy = np.mean(y_true == y_pred) * 100
    f1_per_kelas = []
    for c in [0, 1]:
        tp = np.sum((y_true == c) & (y_pred == c))
        fp = np.sum((y_true != c) & (y_pred == c))
        fn = np.sum((y_true == c) & (y_pred != c))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        f1_per_kelas.append(f1)
    macro_f1 = np.mean(f1_per_kelas) * 100
    return accuracy, macro_f1


# =========================================================
# 7. EKSEKUSI UTAMA & TUNING BEST PARAMETER
# =========================================================
if __name__ == "__main__":
    # Load dataset (prioritaskan dataset_bersih.csv jika sudah ada)
    clean_file = "dataset/dataset_bersih.csv"
    raw_file = "dataset/Mental Health Sentiment Analysis Dataset.csv"

    texts, labels = [], []
    if os.path.exists(clean_file):
        print("Memuat dataset dari dataset_bersih.csv...")
        with open(clean_file, mode="r", encoding="utf-8", errors="ignore") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row.get("clean_text") and row.get("Sentimen"):
                    texts.append(row["clean_text"].strip())
                    labels.append(1 if row["Sentimen"].strip().lower() == "positif" else 0)
    else:
        print("Memuat dan membersihkan dataset mentah...")
        with open(raw_file, mode="r", encoding="latin1") as f:
            sample = f.read(1024)
            f.seek(0)
            delimiter = ";" if sample.count(";") > sample.count(",") else ","
            reader = csv.DictReader(f, delimiter=delimiter)
            for row in reader:
                if row.get("Text") and row.get("Sentimen"):
                    texts.append(preprocess_text(row["Text"]))
                    labels.append(1 if row["Sentimen"].strip().lower() == "positif" else 0)

    y_all = np.array(labels)
    print(f"Total data: {len(texts)} | Positif (1): {np.sum(y_all == 1)} | Negatif (0): {np.sum(y_all == 0)}")

    # Split data 80% Train, 20% Test
    X_train_raw, X_test_raw, y_train, y_test = train_test_split_scratch(texts, y_all, test_size=0.2)

    # Ekstraksi TF-IDF Original Code
    print("Menghitung matriks TF-IDF original code...")
    tfidf = TfidfScratch(max_features=2500, ngram_range=(1, 2))
    X_train = tfidf.fit_transform(X_train_raw)
    X_test = tfidf.transform(X_test_raw)

    # Daftar Parameter yang Diuji untuk Masing-Masing Algoritma
    grid_eksperimen = {
        "Linear SVM (Original)": [
            {"C": 0.5, "lr": 0.05, "epochs": 400},
            {"C": 1.0, "lr": 0.05, "epochs": 400},
            {"C": 2.0, "lr": 0.05, "epochs": 500},
            {"C": 5.0, "lr": 0.02, "epochs": 500},
        ],
        "Logistic Regression (Original)": [
            {"C": 0.5, "lr": 0.5, "epochs": 500},
            {"C": 1.0, "lr": 0.5, "epochs": 500},
            {"C": 5.0, "lr": 0.8, "epochs": 600},
            {"C": 10.0, "lr": 1.0, "epochs": 600},
        ],
        "Complement Naive Bayes (Original)": [
            {"alpha": 0.05},
            {"alpha": 0.1},
            {"alpha": 0.5},
            {"alpha": 1.0},
            {"alpha": 2.0},
        ]
    }

    ringkasan_pemenang = []
    juara_global = {"nama": "", "params": None, "f1": 0.0, "acc": 0.0, "model": None}

    print("\n" + "=" * 75)
    print("HYPERPARAMETER TUNING 3 MODEL ORIGINAL CODE (TANPA SCIKIT-LEARN)")
    print("=" * 75)

    for nama_algo, daftar_params in grid_eksperimen.items():
        print(f"\n>>> Menguji Algoritma: {nama_algo}")
        best_local = {"params": None, "f1": -1.0, "acc": 0.0, "model": None}

        for params in daftar_params:
            mulai = time.time()
            if "SVM" in nama_algo:
                model = LinearSVMScratch(**params)
            elif "Logistic" in nama_algo:
                model = LogisticRegressionScratch(**params)
            else:
                model = ComplementNBScratch(**params)

            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            acc, f1 = hitung_metrik(y_test, y_pred)
            durasi = time.time() - mulai

            print(f"    Params: {params}  -->  Akurasi: {acc:.2f}% | F1-Score: {f1:.2f}% ({durasi:.2f}s)")

            if f1 > best_local["f1"]:
                best_local = {"params": params, "f1": f1, "acc": acc, "model": model}

        print(f"  * BEST {nama_algo}: {best_local['params']} (F1-Score: {best_local['f1']:.2f}%)")
        ringkasan_pemenang.append((nama_algo, best_local["params"], best_local["acc"], best_local["f1"]))

        if best_local["f1"] > juara_global["f1"]:
            juara_global = {
                "nama": nama_algo,
                "params": best_local["params"],
                "f1": best_local["f1"],
                "acc": best_local["acc"],
                "model": best_local["model"]
            }

    # Tampilkan Tabel Perbandingan Akhir
    print("\n" + "=" * 85)
    print(f"{'ALGORITMA (ORIGINAL CODE)':<34} | {'BEST PARAMETER':<30} | {'AKURASI':<8} | {'F1-SCORE'}")
    print("-" * 85)
    for nama, prm, acc, f1 in ringkasan_pemenang:
        print(f"{nama:<34} | {str(prm):<30} | {acc:>6.2f}% | {f1:>6.2f}%")

    print("=" * 85)
    print(f"PEMENANG TERBAIK : {juara_global['nama']}")
    print(f"BEST PARAMETER   : {juara_global['params']}")
    print(f"SKOR EVALUASI    : Akurasi {juara_global['acc']:.2f}% | F1-Score {juara_global['f1']:.2f}%")
    print("=" * 85)

    # Simpan objek TF-IDF dan model pemenang memakai modul bawaan 'pickle'
    with open("models/original_model_bundle.pkl", "wb") as f:
        pickle.dump({
            "nama_model": juara_global["nama"],
            "best_params": juara_global["params"],
            "tfidf": tfidf,
            "model": juara_global["model"],
            "label_map": {0: "Negatif", 1: "Positif"}
        }, f)
    print("\nModel original code terbaik tersimpan di 'models/original_model_bundle.pkl'!")