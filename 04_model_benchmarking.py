import os
import time
import pickle
from importlib import import_module
import numpy as np

# Keterangan: Muat definisi class TfidfScratch agar file .pkl dari Tahap 3 terbaca lancar
TfidfScratch = import_module("03_feature_extraction").TfidfScratch

file_input = "models/03_tfidf_features.pkl"
file_model_terbaik = "models/champion_model.pkl"
file_laporan_teks = "models/benchmark_report.txt"

# ==============================================================================
# HELPER: PEMBOBOTAN KELAS SEIMBANG & STRATIFIED K-FOLD (ORIGINAL CODE)
# ==============================================================================
def hitung_bobot_sampel(y):
    # Keterangan: Memberi penalti lebih besar pada kelas minoritas agar model tidak berat sebelah
    n_samples = len(y)
    bobot = np.ones(n_samples, dtype=np.float64)
    for kelas in [0, 1]:
        jumlah_kelas = np.sum(y == kelas)
        if jumlah_kelas > 0:
            bobot[y == kelas] = n_samples / (2.0 * jumlah_kelas)
    return bobot


def buat_stratified_kfold(y, n_splits=5, seed=42):
    # Keterangan: Membagi indeks data latih menjadi K lipatan dengan rasio kelas Positif/Negatif tetap seimbang
    rng = np.random.default_rng(seed)
    idx_pos = np.where(y == 1)[0].copy()
    idx_neg = np.where(y == 0)[0].copy()

    rng.shuffle(idx_pos)
    rng.shuffle(idx_neg)

    folds_pos = np.array_split(idx_pos, n_splits)
    folds_neg = np.array_split(idx_neg, n_splits)

    semua_indeks = np.arange(len(y))
    folds = []
    for k in range(n_splits):
        val_idx = np.concatenate([folds_pos[k], folds_neg[k]])
        rng.shuffle(val_idx)
        train_idx = np.setdiff1d(semua_indeks, val_idx, assume_unique=True)
        rng.shuffle(train_idx)
        folds.append((train_idx, val_idx))

    return folds


# ==============================================================================
# ALGORITMA 1: LINEAR SVM (ORIGINAL CODE + ADAGRAD)
# ==============================================================================
class LinearSVMScratch:
    def __init__(self, C=10.0, lr=0.1, epochs=500):
        # Keterangan: C = kelonggaran margin, lr = ukuran langkah belajar, epochs = putaran latihan
        self.C = C
        self.lr = lr
        self.epochs = epochs
        self.w = None
        self.b = 0.0

    def fit(self, X, y):
        n_samples, n_features = X.shape
        y_svm = np.where(y == 1, 1.0, -1.0)
        bobot_sampel = hitung_bobot_sampel(y)

        self.w = np.zeros(n_features, dtype=np.float64)
        self.b = 0.0
        cache_w = np.zeros(n_features, dtype=np.float64)

        for _ in range(self.epochs):
            margins = y_svm * (X @ self.w + self.b)
            salah_margin = margins < 1.0

            y_tertimbang = bobot_sampel[salah_margin] * y_svm[salah_margin]
            dw = (self.w / (self.C * n_samples)) - (X[salah_margin].T @ y_tertimbang) / n_samples
            db = -np.sum(y_tertimbang) / n_samples

            cache_w += dw ** 2
            self.w -= (self.lr / (np.sqrt(cache_w) + 1e-8)) * dw
            self.b -= (self.lr * 0.02) * db

    def predict_proba(self, X):
        skor = np.clip(X @ self.w + self.b, -50, 50)
        prob_pos = 1.0 / (1.0 + np.exp(-skor))
        return np.column_stack((1.0 - prob_pos, prob_pos))

    def predict(self, X):
        return np.where((X @ self.w + self.b) >= 0, 1, 0)


# ==============================================================================
# ALGORITMA 2: LOGISTIC REGRESSION (ORIGINAL CODE + ADAGRAD)
# ==============================================================================
class LogisticRegressionScratch:
    def __init__(self, C=10.0, lr=0.2, epochs=500):
        self.C = C
        self.lr = lr
        self.epochs = epochs
        self.w = None
        self.b = 0.0

    def _sigmoid(self, z):
        return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))

    def fit(self, X, y):
        n_samples, n_features = X.shape
        bobot_sampel = hitung_bobot_sampel(y)

        self.w = np.zeros(n_features, dtype=np.float64)
        self.b = 0.0
        cache_w = np.zeros(n_features, dtype=np.float64)

        for _ in range(self.epochs):
            y_pred = self._sigmoid(X @ self.w + self.b)
            error_tertimbang = bobot_sampel * (y_pred - y)

            dw = (X.T @ error_tertimbang) / n_samples + (self.w / (self.C * n_samples))
            db = np.sum(error_tertimbang) / n_samples

            cache_w += dw ** 2
            self.w -= (self.lr / (np.sqrt(cache_w) + 1e-8)) * dw
            self.b -= (self.lr * 0.02) * db

    def predict_proba(self, X):
        prob_pos = self._sigmoid(X @ self.w + self.b)
        return np.column_stack((1.0 - prob_pos, prob_pos))

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# ==============================================================================
# ALGORITMA 3: COMPLEMENT NAIVE BAYES (ORIGINAL CODE)
# ==============================================================================
class ComplementNBScratch:
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.weights = None

    def fit(self, X, y):
        n_features = X.shape[1]
        self.weights = np.zeros((2, n_features), dtype=np.float64)

        for c in [0, 1]:
            X_komplemen = X[y != c]
            jumlah_fitur_komp = np.sum(X_komplemen, axis=0)
            total_komp = np.sum(jumlah_fitur_komp)

            log_prob = np.log((jumlah_fitur_komp + self.alpha) / (total_komp + self.alpha * n_features))
            self.weights[c] = log_prob / np.sum(np.abs(log_prob))

    def predict_proba(self, X):
        skor = -(X @ self.weights.T)
        exp_skor = np.exp(skor - np.max(skor, axis=1, keepdims=True))
        return exp_skor / np.sum(exp_skor, axis=1, keepdims=True)

    def predict(self, X):
        return np.argmax(-(X @ self.weights.T), axis=1)


# ==============================================================================
# FUNGSI INISIALISASI MODEL & EVALUASI METRIK LENGKAP
# ==============================================================================
def buat_model(nama_algo, prm):
    if nama_algo == "Linear SVM":
        return LinearSVMScratch(**prm)
    elif nama_algo == "Logistic Regression":
        return LogisticRegressionScratch(**prm)
    return ComplementNBScratch(**prm)


def evaluasi_lengkap(y_true, y_pred):
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    accuracy = ((tp + tn) / len(y_true)) * 100

    prec_pos = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec_pos = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_pos = (2 * prec_pos * rec_pos) / (prec_pos + rec_pos) if (prec_pos + rec_pos) > 0 else 0.0

    prec_neg = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    rec_neg = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1_neg = (2 * prec_neg * rec_neg) / (prec_neg + rec_neg) if (prec_neg + rec_neg) > 0 else 0.0

    return {
        "accuracy": accuracy,
        "precision": ((prec_pos + prec_neg) / 2) * 100,
        "recall": ((rec_pos + rec_neg) / 2) * 100,
        "f1_score": ((f1_pos + f1_neg) / 2) * 100,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn
    }


# ==============================================================================
# EKSEKUSI 5-FOLD CV TUNING & EVALUASI FINAL KE 'models/'
# ==============================================================================
if __name__ == "__main__":
    os.makedirs("models", exist_ok=True)

    with open(file_input, mode="rb") as f:
        data_fitur = pickle.load(f)

    tfidf = data_fitur["tfidf"]
    X_train = data_fitur["X_train"]
    y_train = data_fitur["y_train"]
    X_test = data_fitur["X_test"]
    y_test = data_fitur["y_test"]

    N_SPLITS = 5
    folds = buat_stratified_kfold(y_train, n_splits=N_SPLITS, seed=42)

    ruang_parameter = {
        "Linear SVM": [
            {"C": 5.0, "lr": 0.1, "epochs": 500},
            {"C": 10.0, "lr": 0.1, "epochs": 500},
            {"C": 25.0, "lr": 0.1, "epochs": 500},
            {"C": 50.0, "lr": 0.08, "epochs": 600},
        ],
        "Logistic Regression": [
            {"C": 5.0, "lr": 0.2, "epochs": 500},
            {"C": 10.0, "lr": 0.2, "epochs": 500},
            {"C": 25.0, "lr": 0.15, "epochs": 500},
            {"C": 50.0, "lr": 0.15, "epochs": 600},
        ],
        "Complement Naive Bayes": [
            {"alpha": 0.05},
            {"alpha": 0.1},
            {"alpha": 0.5},
            {"alpha": 1.0},
            {"alpha": 2.0},
        ]
    }

    log_teks = []
    log_teks.append("=" * 95)
    log_teks.append(f"LAPORAN BENCHMARK & {N_SPLITS}-FOLD STRATIFIED CROSS-VALIDATION (ORIGINAL CODE)")
    log_teks.append("=" * 95)

    ringkasan_algo = []
    juara_global = {
        "nama": "",
        "params": None,
        "cv_f1_mean": -1.0,
        "cv_f1_std": 0.0,
        "test_metrik": None,
        "model": None
    }

    # 1. Tahap Tuning menggunakan Stratified 5-Fold CV khusus pada X_train
    for nama_algo, daftar_params in ruang_parameter.items():
        header = f"\n>>> Menguji Algoritma (5-Fold CV pada Data Latih): {nama_algo}"
        print(header)
        log_teks.append(header)

        juara_lokal = {"params": None, "cv_f1_mean": -1.0, "cv_f1_std": 0.0, "cv_acc_mean": 0.0}

        for prm in daftar_params:
            mulai = time.time()
            skor_f1_folds = []
            skor_acc_folds = []

            for train_idx, val_idx in folds:
                model_fold = buat_model(nama_algo, prm)
                model_fold.fit(X_train[train_idx], y_train[train_idx])
                y_val_pred = model_fold.predict(X_train[val_idx])
                metrik_fold = evaluasi_lengkap(y_train[val_idx], y_val_pred)

                skor_f1_folds.append(metrik_fold["f1_score"])
                skor_acc_folds.append(metrik_fold["accuracy"])

            mean_f1 = float(np.mean(skor_f1_folds))
            std_f1 = float(np.std(skor_f1_folds))
            mean_acc = float(np.mean(skor_acc_folds))
            durasi = time.time() - mulai

            baris_hasil = (
                f"  - Params: {prm} | CV Akurasi: {mean_acc:.2f}% | "
                f"CV F1-Score: {mean_f1:.2f}% (±{std_f1:.2f}%) [{durasi:.2f}s]"
            )
            print(baris_hasil)
            log_teks.append(baris_hasil)

            if mean_f1 > juara_lokal["cv_f1_mean"]:
                juara_lokal = {
                    "params": prm,
                    "cv_f1_mean": mean_f1,
                    "cv_f1_std": std_f1,
                    "cv_acc_mean": mean_acc
                }

        # 2. Latih ulang best hyperparameter pada 100% X_train, lalu uji sekali pada X_test
        model_final_algo = buat_model(nama_algo, juara_lokal["params"])
        model_final_algo.fit(X_train, y_train)
        y_test_pred = model_final_algo.predict(X_test)
        metrik_test = evaluasi_lengkap(y_test, y_test_pred)

        ringkasan_algo.append((
            nama_algo,
            juara_lokal["params"],
            juara_lokal["cv_f1_mean"],
            juara_lokal["cv_f1_std"],
            metrik_test
        ))

        # Pemilihan Champion Model murni berdasarkan skor validasi (CV F1-Score), bukan mengintip X_test
        if juara_lokal["cv_f1_mean"] > juara_global["cv_f1_mean"]:
            juara_global = {
                "nama": nama_algo,
                "params": juara_lokal["params"],
                "cv_f1_mean": juara_lokal["cv_f1_mean"],
                "cv_f1_std": juara_lokal["cv_f1_std"],
                "test_metrik": metrik_test,
                "model": model_final_algo
            }

    # 3. Susun tabel perbandingan 3 algoritma (CV vs Held-Out Test Set)
    log_teks.append("\n" + "=" * 95)
    log_teks.append(
        f"{'ALGORITMA':<23} | {'BEST PARAMETER':<31} | {'CV F1 (MEAN±STD)':<17} | {'TEST ACC':<8} | {'TEST F1'}"
    )
    log_teks.append("-" * 95)
    for nama, prm, cv_mean, cv_std, m_test in ringkasan_algo:
        cv_str = f"{cv_mean:>5.2f}% (±{cv_std:.2f})"
        log_teks.append(
            f"{nama:<23} | {str(prm):<31} | {cv_str:<17} | {m_test['accuracy']:>6.2f}% | {m_test['f1_score']:>6.2f}%"
        )

    # 4. Tulis metrik lengkap & Confusion Matrix model juara pada X_test
    mg = juara_global["test_metrik"]
    log_teks.append("\n" + "=" * 95)
    log_teks.append(f"CHAMPION MODEL          : {juara_global['nama']} (Dipilih via {N_SPLITS}-Fold CV)")
    log_teks.append(f"BEST PARAMETER          : {juara_global['params']}")
    log_teks.append(f"CV F1-SCORE (5-FOLD)    : {juara_global['cv_f1_mean']:.2f}% (±{juara_global['cv_f1_std']:.2f}%)")
    log_teks.append(f"TEST ACCURACY (UNSEEN)  : {mg['accuracy']:.2f}%")
    log_teks.append(f"TEST PRECISION (MACRO)  : {mg['precision']:.2f}%")
    log_teks.append(f"TEST RECALL (MACRO)     : {mg['recall']:.2f}%")
    log_teks.append(f"TEST F1-SCORE (MACRO)   : {mg['f1_score']:.2f}%")
    log_teks.append("-" * 95)
    log_teks.append("CONFUSION MATRIX PADA DATA UJI MURNI (20% HELD-OUT TEST SET):")
    log_teks.append(f"  - True Positif  (Asli Positif, Tebak Positif) : {mg['tp']} data")
    log_teks.append(f"  - True Negatif  (Asli Negatif, Tebak Negatif) : {mg['tn']} data")
    log_teks.append(f"  - False Positif (Asli Negatif, Tebak Positif) : {mg['fp']} data")
    log_teks.append(f"  - False Negatif (Asli Positif, Tebak Negatif) : {mg['fn']} data")

    # 5. Ambil 10 kata kunci dengan bobot tertinggi untuk Positif dan Negatif
    idx_ke_kata = {idx: kata for kata, idx in tfidf.vocab.items()}
    model_menang = juara_global["model"]
    if hasattr(model_menang, "w"):
        bobot_kata = model_menang.w
    else:
        bobot_kata = model_menang.weights[0] - model_menang.weights[1]

    top_pos_idx = np.argsort(bobot_kata)[-10:][::-1]
    top_neg_idx = np.argsort(bobot_kata)[:10]

    log_teks.append("-" * 95)
    log_teks.append("10 KATA/FRASA PALING BERPENGARUH KE SENTIMEN POSITIF:")
    log_teks.append("  " + ", ".join([f"{idx_ke_kata[i]} ({bobot_kata[i]:+.2f})" for i in top_pos_idx]))
    log_teks.append("10 KATA/FRASA PALING BERPENGARUH KE SENTIMEN NEGATIF:")
    log_teks.append("  " + ", ".join([f"{idx_ke_kata[i]} ({bobot_kata[i]:+.2f})" for i in top_neg_idx]))
    log_teks.append("=" * 95)

    laporan_final = "\n".join(log_teks)
    print(laporan_final)

    with open(file_laporan_teks, mode="w", encoding="utf-8") as f:
        f.write(laporan_final)

    with open(file_model_terbaik, mode="wb") as f:
        pickle.dump({
            "nama_model": juara_global["nama"],
            "best_params": juara_global["params"],
            "tfidf": tfidf,
            "model": model_menang,
            "label_map": {0: "Negatif", 1: "Positif"}
        }, f)

    print(f"\n[SUKSES] Laporan benchmark tersimpan di : {file_laporan_teks}")
    print(f"[SUKSES] Champion model siap APK di      : {file_model_terbaik}")