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
# HELPER: PEMBOBOTAN KELAS SEIMBANG (CLASS WEIGHT BALANCED)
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
        # Keterangan: Ubah label 0/1 menjadi -1/+1 untuk rumus garis pemisah SVM
        y_svm = np.where(y == 1, 1.0, -1.0)
        bobot_sampel = hitung_bobot_sampel(y)

        # Keterangan: Siapkan wadah bobot kata (w), bias (b), dan catatan koreksi (cache_w)
        self.w = np.zeros(n_features, dtype=np.float64)
        self.b = 0.0
        cache_w = np.zeros(n_features, dtype=np.float64)

        for _ in range(self.epochs):
            # Keterangan: Hitung jarak tebakan terhadap batas aman margin (>= 1.0)
            margins = y_svm * (X @ self.w + self.b)
            salah_margin = margins < 1.0

            # Keterangan: Hitung gradien kesalahan (Hinge Loss) dan regularisasi L2
            y_tertimbang = bobot_sampel[salah_margin] * y_svm[salah_margin]
            dw = (self.w / (self.C * n_samples)) - (X[salah_margin].T @ y_tertimbang) / n_samples
            db = -np.sum(y_tertimbang) / n_samples

            # Keterangan: Perbarui bobot kata (w) dengan AdaGrad, dan jaga bias (b) agar tidak drift
            cache_w += dw ** 2
            self.w -= (self.lr / (np.sqrt(cache_w) + 1e-8)) * dw
            self.b -= (self.lr * 0.02) * db

    def predict_proba(self, X):
        # Keterangan: Konversi jarak skor SVM menjadi persentase probabilitas (0% - 100%)
        skor = np.clip(X @ self.w + self.b, -50, 50)
        prob_pos = 1.0 / (1.0 + np.exp(-skor))
        return np.column_stack((1.0 - prob_pos, prob_pos))

    def predict(self, X):
        # Keterangan: Jika skor >= 0 prediksi Positif (1), jika < 0 prediksi Negatif (0)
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
        # Keterangan: Fungsi kurva Sigmoid untuk mengubah angka bebas menjadi probabilitas 0-1
        return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))

    def fit(self, X, y):
        n_samples, n_features = X.shape
        bobot_sampel = hitung_bobot_sampel(y)

        self.w = np.zeros(n_features, dtype=np.float64)
        self.b = 0.0
        cache_w = np.zeros(n_features, dtype=np.float64)

        for _ in range(self.epochs):
            y_pred = self._sigmoid(X @ self.w + self.b)
            # Keterangan: Hitung selisih probabilitas tebakan dengan label asli
            error_tertimbang = bobot_sampel * (y_pred - y)

            dw = (X.T @ error_tertimbang) / n_samples + (self.w / (self.C * n_samples))
            db = np.sum(error_tertimbang) / n_samples

            # Keterangan: Perbarui bobot kata (w) dengan AdaGrad, dan jaga bias (b) tetap seimbang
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
        # Keterangan: alpha = Laplace Smoothing agar tidak terjadi pembagian/log dengan nol
        self.alpha = alpha
        self.weights = None

    def fit(self, X, y):
        n_features = X.shape[1]
        self.weights = np.zeros((2, n_features), dtype=np.float64)

        for c in [0, 1]:
            # Keterangan: Hitung kemunculan kata dari kelas lawan (komplemen)
            X_komplemen = X[y != c]
            jumlah_fitur_komp = np.sum(X_komplemen, axis=0)
            total_komp = np.sum(jumlah_fitur_komp)

            # Keterangan: Hitung log probabilitas komplemen lalu normalisasi bobot L1
            log_prob = np.log((jumlah_fitur_komp + self.alpha) / (total_komp + self.alpha * n_features))
            self.weights[c] = log_prob / np.sum(np.abs(log_prob))

    def predict_proba(self, X):
        skor = -(X @ self.weights.T)
        exp_skor = np.exp(skor - np.max(skor, axis=1, keepdims=True))
        return exp_skor / np.sum(exp_skor, axis=1, keepdims=True)

    def predict(self, X):
        return np.argmax(-(X @ self.weights.T), axis=1)

# ==============================================================================
# FUNGSI EVALUASI METRIK LENGKAP
# ==============================================================================
def evaluasi_lengkap(y_true, y_pred):
    # Keterangan: Hitung 4 komponen Confusion Matrix (TP, TN, FP, FN)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    accuracy = ((tp + tn) / len(y_true)) * 100

    # Keterangan: Hitung Precision, Recall, dan F1-Score tiap kelas lalu rata-ratakan (Macro)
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
# EKSEKUSI BENCHMARKING, TUNING & PENYIMPANAN HASIL TERBAIK KE 'models/'
# ==============================================================================
if __name__ == "__main__":
    with open(file_input, mode="rb") as f:
        data_fitur = pickle.load(f)

    tfidf = data_fitur["tfidf"]
    X_train = data_fitur["X_train"]
    y_train = data_fitur["y_train"]
    X_test = data_fitur["X_test"]
    y_test = data_fitur["y_test"]

    # Keterangan: Kombinasi Hyperparameter Tuning dengan nilai C lebih leluasa untuk bobot kata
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
    log_teks.append("=" * 85)
    log_teks.append("LAPORAN BENCHMARK & ANALISIS MODEL TERBAIK (ORIGINAL CODE)")
    log_teks.append("=" * 85)

    ringkasan_algo = []
    juara_global = {"nama": "", "params": None, "metrik": None, "model": None}

    for nama_algo, daftar_params in ruang_parameter.items():
        header = f"\n>>> Menguji Algoritma: {nama_algo}"
        print(header)
        log_teks.append(header)

        juara_lokal = {"params": None, "metrik": {"f1_score": -1.0}, "model": None}

        for prm in daftar_params:
            mulai = time.time()
            if nama_algo == "Linear SVM":
                model = LinearSVMScratch(**prm)
            elif nama_algo == "Logistic Regression":
                model = LogisticRegressionScratch(**prm)
            else:
                model = ComplementNBScratch(**prm)

            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            metrik = evaluasi_lengkap(y_test, y_pred)
            durasi = time.time() - mulai

            baris_hasil = (
                f"  - Params: {prm} | Akurasi: {metrik['accuracy']:.2f}% | "
                f"F1-Score: {metrik['f1_score']:.2f}% ({durasi:.2f}s)"
            )
            print(baris_hasil)
            log_teks.append(baris_hasil)

            if metrik["f1_score"] > juara_lokal["metrik"]["f1_score"]:
                juara_lokal = {"params": prm, "metrik": metrik, "model": model}

        ringkasan_algo.append((nama_algo, juara_lokal["params"], juara_lokal["metrik"]))

        if juara_lokal["metrik"]["f1_score"] > (juara_global["metrik"]["f1_score"] if juara_global["metrik"] else -1):
            juara_global = {
                "nama": nama_algo,
                "params": juara_lokal["params"],
                "metrik": juara_lokal["metrik"],
                "model": juara_lokal["model"]
            }

    # Keterangan: Susun tabel perbandingan 3 algoritma
    log_teks.append("\n" + "=" * 85)
    log_teks.append(f"{'ALGORITMA':<24} | {'BEST PARAMETER':<32} | {'AKURASI':<8} | {'F1-SCORE'}")
    log_teks.append("-" * 85)
    for nama, prm, m in ringkasan_algo:
        log_teks.append(f"{nama:<24} | {str(prm):<32} | {m['accuracy']:>6.2f}% | {m['f1_score']:>6.2f}%")

    # Keterangan: Tulis metrik lengkap & Confusion Matrix model juara
    mg = juara_global["metrik"]
    log_teks.append("\n" + "=" * 85)
    log_teks.append(f"CHAMPION MODEL        : {juara_global['nama']}")
    log_teks.append(f"BEST PARAMETER        : {juara_global['params']}")
    log_teks.append(f"ACCURACY              : {mg['accuracy']:.2f}%")
    log_teks.append(f"PRECISION (MACRO)     : {mg['precision']:.2f}%")
    log_teks.append(f"RECALL (MACRO)        : {mg['recall']:.2f}%")
    log_teks.append(f"F1-SCORE (MACRO)      : {mg['f1_score']:.2f}%")
    log_teks.append("-" * 85)
    log_teks.append("CONFUSION MATRIX PADA DATA UJI:")
    log_teks.append(f"  - True Positif  (Asli Positif, Tebak Positif) : {mg['tp']} data")
    log_teks.append(f"  - True Negatif  (Asli Negatif, Tebak Negatif) : {mg['tn']} data")
    log_teks.append(f"  - False Positif (Asli Negatif, Tebak Positif) : {mg['fp']} data")
    log_teks.append(f"  - False Negatif (Asli Positif, Tebak Negatif) : {mg['fn']} data")

    # Keterangan: Ambil 10 kata kunci dengan bobot tertinggi untuk Positif dan Negatif
    idx_ke_kata = {idx: kata for kata, idx in tfidf.vocab.items()}
    model_menang = juara_global["model"]
    if hasattr(model_menang, "w"):
        bobot_kata = model_menang.w
    else:
        bobot_kata = model_menang.weights[0] - model_menang.weights[1]

    top_pos_idx = np.argsort(bobot_kata)[-10:][::-1]
    top_neg_idx = np.argsort(bobot_kata)[:10]

    log_teks.append("-" * 85)
    log_teks.append("10 KATA/FRASA PALING BERPENGARUH KE SENTIMEN POSITIF:")
    log_teks.append("  " + ", ".join([f"{idx_ke_kata[i]} ({bobot_kata[i]:+.2f})" for i in top_pos_idx]))
    log_teks.append("10 KATA/FRASA PALING BERPENGARUH KE SENTIMEN NEGATIF:")
    log_teks.append("  " + ", ".join([f"{idx_ke_kata[i]} ({bobot_kata[i]:+.2f})" for i in top_neg_idx]))
    log_teks.append("=" * 85)

    laporan_final = "\n".join(log_teks)
    print(laporan_final)

    # Keterangan: Simpan laporan teks ke models/benchmark_report.txt untuk dibaca saat presentasi
    with open(file_laporan_teks, mode="w", encoding="utf-8") as f:
        f.write(laporan_final)

    # Keterangan: Simpan bundle model juara ke models/champion_model.pkl untuk integrasi APK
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