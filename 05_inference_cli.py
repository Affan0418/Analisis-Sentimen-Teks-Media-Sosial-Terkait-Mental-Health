import pickle
from importlib import import_module
import numpy as np

bersihkan_teks = import_module("02_text_preprocessing").bersihkan_teks
TfidfScratch = import_module("03_feature_extraction").TfidfScratch
mod_bench = import_module("04_model_benchmarking")
LinearSVMScratch = mod_bench.LinearSVMScratch
LogisticRegressionScratch = mod_bench.LogisticRegressionScratch
ComplementNBScratch = mod_bench.ComplementNBScratch

with open("models/champion_model.pkl", mode="rb") as f:
    bundle = pickle.load(f)

tfidf = bundle["tfidf"]
model = bundle["model"]
label_map = bundle["label_map"]
idx_ke_kata = {idx: kata for kata, idx in tfidf.vocab.items()}

print("=== SIMULASI INFERENCE CHAMPION MODEL ===")
print(f"Algoritma Aktif : {bundle['nama_model']}")
print(f"Best Parameter  : {bundle['best_params']}")
if hasattr(model, "b"):
    print(f"Bias Dasar (b)  : {model.b:+.4f}")
print("-" * 55)

while True:
    kalimat = input("\nKetik kalimat curhatan (atau 'exit' untuk keluar): ")
    if kalimat.lower() == "exit":
        break

    teks_bersih = bersihkan_teks(kalimat)
    vektor = tfidf.transform([teks_bersih])
    hasil_kelas = int(model.predict(vektor)[0])
    probabilitas = model.predict_proba(vektor)[0]

    # Keterangan: Bongkar skor bobot masing-masing kata yang dikenali model
    indeks_aktif = np.where(vektor[0] > 0)[0]
    detail_kata = []
    for i in indeks_aktif:
        kata = idx_ke_kata[i]
        bobot = model.w[i] if hasattr(model, "w") else (model.weights[0][i] - model.weights[1][i])
        detail_kata.append(f"{kata} ({bobot:+.3f})")

    print(f"Teks Bersih      : {teks_bersih}")
    print(f"Bobot Kata (w)   : {', '.join(detail_kata) if detail_kata else 'Kata tidak ada di kamus!'}")
    print(f"Hasil Tebakan    : {label_map[hasil_kelas]}")
    print(f"Persentase       : Negatif = {probabilitas[0]*100:.2f}% | Positif = {probabilitas[1]*100:.2f}%")