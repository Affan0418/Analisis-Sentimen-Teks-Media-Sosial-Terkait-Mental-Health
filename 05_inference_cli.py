import pickle
from importlib import import_module
from pathlib import Path
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "champion_model.pkl"

bersihkan_teks = import_module("02_text_preprocessing").bersihkan_teks
TfidfScratch = import_module("03_feature_extraction").TfidfScratch
mod_bench = import_module("04_model_benchmarking")


class ModelUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if name == "TfidfScratch":
            return TfidfScratch
        if hasattr(mod_bench, name):
            return getattr(mod_bench, name)
        return super().find_class(module, name)


with open(MODEL_PATH, mode="rb") as f:
    bundle = ModelUnpickler(f).load()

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
    kalimat = input("\nKetik kalimat curhatan (atau 'exit' untuk keluar): ").strip()
    if kalimat.lower() == "exit":
        break
    if not kalimat:
        print("Input tidak boleh kosong.")
        continue

    teks_bersih = bersihkan_teks(kalimat)
    vektor = tfidf.transform([teks_bersih])
    indeks_aktif = np.where(vektor[0] > 0)[0]

    print(f"Teks Bersih      : {teks_bersih or '(kosong setelah filtering)'}")

    if len(indeks_aktif) == 0:
        print("Kontribusi Kata  : Kata tidak ada di kamus model (OOV)")
        print("Hasil Tebakan    : Netral / Tidak Terdeteksi")
        print("Persentase       : Negatif = 50.00% | Positif = 50.00%")
        continue

    probabilitas = model.predict_proba(vektor)[0]
    prob_neg = round(float(probabilitas[0]) * 100, 2)
    prob_pos = round(float(probabilitas[1]) * 100, 2)

    if abs(prob_pos - prob_neg) < 1.0:
        sentimen = "Netral"
        prob_neg, prob_pos = 50.0, 50.0
    else:
        hasil_kelas = 1 if probabilitas[1] >= 0.5 else 0
        sentimen = label_map[hasil_kelas]

    bobot_model = model.w if hasattr(model, "w") else (model.weights[0] - model.weights[1])
    detail_kata = []
    for i in indeks_aktif:
        skor = float(vektor[0][i] * bobot_model[i])
        detail_kata.append((abs(skor), f"{idx_ke_kata[i]} ({skor:+.4f})"))

    detail_kata.sort(key=lambda x: x[0], reverse=True)

    print(f"Kontribusi Kata  : {', '.join([item[1] for item in detail_kata])}")
    print(f"Hasil Tebakan    : {sentimen}")
    print(f"Persentase       : Negatif = {prob_neg:.2f}% | Positif = {prob_pos:.2f}%")