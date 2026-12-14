import inspect
import pickle
from importlib import import_module
from pathlib import Path
import numpy as np
from flask import Flask, jsonify, request
from flask_cors import CORS

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "champion_model.pkl"

# Muat modul pipeline from-scratch yang sudah ada
mod_prep = import_module("02_text_preprocessing")
mod_tfidf = import_module("03_feature_extraction")
mod_bench = import_module("04_model_benchmarking")


class ModelUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if name == "TfidfScratch":
            return mod_tfidf.TfidfScratch
        if hasattr(mod_bench, name):
            return getattr(mod_bench, name)
        return super().find_class(module, name)


def cari_fungsi_preprocessing():
    kandidat = [
        "bersihkan_teks",
        "preprocess_text",
        "preprocessing_teks",
        "clean_text",
        "preprocess",
    ]
    for nama in kandidat:
        fn = getattr(mod_prep, nama, None)
        if callable(fn):
            return fn

    for nama, obj in inspect.getmembers(mod_prep, inspect.isfunction):
        if obj.__module__ == mod_prep.__name__:
            sig = inspect.signature(obj)
            if len(sig.parameters) == 1:
                return obj

    raise AttributeError("Fungsi preprocessing tidak ditemukan di 02_text_preprocessing.py")


preprocess_fn = cari_fungsi_preprocessing()

with open(MODEL_PATH, "rb") as f:
    bundle = ModelUnpickler(f).load()

tfidf = bundle["tfidf"]
model = bundle["model"]
nama_model = bundle.get("nama_model", "Logistic Regression")
label_map = bundle.get("label_map", {0: "Negatif", 1: "Positif"})
idx_ke_kata = {idx: kata for kata, idx in tfidf.vocab.items()}

app = Flask(__name__)
CORS(app)


@app.route("/", methods=["GET"])
def health_check():
    return jsonify({
        "status": "online",
        "model": nama_model,
        "vocab_size": len(tfidf.vocab),
    })


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    teks_asli = str(data.get("text", "")).strip()

    if not teks_asli:
        return jsonify({"error": "Teks curhatan tidak boleh kosong."}), 400

    # 1. Preprocessing
    teks_bersih = preprocess_fn(teks_asli)
    nilai_bias = round(float(getattr(model, "b", 0.0)), 4)

    if not str(teks_bersih).strip():
        return jsonify({
            "model_used": nama_model,
            "sentiment": "Netral / Tidak Terdeteksi",
            "label": -1,
            "confidence": 50.0,
            "prob_positif": 50.0,
            "prob_negatif": 50.0,
            "cleaned_text": "",
            "bias": nilai_bias,
            "top_words": [],
        })

    # 2. Ekstraksi fitur TF-IDF & White-Box Audit
    X_vec = tfidf.transform([teks_bersih])
    vektor_baris = X_vec[0]
    indeks_aktif = np.where(vektor_baris > 0)[0]

    # Jika tidak ada satu pun kata yang dikenali oleh vocabulary model
    if len(indeks_aktif) == 0:
        return jsonify({
            "model_used": nama_model,
            "sentiment": "Netral / Tidak Terdeteksi",
            "label": -1,
            "confidence": 50.0,
            "prob_positif": 50.0,
            "prob_negatif": 50.0,
            "cleaned_text": teks_bersih,
            "bias": nilai_bias,
            "top_words": [],
        })

    proba = model.predict_proba(X_vec)[0]
    prob_neg = round(float(proba[0]) * 100, 2)
    prob_pos = round(float(proba[1]) * 100, 2)

    pred_label = 1 if proba[1] >= 0.5 else 0
    sentimen = label_map[pred_label]
    confidence = prob_pos if pred_label == 1 else prob_neg

    bobot_model = model.w if hasattr(model, "w") else (model.weights[1] - model.weights[0])

    kontribusi = []
    for idx in indeks_aktif:
        skor = float(vektor_baris[idx] * bobot_model[idx])
        kontribusi.append({
            "kata": idx_ke_kata[idx],
            "skor": round(skor, 4),
            "arah": "Positif" if skor >= 0 else "Negatif",
        })

    kontribusi.sort(key=lambda item: abs(item["skor"]), reverse=True)

    # Jika probabilitas sangat seimbang (selisih < 1%)
    if abs(prob_pos - prob_neg) < 1.0:
        prob_pos = 50.0
        prob_neg = 50.0
        confidence = 50.0
        pred_label = -1
        sentimen = "Netral"

    return jsonify({
        "model_used": nama_model,
        "sentiment": sentimen,
        "label": pred_label,
        "confidence": confidence,
        "prob_positif": prob_pos,
        "prob_negatif": prob_neg,
        "cleaned_text": teks_bersih,
        "bias": nilai_bias,
        "top_words": kontribusi[:8],
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)