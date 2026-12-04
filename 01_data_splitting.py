import os
import csv
import json
import random

# Keterangan: Memastikan folder 'dataset' tersedia sebelum menyimpan hasil
os.makedirs("dataset", exist_ok=True)

file_mentah = "dataset/Mental Health Sentiment Analysis Dataset.csv"
file_output = "dataset/01_splitted_data.json"

# ==============================================================================
# 1. MEMBACA DATASET MENTAH (OTOMATIS DETEKSI ENCODING & PEMISAH KOLOM)
# ==============================================================================
data_bersih = []
sudah_ada = set()  # Keterangan: Wadah untuk mencatat teks agar tidak ada data duplikat

for enc in ["utf-8", "latin1", "cp1252"]:
    try:
        with open(file_mentah, mode="r", encoding=enc) as f:
            sample = f.read(1024)
            f.seek(0)
            # Keterangan: Deteksi otomatis apakah CSV dipisah koma (,) atau titik koma (;)
            pemisah = ";" if sample.count(";") > sample.count(",") else ","
            reader = csv.DictReader(f, delimiter=pemisah)

            for row in reader:
                # Keterangan: Bersihkan nama kolom dari spasi tersembunyi
                row_clean = {k.strip(): v for k, v in row.items() if k is not None}
                teks = str(row_clean.get("Text", "")).strip()
                sentimen = str(row_clean.get("Sentimen", "")).strip().lower()

                # Keterangan: Lewati baris yang kosong atau labelnya di luar positif/negatif
                if not teks or sentimen not in ["positif", "negatif"]:
                    continue

                # Keterangan: Lewati jika teks persis sama sudah pernah masuk (deduplikasi)
                if teks in sudah_ada:
                    continue
                sudah_ada.add(teks)

                # Keterangan: Ubah label teks menjadi angka biner (1 = Positif, 0 = Negatif)
                label_angka = 1 if sentimen == "positif" else 0
                data_bersih.append({"text": teks, "label": label_angka})

        print(f"[INFO] Berhasil membaca dataset dengan encoding: {enc}")
        break
    except UnicodeDecodeError:
        continue

# ==============================================================================
# 2. MEMILAH DATA SECARA STRATIFIED (80% DATA LATIH, 20% DATA UJI)
# ==============================================================================
# Keterangan: Pisahkan dulu kelas Positif dan Negatif agar rasio pembagiannya adil
data_positif = [d for d in data_bersih if d["label"] == 1]
data_negatif = [d for d in data_bersih if d["label"] == 0]

# Keterangan: Kunci random seed (42) supaya hasil pembagian data konsisten tiap dijalankan
random.seed(42)
random.shuffle(data_positif)
random.shuffle(data_negatif)

# Keterangan: Potong 80% awal untuk data latih (train) dan 20% sisanya untuk data uji (test)
batas_pos = int(len(data_positif) * 0.8)
batas_neg = int(len(data_negatif) * 0.8)

data_train = data_positif[:batas_pos] + data_negatif[:batas_neg]
data_test = data_positif[batas_pos:] + data_negatif[batas_neg:]

# Keterangan: Acak ulang urutan gabungan data latih dan data uji
random.shuffle(data_train)
random.shuffle(data_test)

# ==============================================================================
# 3. SIMPAN HASIL PEMILAHAN DATA KE JSON
# ==============================================================================
hasil_pilah = {
    "info": {
        "total_bersih": len(data_bersih),
        "total_positif": len(data_positif),
        "total_negatif": len(data_negatif),
        "jumlah_train": len(data_train),
        "jumlah_test": len(data_test)
    },
    "train": data_train,
    "test": data_test
}

with open(file_output, mode="w", encoding="utf-8") as f:
    json.dump(hasil_pilah, f, ensure_ascii=False, indent=2)

print("=== TAHAP 1 SELESAI: DATA SPLITTING ===")
print(f"Total Data Bersih : {len(data_bersih)} baris (Positif: {len(data_positif)}, Negatif: {len(data_negatif)})")
print(f"Data Latih (80%)  : {len(data_train)} baris")
print(f"Data Uji (20%)    : {len(data_test)} baris")
print(f"Tersimpan di      : {file_output}")