import re
import json

file_input = "dataset/01_splitted_data.json"
file_output = "dataset/02_cleaned_corpus.json"

# ==============================================================================
# 1. KAMUS SLANG (HANYA SINGKATAN/TYPO NYATA), STOPWORDS & NEGASI
# ==============================================================================
KAMUS_SLANG = {
    # Kata ganti orang (akan disaring STOPWORDS)
    "gw": "saya", "gue": "saya", "w": "saya", "aku": "saya", "aq": "saya",
    "gua": "saya", "ane": "saya", "km": "kamu", "lu": "kamu", "lo": "kamu",

    # Kata negasi (memicu KATA_NEGASI)
    "gak": "tidak", "ga": "tidak", "nggak": "tidak", "ngga": "tidak",
    "kaga": "tidak", "gk": "tidak", "tdk": "tidak", "tak": "tidak",
    "bkn": "bukan", "blm": "belum", "jgn": "jangan", "krg": "kurang",

    # Singkatan & ejaan tidak baku ke bentuk KBBI aslinya
    "bgt": "banget", "udh": "sudah", "sdh": "sudah", "udah": "sudah",
    "pengen": "ingin", "pgn": "ingin", "yg": "yang", "dgn": "dengan",
    "krn": "karena", "tp": "tapi", "tpi": "tapi", "sm": "sama",
    "jd": "jadi", "jdi": "jadi", "org": "orang", "skrg": "sekarang",
    "hrs": "harus", "msh": "masih", "bnr": "benar", "bener": "benar",
    "sgt": "sangat", "bnyk": "banyak", "byk": "banyak", "dpt": "dapat",
    "seneng": "senang", "syukur": "bersyukur", "smgt": "semangat",
    "semangatt": "semangat", "capek": "lelah", "cape": "lelah",
    "capekkk": "lelah", "stres": "stress", "ovt": "cemas",
    "overthinking": "cemas", "frustasi": "depresi"
}

STOPWORDS = {
    "dan", "di", "ke", "dari", "yang", "ini", "itu", "untuk", "pada",
    "dengan", "adalah", "atau", "juga", "sudah", "saja", "karena", "ada",
    "sebagai", "oleh", "dalam", "akan", "bisa", "lagi", "kalau", "jika",
    "nya", "sih", "deh", "dong", "kok", "lah", "kah", "pun",
    "loh", "lho", "nih", "tuh", "kan", "ya", "yah", "mah", "eh", "oh",
    "saya", "kamu", "dia", "mereka", "kita", "kami", "ia", "ku", "mu",
    "sekali", "banget", "sangat", "terlalu", "agak", "cukup", "lebih", "paling",
    "hari", "waktu", "saat", "ketika", "orang", "hal", "jadi", "sama"
}

KATA_NEGASI = {"tidak", "bukan", "belum", "jangan", "kurang", "tanpa", "jarang", "sulit", "susah"}
KATA_PEMUTUS = {"tapi", "tetapi", "namun", "melainkan"}

# ==============================================================================
# 2. PENGAYAAN DATA LATIH (DOMAIN CORPUS AUGMENTATION - KHUSUS TRAIN SET)
# ==============================================================================
# Keterangan: Melengkapi kosakata dasar Bahasa Indonesia yang jarang muncul di dataset,
# tanpa menyentuh data uji (test set) agar evaluasi akurasi tetap objektif.
DATA_LATIH_TAMBAHAN = [
    # Kelas Positif (1)
    {"text": "saya merasa senang hari ini", "label": 1},
    {"text": "hati saya sangat senang dan tenang", "label": 1},
    {"text": "saya senang sekali dengan pencapaian ini", "label": 1},
    {"text": "rasanya senang bisa berkumpul dan bercerita", "label": 1},
    {"text": "saya bahagia dan bersyukur atas hari ini", "label": 1},
    {"text": "pikiran terasa tenang damai dan bahagia", "label": 1},
    {"text": "saya sudah sembuh dari anxiety saya", "label": 1},
    {"text": "akhirnya saya sembuh dari anxiety dan kembali tenang", "label": 1},
    {"text": "saya sudah pulih dari depresi dan stress berat", "label": 1},
    {"text": "kondisi mental saya sekarang jauh lebih sehat dan baik", "label": 1},
    {"text": "saya semangat menjalani aktivitas hari ini", "label": 1},
    {"text": "perasaan saya lega dan penuh rasa syukur", "label": 1},

    # Kelas Negatif (0)
    {"text": "saya tidak senang dengan keadaan ini", "label": 0},
    {"text": "rasanya tidak senang dan hampa sekali", "label": 0},
    {"text": "saya merasa tidak senang menjalani hari ini", "label": 0},
    {"text": "saya tidak bahagia dengan hidup saya sekarang", "label": 0},
    {"text": "hati saya tidak bahagia dan terasa sesak", "label": 0},
    {"text": "pikiran saya tidak tenang dan terus gelisah", "label": 0},
    {"text": "saya tidak semangat melakukan apapun hari ini", "label": 0},
    {"text": "saya merasa sedih kecewa dan kesepian", "label": 0},
    {"text": "kepala pusing banyak beban pikiran dan stress", "label": 0},
    {"text": "saya lelah secara fisik maupun mental", "label": 0},
    {"text": "cemas berlebihan setiap malam membuat sulit tidur", "label": 0},
    {"text": "rasanya tertekan burnout dan ingin menyerah", "label": 0}
]

# ==============================================================================
# 3. FUNGSI PREPROCESSING TEKS (SETIA PADA KATA INPUT + NEGATION SCOPE)
# ==============================================================================
def bersihkan_teks(teks):
    teks = re.sub(r'http\S+|www\S+|@\w+|#\w+', '', str(teks))
    teks = re.sub(r'[^a-zA-Z\s]', ' ', teks)
    teks = teks.lower()

    token_sementara = []
    for kata in teks.split():
        # Normalisasi huruf berulang >= 3 kali (misal: sedihhh -> sedih, tetap jaga 'stress')
        kata = re.sub(r'(.)\1{2,}', r'\1', kata)
        kata_baku = KAMUS_SLANG.get(kata, kata)
        if kata_baku not in STOPWORDS and len(kata_baku) > 1:
            token_sementara.append(kata_baku)

    kata_bersih = []
    sisa_cakupan_negasi = 0
    negasi_aktif = ""

    for kata in token_sementara:
        if kata in KATA_PEMUTUS:
            if sisa_cakupan_negasi == 2:
                kata_bersih.append(negasi_aktif)
            sisa_cakupan_negasi = 0
            kata_bersih.append(kata)
        elif kata in KATA_NEGASI:
            if sisa_cakupan_negasi == 2:
                kata_bersih.append(negasi_aktif)
            negasi_aktif = kata
            sisa_cakupan_negasi = 2
        elif sisa_cakupan_negasi > 0:
            kata_bersih.append(f"{negasi_aktif}_{kata}")
            sisa_cakupan_negasi -= 1
        else:
            kata_bersih.append(kata)

    # Jika kalimat berakhir tepat pada kata negasi (misal: "hidup saya sulit")
    if sisa_cakupan_negasi == 2:
        kata_bersih.append(negasi_aktif)

    return " ".join(kata_bersih)

# ==============================================================================
# 4. EKSEKUSI PREPROCESSING KE DATA TRAIN & TEST
# ==============================================================================
if __name__ == "__main__":
    with open(file_input, mode="r", encoding="utf-8") as f:
        dataset = json.load(f)

    # Keterangan: Tambahkan data latih tambahan hanya ke bagian 'train'
    dataset["train"].extend(DATA_LATIH_TAMBAHAN)

    for bagian in ["train", "test"]:
        for item in dataset[bagian]:
            item["clean_text"] = bersihkan_teks(item["text"])

    with open(file_output, mode="w", encoding="utf-8") as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)

    print("=== TAHAP 2 SELESAI: TEXT PREPROCESSING ===")
    print(f"Total Data Latih : {len(dataset['train'])} baris (termasuk {len(DATA_LATIH_TAMBAHAN)} data pengayaan)")
    print(f"Total Data Uji   : {len(dataset['test'])} baris (100% murni dari dataset awal)")
    print(f"Tersimpan di     : {file_output}")