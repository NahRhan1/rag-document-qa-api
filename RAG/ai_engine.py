from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

dokumentasi_internal = [
    "Jam operasional layanan pelanggan adalah Senin sampai Jumat pukul 08.00 hingga 17.00 WIB.",
    "Pengembalian barang dapat dilakukan maksimal 7 hari setelah paket diterima dengan menyertakan video unboxing.",
    "Biaya pengiriman gratis berlaku untuk minimal pembelian Rp150.000 ke seluruh wilayah Pulau Jawa.",
    "Metode pembayaran yang tersedia meliputi transfer bank, virtual account, QRIS, dan dompet digital.",
    "Garansi produk elektronik berlaku selama 1 tahun untuk kerusakan pabrik, tidak termasuk kerusakan akibat air.",
]

vectorizer = TfidfVectorizer()
matriks_dokumen = vectorizer.fit_transform(dokumentasi_internal)


def cari_jawaban(pertanyaan: str) -> dict:
    vector_pertanyaan = vectorizer.transform([pertanyaan])
    skor_kemiripan = cosine_similarity(vector_pertanyaan, matriks_dokumen)
    indeks_terbaik = int(skor_kemiripan.argmax())
    skor_tertinggi = float(skor_kemiripan[0, indeks_terbaik])

    if skor_tertinggi < 0.15:
        return {
            "status": "tidak_ditemukan",
            "jawaban": "Maaf, informasi tersebut tidak tersedia dalam dokumen kami.",
            "confidence_score": round(skor_tertinggi, 3),
        }

    return {
        "status": "ditemukan",
        "jawaban": dokumentasi_internal[indeks_terbaik],
        "confidence_score": round(skor_tertinggi, 3),
    }
