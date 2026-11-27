from fastapi import FastAPI
from pydantic import BaseModel
from ai_engine import cari_jawaban

app = FastAPI(title="API Asisten Dokumen Internal")

# Menentukan format data yang boleh dikirim oleh Frontend
class RequestPertanyaan(BaseModel):
    teks: str

# Endpoint API yang akan dipanggil oleh tombol "Kirim" di web/aplikasi
@app.post("/tanya")
def endpoint_tanya(data: RequestPertanyaan):
    hasil = cari_jawaban(data.teks)
    return {
        "pertanyaan_user": data.teks,
        "respon_ai": hasil
    }