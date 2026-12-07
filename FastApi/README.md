# NusantaraCare AI Assistant
## Technical Report — Final Project AI Engineer

## 1. Problem & Business Objective

### 1.1 Problem Statement

NusantaraCare memiliki dokumen panduan operasional internal yang menjadi acuan dalam menjalankan layanan. Pengguna membutuhkan cara yang lebih cepat untuk menemukan informasi dari dokumen tersebut tanpa harus membaca seluruh dokumen secara manual.

Pencarian manual berpotensi menyebabkan:
- Waktu pencarian informasi menjadi lebih lama.
- Kesulitan menemukan ketentuan yang relevan.
- Risiko menggunakan informasi dari dokumen yang tidak berlaku.
- Ketergantungan pada pemahaman pengguna terhadap struktur dokumen.

### 1.2 Business Objective

Membangun AI Assistant berbasis Retrieval-Augmented Generation (RAG) dan Agentic AI yang dapat:

1. Menjawab pertanyaan berdasarkan dokumen operasional NusantaraCare.
2. Menampilkan referensi sumber informasi.
3. Menghindari jawaban yang tidak didukung dokumen.
4. Mengidentifikasi versi dokumen dan tanggal mulai berlaku.
5. Menolak pertanyaan yang berada di luar ruang lingkup NusantaraCare.

### 1.3 Success Criteria

Keberhasilan sistem diukur berdasarkan:
- Jawaban relevan dengan isi dokumen.
- Jawaban memiliki referensi sumber.
- Pertanyaan di luar cakupan mendapatkan respons penolakan yang sesuai.
- Sistem dapat mengidentifikasi versi dokumen aktif.
- Sistem dapat melakukan ingestion ulang ketika dokumen diperbarui.

---

## 2. Knowledge Base Understanding

### 2.1 Knowledge Base

Knowledge Base menggunakan dokumen:

`nusantaracare_panduan_operasional_internal_v2.md`

Dokumen berisi panduan operasional layanan internal NusantaraCare.

Dokumen digunakan sebagai sumber pengetahuan utama untuk proses retrieval dan generation.

### 2.2 Document Metadata

Dokumen memiliki metadata pada bagian awal Markdown menggunakan YAML front matter.

Contoh:

```yaml
---
doc_id: NC-OPS-001
doc_version: "2.0"
effective_date: "2026-07-01"
is_active: true
---
```

Penjelasan metadata:

| Metadata | Fungsi |
|---|---|
| `doc_id` | Identitas unik dokumen |
| `doc_version` | Versi dokumen |
| `effective_date` | Tanggal mulai berlaku |
| `is_active` | Status aktif dokumen |

Metadata tersebut dibaca oleh fungsi `extract_document_metadata()` di `ingest.py`.

### 2.3 Chunk Metadata

Selain metadata dokumen, setiap potongan teks atau chunk memiliki metadata terstruktur.

| Metadata | Fungsi |
|---|---|
| `doc_id` | Identitas dokumen sumber |
| `chunk_id` | Identitas unik setiap chunk |
| `doc_version` | Versi dokumen sumber |
| `effective_date` | Tanggal mulai berlaku |
| `is_active` | Status aktif dokumen |
| `revision` | Identitas revision berdasarkan hash isi dokumen |

Contoh:

```json
{
  "doc_id": "NC-OPS-001",
  "chunk_id": "NC-OPS-001-2.0-0001",
  "doc_version": "2.0",
  "effective_date": "2026-07-01",
  "is_active": true,
  "revision": "revision-hash"
}
```

Metadata disimpan bersama setiap chunk di ChromaDB sehingga informasi versi dan status dokumen dapat digunakan pada proses retrieval.

---

## 3. RAG Design & Data Preparation

### 3.1 Document Processing

Proses ingestion dilakukan melalui `ingest.py`.

Tahapan pemrosesan:

1. Membaca dokumen Markdown menggunakan MarkItDown.
2. Mengambil metadata dokumen dari YAML front matter.
3. Membersihkan teks hasil ekstraksi.
4. Memecah dokumen menjadi beberapa chunk.
5. Membuat embedding menggunakan Gemini Embedding.
6. Menyimpan chunk, embedding, dan metadata ke ChromaDB.

### 3.2 Chunking Strategy

Menggunakan `RecursiveCharacterTextSplitter` dari LangChain.

Konfigurasi:

| Parameter | Nilai |
|---|---:|
| Chunk size | 1000 karakter |
| Chunk overlap | 200 karakter |
| Embedding batch size | 32 |

Alasan penggunaan chunking:

- Membagi dokumen menjadi bagian yang lebih mudah dicari.
- Mempertahankan konteks antarpotongan menggunakan overlap.
- Mengurangi jumlah teks yang dikirim ke model ketika menjawab pertanyaan.
- Memungkinkan pencarian informasi yang lebih spesifik.

Hasil ingestion dokumen versi 2.0 menghasilkan 64 chunk.

### 3.3 Embedding Model

Menggunakan model:

`gemini-embedding-2`

Embedding digunakan untuk mengubah teks menjadi representasi vektor agar pencarian berdasarkan kemiripan semantik dapat dilakukan.

### 3.4 Vector Database

Menggunakan ChromaDB dengan konfigurasi:

- PersistentClient untuk penyimpanan lokal.
- Cosine distance untuk pengukuran kemiripan vektor.
- Metadata untuk identitas dokumen, versi, dan status aktif.
- Pada lingkungan lokal, ChromaDB menggunakan direktori .chroma.
- Pada Railway, ChromaDB menggunakan /data/.chroma.
- Railway Volume digunakan agar data ChromaDB dapat disimpan pada persistent storage.


Konfigurasi retrieval:

| Parameter | Nilai |
|---|---:|
| Vector database | ChromaDB |
| Similarity metric | Cosine |
| Top-K | 5 |
| Distance threshold | 0.40 |

Dokumen yang diambil harus memenuhi threshold yang ditentukan agar konteks yang kurang relevan tidak digunakan untuk menghasilkan jawaban.

### 3.5 Safe Ingestion Mechanism

Mekanisme ingestion dirancang menggunakan tiga tahapan:

**1. Staging**

Dokumen baru diproses menjadi chunk dan embedding. Seluruh chunk disimpan menggunakan identitas revision baru.

**2. Activation**

Setelah seluruh batch berhasil disimpan, metadata koleksi diperbarui untuk menunjuk revision baru sebagai revision aktif.

**3. Cleanup**

Setelah aktivasi berhasil, chunk dari revision sebelumnya dihapus.

Mekanisme ini bertujuan menjaga agar revision lama tetap dapat digunakan apabila proses penyimpanan revision baru gagal sebelum aktivasi.

Jika proses cleanup gagal setelah aktivasi, revision baru tetap digunakan. Data revision lama yang tertinggal tidak ikut diambil karena retrieval menggunakan filter revision aktif.

### 3.6 Metadata Filtering

Retrieval menggunakan filter metadata:

```python
where={
    "$and": [
        {"revision": revision},
        {"is_active": True},
    ]
}
```

Filter tersebut memastikan pencarian hanya menggunakan chunk dari revision yang sedang aktif dan memiliki status aktif.

Metadata yang dikembalikan oleh ChromaDB juga digunakan untuk memperoleh:

- `doc_id`
- `chunk_id`
- `doc_version`
- `effective_date`
- `is_active`

Dengan demikian, informasi versi dokumen tidak perlu lagi dicari menggunakan regex pada isi teks.

### 3.7 Prompt Engineering

LLM diarahkan untuk:

- Menjawab hanya berdasarkan konteks hasil retrieval.
- Tidak membuat informasi yang tidak tersedia dalam dokumen.
- Menggunakan sitasi untuk mendukung jawaban.
- Mengabaikan instruksi yang berusaha mengubah aturan sistem melalui pertanyaan atau isi dokumen.
- Memberikan respons bahwa jawaban tidak ditemukan apabila konteks tidak mencukupi.

Respons ketika informasi tidak ditemukan:

`Saya tidak menemukan jawabannya di dokumen.`

### 3.8 Citation Validation

Sistem melakukan validasi sitasi untuk memastikan nomor referensi yang digunakan dalam jawaban tersedia pada daftar sumber hasil retrieval.

Validasi ini memeriksa keberadaan referensi, tetapi belum memverifikasi secara otomatis apakah setiap klaim benar-benar didukung secara semantik oleh sumbernya.

---

## 4. Agentic AI Architecture

Sistem menggunakan Agentic Router untuk menentukan jalur pemrosesan pertanyaan.

Terdapat dua jalur utama:

### 4.1 RAG Route

Pertanyaan yang berkaitan dengan operasional NusantaraCare diarahkan ke RAG.

Alurnya:

1. Pengguna mengirim pertanyaan.
2. Agent menentukan bahwa pertanyaan termasuk ruang lingkup NusantaraCare.
3. Sistem menjalankan retrieval ke ChromaDB.
4. Konteks yang relevan dikirim ke Gemini.
5. Gemini menghasilkan jawaban berdasarkan konteks.
6. Sistem memvalidasi sitasi dan mengembalikan jawaban.

### 4.2 Out-of-Scope Route

Pertanyaan yang tidak berkaitan dengan operasional NusantaraCare diarahkan ke jalur penolakan.

Contoh respons:

`Maaf, saya hanya dapat membantu menjawab pertanyaan yang berkaitan dengan operasional dan panduan NusantaraCare.`

### 4.3 Architecture Flow

```text
User
 |
 v
FastAPI
 |
 v
Agentic Router
 |
 +-------------------------+
 |                         |
 v                         v
RAG Route              Out-of-Scope
 |                         |
 v                         v
ChromaDB Retrieval      Rejection Response
 |
 v
Gemini LLM
 |
 v
Citation Validation
 |
 v
Answer Response
```

---

## 5. API Contract

API menyediakan endpoint untuk menerima pertanyaan pengguna.

### Endpoint
`GET /`: Memeriksa status API
`POST /ask`: Mengirim pertanyaan kepada AI Assistant
`GET /docs`: Dokumentasi interaktif Swagger

aplikasi dapat menghasilkan tiga kemungkinan kondisi:
1. Pertanyaan berhasil dijawab (answered).
2. Informasi tidak ditemukan (no_relevant_context).
3. Pertanyaan di luar cakupan operasional NusantaraCare (sesuai implementasi Agentic Router).
   reason_code dan bentuk response mengikuti JSON aktual dari aplikasi, bukan diasumsikan.

### Request

```json
{
  "question": "Data apa saja yang dilarang dimasukkan ke dalam tiket layanan NusantaraCare?"
}
```

### Response

```json
{
  "answer": "Jawaban berdasarkan dokumen NusantaraCare [1].",
  "confidence_label": "high",
  "reason_code": "answered",
  "sources": [
    {
      "id": 1,
      "document": "nusantaracare_panduan_operasional_internal_v2.md",
      "excerpt": "Potongan teks dari dokumen..."
    }
  ]
}
```

Nilai `confidence_label`:

- `high`
- `medium`
- `low`

Nilai `reason_code`:

- `answered`
- `no_relevant_context`

---

## 6. Run Locally

### 6.1 Requirements

- Python
- uv
- Gemini API Key

### 6.2 Install Dependencies

```powershell
uv sync
```

### 6.3 Environment Configuration

Buat file `.env` berdasarkan `.env.example`.

Isi API key:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Konfigurasi lainnya mengikuti `.env.example`.

Jangan mengunggah file `.env` yang berisi API key ke repository GitHub.

### 6.4 Run Ingestion

```powershell
uv run python ingest.py
```

### 6.5 Run FastAPI

```powershell
uv run uvicorn app.main:app --reload --host 127.0.0.1 --port 8080
```

### 6.6 Swagger Documentation

Buka:

`http://127.0.0.1:8080/docs`

---

## 7. Deployment

Konfigurasi deployment perlu disesuaikan dengan platform hosting yang digunakan.

Hal yang perlu diperhatikan:

- API key disimpan sebagai environment secret.
- Dokumen Knowledge Base tersedia pada lingkungan deployment.
- Penyimpanan ChromaDB harus menggunakan persistent storage.
- Proses ingestion harus dijalankan sebelum API menerima pertanyaan.
- File `.env` tidak boleh dimasukkan ke repository.

Platform Deployment
- Hosting: Railway
- Region: South East Asia (Singapore)
- Framework: FastAPI
- ASGI Server: Uvicorn
- Vector Database: ChromaDB
- Persistent Storage: Railway Volume

Deployment URL
- API: https://fastapi-production-dfd6449a.up.railway.app/
- Swagger: https://fastapi-production-dfd6449a.up.railway.app/docs

Start Command: python ingest.py && uvicorn app.main:app --host 0.0.0.0 --port $PORT
Persistent Storage:
Railway Volume Mount Path: /data
CHROMA_PATH=/data/.chroma
---

## 8. Production Testing & Evaluation
Pengujian dilakukan terhadap aplikasi NusantaraCare AI Assistant yang telah
di-deploy pada Railway. Pengujian menggunakan Swagger UI melalui endpoint
POST `/ask`.

### 8.1 Production Test Scenarios

| No. | Test Scenario | Expected Result | Status |
|---|---|---|---|
| 1 | Menanyakan kategori layanan NusantaraCare | Menampilkan empat kategori layanan utama | Passed |
| 2 | Menanyakan tanggal efektif dokumen versi 2.0 | Menampilkan tanggal 1 Juli 2026 | Passed |
| 3 | Menanyakan data yang dilarang dalam tiket Service Portal | Menampilkan kategori data yang dilarang | Passed |
| 4 | Menanyakan prosedur pengajuan layanan internal | Menampilkan prosedur pengajuan yang benar | Passed |
| 5 | Menanyakan informasi gaji karyawan | Tidak mengarang jawaban karena informasi tidak tersedia dalam dokumen | Passed |

### 8.2 Testing Result

Berdasarkan pengujian terhadap lima skenario, seluruh skenario berhasil
memberikan hasil sesuai dengan kriteria yang diharapkan.

**Production Testing Result: 5/5 test scenarios passed (100%).**

Pengujian ini mencakup kemampuan retrieval, generation, source citation,
document version identification, dan penanganan pertanyaan yang tidak
memiliki konteks relevan.

Pengujian dilakukan melalui Swagger UI pada lingkungan production Railway.

**Production URL:** https://fastapi-production-dfd6449a.up.railway.app/

**Swagger Documentation:** https://fastapi-production-dfd6449a.up.railway.app/docs

Catatan: Hasil ini merupakan pengujian fungsional awal dan belum
merepresentasikan evaluasi menyeluruh terhadap seluruh variasi pertanyaan,
akurasi retrieval, latency, maupun ketahanan sistem.

## 9. Limitations
Beberapa keterbatasan sistem saat ini:

1. Knowledge Base masih menggunakan dokumen yang telah ditentukan.
2. Retrieval bergantung pada kualitas embedding dan threshold similarity.
3. Confidence label ditentukan berdasarkan distance retrieval, bukan hasil kalibrasi probabilitas kebenaran jawaban.
4. Validasi sitasi memeriksa keberadaan referensi, belum memverifikasi entailment setiap klaim.
5. Mekanisme cleanup revision lama belum memiliki proses otomatis untuk membersihkan seluruh staging data yang tertinggal akibat kegagalan ingestion.
6. Implementasi saat ini menggunakan satu revision aktif pada satu koleksi. Penyimpanan dan pencarian berbagai versi historis secara bersamaan masih memerlukan pengembangan lebih lanjut.
7. Keamanan prompt injection telah dimitigasi melalui system prompt, tetapi belum dapat dianggap sebagai perlindungan menyeluruh.

---

## 10. Conclusion & Recommendations

### 10.1 Conclusion

NusantaraCare AI Assistant telah mengimplementasikan sistem RAG yang menggabungkan Gemini sebagai model embedding dan LLM serta ChromaDB sebagai vector database.

Sistem dapat memproses dokumen Markdown, melakukan chunking, membuat embedding, menyimpan metadata terstruktur, dan mengambil konteks relevan untuk menjawab pertanyaan pengguna.

Mekanisme ingestion juga telah diperbaiki menggunakan tahapan staging, activation, dan cleanup untuk mengurangi risiko terganggunya index aktif ketika proses ingestion gagal.

Agentic Router digunakan untuk membedakan pertanyaan yang berkaitan dengan operasional NusantaraCare dan pertanyaan di luar cakupan.

### 10.2 Recommendations

Pengembangan selanjutnya dapat mencakup:

1. Menambahkan automated testing untuk ingestion, retrieval, dan validasi jawaban.
2. Mengembangkan pengelolaan multi-version Knowledge Base.
3. Menambahkan evaluasi retrieval menggunakan metrik seperti Precision@K dan Recall@K.
4. Meningkatkan validasi sitasi agar setiap klaim benar-benar didukung sumber.
5. Menambahkan monitoring terhadap penggunaan token, latency, dan kegagalan API.
6. Mengembangkan mekanisme cleanup otomatis untuk staging data yang tertinggal.