# DECAL — Nutrition RAG

DECAL adalah aplikasi tanya-jawab nutrisi berbasis **Retrieval-Augmented Generation (RAG)**. Aplikasi mencari bagian dokumen yang relevan dari database vektor lokal, lalu mengirim konteks tersebut ke Google Gemini untuk menyusun jawaban. Sumber yang ditemukan dapat diperiksa langsung dari antarmuka.

> Gunakan sebagai alat bantu membaca dokumen, bukan pengganti saran dokter atau ahli gizi. Kualitas jawaban bergantung pada dokumen yang dimasukkan dan hasil pencarian.

## Isi proyek

```text
.
├── Dataset/                 # PDF sumber lokal; tidak diunggah ke Git
├── code/
│   ├── app.py               # Antarmuka Streamlit dan pipeline tanya-jawab
│   ├── rag.ipynb            # Ekstraksi PDF, chunking, embedding, dan pembuatan ChromaDB
│   └── chroma_db_nutrisi/   # Database vektor hasil proses; dibuat secara lokal
└── .gitignore               # Mengabaikan data, database, rahasia, dan file sementara
```

Folder `Dataset/` dan `code/chroma_db_nutrisi/` memang tidak ada di clone baru karena berisi data lokal/hasil generate dan dikecualikan dari Git. Siapkan PDF yang boleh Anda gunakan sendiri sebelum membangun database.

## Cara kerja

1. **Persiapan dokumen** — `code/rag.ipynb` membaca PDF dari folder `Dataset/` di root proyek.
2. **Ekstraksi dan pemotongan teks** — PyMuPDF mengambil teks. Dokumen yang dikenali sebagai regulasi dipotong berdasarkan nomor Pasal; dokumen lain dipotong secara rekursif menjadi potongan sekitar 800 karakter dengan overlap 150 karakter. Metadata tiap potongan menyimpan nama dokumen, kategori, dan bagian.
3. **Embedding dan penyimpanan** — model `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` mengubah potongan teks menjadi embedding, lalu Chroma menyimpannya secara lokal di `code/chroma_db_nutrisi/`.
4. **Pencarian dan jawaban** — `code/app.py` mencari 10 potongan paling mirip dengan pertanyaan, mengirim konteks dan riwayat percakapan ke model Google Gemini yang dikonfigurasi (`gemini-3.6-flash`), lalu menampilkan jawaban serta dokumen sumber.
5. **Riwayat percakapan** — percakapan disimpan di `st.session_state` selama sesi Streamlit berjalan; riwayat tidak disimpan sebagai basis data permanen.

## Persiapan lokal

### 1. Pasang Python dan dependensi

Gunakan Python 3.10 atau lebih baru. Dari root proyek, buat dan aktifkan virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Pasang paket yang digunakan aplikasi dan notebook:

```powershell
python -m pip install --upgrade pip
python -m pip install streamlit jupyter pymupdf langchain-core langchain-community langchain-google-genai langchain-huggingface langchain-text-splitters chromadb sentence-transformers
```

Unduhan model embedding pertama kali memerlukan koneksi internet.

### 2. Siapkan PDF dan bangun database vektor

Buat folder `Dataset/` di root proyek dan masukkan PDF yang relevan. Pastikan Anda memiliki hak untuk menggunakan dokumen tersebut.

Jalankan notebook dengan direktori kerja `code/` agar database tersimpan di lokasi yang digunakan aplikasi:

```powershell
Set-Location code
jupyter notebook rag.ipynb
```

Jalankan kedua sel notebook secara berurutan. Proses ini membaca PDF, membuat potongan teks dan embedding, lalu menghasilkan `code/chroma_db_nutrisi/`. Database tersebut tidak perlu dan tidak seharusnya diunggah ke GitHub; bangun ulang secara lokal jika diperlukan.

### 3. Atur Google API key

Buat API key Google Gemini melalui [Google AI Studio](https://aistudio.google.com/apikey). **Jangan menulis API key ke kode atau mengunggahnya ke GitHub.**

Pilih salah satu cara berikut.

**Environment variable PowerShell** — atur di terminal yang sama sebelum menjalankan aplikasi:

```powershell
$env:GOOGLE_API_KEY = "API_KEY_ANDA"
```

**Streamlit secrets** — buat `code/.streamlit/secrets.toml` dengan isi:

```toml
GOOGLE_API_KEY = "API_KEY_ANDA"
```

Berkas `secrets.toml` diabaikan oleh Git. Jangan membagikan atau meng-commit berkas tersebut. Jika API key pernah terlanjur terekspos, revoke key lama dan buat key baru.

### 4. Jalankan aplikasi

Pastikan database sudah dibuat dan API key sudah tersedia, lalu dari direktori `code/` jalankan:

```powershell
streamlit run app.py
```

Streamlit akan menampilkan alamat lokal aplikasi di terminal. Jika aplikasi dijalankan dari direktori lain, pastikan direktori kerja tetap `code/` agar path database `./chroma_db_nutrisi` ditemukan.

## Struktur kode

- **`code/rag.ipynb`** — pipeline offline untuk memproses dokumen, membuat embedding, menyimpan ChromaDB, dan melakukan uji retrieval sederhana.
- **`code/app.py`** — UI chat Streamlit, validasi API key, pemuatan embedding dan ChromaDB, pencarian konteks, prompt Gemini, riwayat sesi, dan panel inspeksi sumber.
- **`.gitignore`** — mengecualikan PDF lokal, ChromaDB, API secrets, cache Python/notebook, dan file runtime lokal dari commit.

## Catatan

- API key dibutuhkan untuk menghasilkan jawaban dengan Gemini; membangun embedding dan database lokal tidak menggunakan API key Gemini.
- Database harus dibangun dari dokumen lokal sebelum aplikasi dijalankan.
- Jawaban dibatasi oleh prompt agar merujuk pada konteks hasil pencarian, tetapi tetap periksa sumber yang ditampilkan—model dapat keliru atau konteks yang ditemukan mungkin tidak lengkap.
