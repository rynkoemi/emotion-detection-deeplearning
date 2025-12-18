# 🎧 Deteksi Emosi Audio - Streamlit App

Aplikasi web untuk mendeteksi emosi dari audio menggunakan CNN dan MFCC.

🌐 **Live Demo**: [Link akan muncul setelah deploy]

## ✨ Fitur

- 📁 **Upload Audio**: Upload file .wav untuk dianalisis
- 🎤 **Rekam Audio**: Rekam suara langsung dari browser
- 🤖 **Prediksi Real-time**: Deteksi emosi (Senang, Sedih, Marah)
- 📊 **Visualisasi**: Probabilitas untuk setiap kelas emosi

## 🚀 Cara Menjalankan Lokal

### 1. Persiapan File Model

Jalankan notebook `CODE_DL_Kel_35_RB.ipynb` hingga selesai training, lalu jalankan cell terakhir untuk menyimpan model. Pastikan file berikut ada:

```
DLKEl35/
├── streamlit_app.py
├── requirements.txt
├── emotion_cnn_model.h5      ← dari notebook
├── scaler.pkl                 ← dari notebook
└── label_encoder.pkl          ← dari notebook
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Jalankan Aplikasi

```bash
streamlit run streamlit_app.py
```

Aplikasi akan terbuka di browser: `http://localhost:8501`

## ☁️ Deploy ke Streamlit Cloud

### 1. Upload ke GitHub

```bash
git init
git add .
git commit -m "Initial commit"
git branch -M main
git remote add origin https://github.com/username/repo-name.git
git push -u origin main
```

**PENTING**: Tambahkan file `.gitattributes` untuk file model besar:

```
*.h5 filter=lfs diff=lfs merge=lfs -text
*.pkl filter=lfs diff=lfs merge=lfs -text
```

Atau gunakan Git LFS:
```bash
git lfs install
git lfs track "*.h5"
git lfs track "*.pkl"
```

### 2. Deploy di Streamlit Cloud

1. Buka [share.streamlit.io](https://share.streamlit.io)
2. Login dengan GitHub
3. Klik **"New app"**
4. Pilih repository, branch, dan file `streamlit_app.py`
5. Klik **"Deploy"**

### Alternative: Deploy dengan File di Google Drive

Jika file model terlalu besar untuk GitHub:

1. Upload `emotion_cnn_model.h5`, `scaler.pkl`, `label_encoder.pkl` ke Google Drive (public)
2. Edit `streamlit_app.py` di fungsi `load_models()`:

```python
import gdown

@st.cache_resource
def load_models():
    # Download dari Google Drive jika belum ada
    if not os.path.exists('emotion_cnn_model.h5'):
        gdown.download('https://drive.google.com/uc?id=YOUR_FILE_ID', 'emotion_cnn_model.h5')
    # ... dst
```

3. Tambahkan `gdown` di `requirements.txt`

## 📦 Struktur File

```
DLKEl35/
├── CODE_DL_Kel_35_RB.ipynb    # Notebook training
├── streamlit_app.py            # Aplikasi Streamlit
├── requirements.txt            # Dependencies
├── README.md                   # Dokumentasi ini
├── emotion_cnn_model.h5        # Model trained
├── scaler.pkl                  # StandardScaler
└── label_encoder.pkl           # Label encoder
```

## 🎯 Cara Menggunakan App

### Upload Audio
1. Pilih tab "📁 Upload Audio"
2. Klik tombol upload dan pilih file .wav
3. Klik "🔍 Analisis Emosi"
4. Lihat hasil prediksi dan confidence score

### Rekam Audio
1. Pilih tab "🎤 Rekam Audio"
2. Klik tombol microphone untuk mulai merekam
3. Klik lagi untuk berhenti
4. Klik "🔍 Analisis Emosi"
5. Lihat hasil prediksi

## 🔧 Troubleshooting

### Error: Module not found
```bash
pip install -r requirements.txt --upgrade
```

### Error: Model file not found
Pastikan file `emotion_cnn_model.h5`, `scaler.pkl`, dan `label_encoder.pkl` ada di folder yang sama dengan `streamlit_app.py`.

### Audio recorder tidak muncul
Pastikan browser mendukung media recording dan HTTPS enabled (untuk deployment).

## 📝 Catatan

- Format audio yang didukung: `.wav`
- Model dilatih dengan 3 kelas emosi: Senang, Sedih, Marah
- Menggunakan 40 MFCC features
- Arsitektur: 2-layer Conv1D + Dense

## 👥 Tim

Kelompok 35 - Deep Learning

---

**Happy Coding! 🚀**
