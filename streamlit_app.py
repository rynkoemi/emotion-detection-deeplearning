import streamlit as st
import numpy as np
import librosa
import pickle
from tensorflow.keras.models import load_model
import soundfile as sf
from audio_recorder_streamlit import audio_recorder
import tempfile
import os

# ======================================
# 🎧 STREAMLIT APP - KLASIFIKASI EMOSI AUDIO
# ======================================

st.set_page_config(
    page_title="Deteksi Emosi Audio",
    page_icon="🎧",
    layout="wide"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        color: #FF4B4B;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .emotion-box {
        padding: 2rem;
        border-radius: 10px;
        text-align: center;
        font-size: 2rem;
        font-weight: bold;
        margin: 1rem 0;
    }
    .senang {
        background-color: #90EE90;
        color: #006400;
    }
    .sedih {
        background-color: #87CEEB;
        color: #00008B;
    }
    .marah {
        background-color: #FFB6C1;
        color: #8B0000;
    }
    </style>
""", unsafe_allow_html=True)

# Header
st.markdown('<h1 class="main-header">🎧 Deteksi Emosi dari Suara</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Upload atau rekam audio untuk mendeteksi emosi (Senang, Sedih, Marah)</p>', unsafe_allow_html=True)

# ======================================
# LOAD MODEL & PREPROCESSING TOOLS
# ======================================
@st.cache_resource
def load_models():
    """Load trained model, scaler, dan label encoder"""
    try:
        model = load_model('emotion_cnn_model.h5')
        
        with open('scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        
        with open('label_encoder.pkl', 'rb') as f:
            le = pickle.load(f)
        
        return model, scaler, le
    except Exception as e:
        st.error(f"❌ Error loading model: {e}")
        st.info("📝 Pastikan file 'emotion_cnn_model.h5', 'scaler.pkl', dan 'label_encoder.pkl' ada di folder yang sama dengan app ini.")
        return None, None, None

model, scaler, le = load_models()

# ======================================
# FUNGSI EKSTRAKSI FITUR
# ======================================
def extract_mfcc_features(audio, sr, max_pad_len=174):
    """Ekstraksi MFCC dari audio (sama seperti training)"""
    try:
        mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
        pad_width = max_pad_len - mfccs.shape[1]
        
        if pad_width > 0:
            mfccs = np.pad(mfccs, pad_width=((0,0),(0,pad_width)))
        else:
            mfccs = mfccs[:, :max_pad_len]
        
        # Ambil mean dari setiap koefisien
        features = np.mean(mfccs.T, axis=0)
        return features
    except Exception as e:
        st.error(f"Error ekstraksi fitur: {e}")
        return None

# ======================================
# FUNGSI PREDIKSI
# ======================================
def predict_emotion(audio_data, sr):
    """Prediksi emosi dari audio"""
    if model is None:
        return None, None
    
    # Ekstraksi fitur
    features = extract_mfcc_features(audio_data, sr)
    if features is None:
        return None, None
    
    # Normalisasi
    features = features.reshape(1, -1)
    features = scaler.transform(features)
    
    # Reshape untuk CNN
    features = features.reshape(1, 40, 1)
    
    # Prediksi
    prediction = model.predict(features, verbose=0)
    predicted_class = np.argmax(prediction[0])
    confidence = prediction[0][predicted_class] * 100
    
    # Decode label
    emotion = le.inverse_transform([predicted_class])[0]
    
    return emotion, confidence

# ======================================
# UI - TAB UNTUK UPLOAD & RECORD
# ======================================
tab1, tab2 = st.tabs(["📁 Upload Audio", "🎤 Rekam Audio"])

# TAB 1: Upload Audio
with tab1:
    st.markdown("### Upload File Audio (.wav)")
    uploaded_file = st.file_uploader(
        "Pilih file audio",
        type=['wav'],
        help="Format yang didukung: WAV"
    )
    
    if uploaded_file is not None:
        # Tampilkan audio player
        st.audio(uploaded_file, format='audio/wav')
        
        # Tombol analisis
        if st.button("🔍 Analisis Emosi", key="analyze_upload"):
            with st.spinner("Menganalisis audio..."):
                # Load audio
                audio_data, sr = librosa.load(uploaded_file, sr=None)
                
                # Prediksi
                emotion, confidence = predict_emotion(audio_data, sr)
                
                if emotion:
                    st.success("✅ Analisis selesai!")
                    
                    # Tampilkan hasil
                    col1, col2, col3 = st.columns(3)
                    
                    with col2:
                        emoji_map = {
                            "senang": "😊",
                            "sedih": "😢",
                            "marah": "😠"
                        }
                        
                        st.markdown(f'''
                        <div class="emotion-box {emotion}">
                            {emoji_map.get(emotion, "🎧")} {emotion.upper()}
                        </div>
                        ''', unsafe_allow_html=True)
                        
                        st.metric("Confidence", f"{confidence:.1f}%")
                    
                    # Bar chart probabilitas
                    st.markdown("### Probabilitas Setiap Emosi")
                    prediction_full = model.predict(
                        scaler.transform(extract_mfcc_features(audio_data, sr).reshape(1, -1)).reshape(1, 40, 1),
                        verbose=0
                    )[0]
                    
                    prob_df = {
                        "Emosi": le.classes_,
                        "Probabilitas": prediction_full * 100
                    }
                    st.bar_chart(prob_df, x="Emosi", y="Probabilitas")

# TAB 2: Record Audio
with tab2:
    st.markdown("### Rekam Audio Langsung")
    st.info("🎤 Klik tombol di bawah untuk mulai merekam. Klik lagi untuk berhenti.")
    
    # Audio recorder
    audio_bytes = audio_recorder(
        text="Klik untuk merekam",
        recording_color="#FF4B4B",
        neutral_color="#6B6B6B",
        icon_name="microphone",
        icon_size="3x"
    )
    
    if audio_bytes:
        st.audio(audio_bytes, format="audio/wav")
        
        # Tombol analisis
        if st.button("🔍 Analisis Emosi", key="analyze_record"):
            with st.spinner("Menganalisis audio..."):
                # Simpan ke temporary file
                with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp_file:
                    tmp_file.write(audio_bytes)
                    tmp_file_path = tmp_file.name
                
                try:
                    # Load audio
                    audio_data, sr = librosa.load(tmp_file_path, sr=None)
                    
                    # Prediksi
                    emotion, confidence = predict_emotion(audio_data, sr)
                    
                    if emotion:
                        st.success("✅ Analisis selesai!")
                        
                        # Tampilkan hasil
                        col1, col2, col3 = st.columns(3)
                        
                        with col2:
                            emoji_map = {
                                "senang": "😊",
                                "sedih": "😢",
                                "marah": "😠"
                            }
                            
                            st.markdown(f'''
                            <div class="emotion-box {emotion}">
                                {emoji_map.get(emotion, "🎧")} {emotion.upper()}
                            </div>
                            ''', unsafe_allow_html=True)
                            
                            st.metric("Confidence", f"{confidence:.1f}%")
                        
                        # Bar chart probabilitas
                        st.markdown("### Probabilitas Setiap Emosi")
                        prediction_full = model.predict(
                            scaler.transform(extract_mfcc_features(audio_data, sr).reshape(1, -1)).reshape(1, 40, 1),
                            verbose=0
                        )[0]
                        
                        prob_df = {
                            "Emosi": le.classes_,
                            "Probabilitas": prediction_full * 100
                        }
                        st.bar_chart(prob_df, x="Emosi", y="Probabilitas")
                
                finally:
                    # Hapus temporary file
                    if os.path.exists(tmp_file_path):
                        os.remove(tmp_file_path)

# ======================================
# SIDEBAR - INFO
# ======================================
with st.sidebar:
    st.markdown("## ℹ️ Tentang Aplikasi")
    st.markdown("""
    Aplikasi ini menggunakan **CNN (Convolutional Neural Network)** 
    untuk mengklasifikasikan emosi dari audio.
    
    ### 🎯 Emosi yang Terdeteksi:
    - 😊 **Senang**
    - 😢 **Sedih**
    - 😠 **Marah**
    
    ### 🔧 Teknologi:
    - MFCC (Mel-Frequency Cepstral Coefficients)
    - TensorFlow/Keras
    - Streamlit
    
    ### 📊 Model Info:
    - Arsitektur: 2-layer Conv1D
    - Input: 40 MFCC features
    - Output: 3 classes
    """)
    
    st.markdown("---")
    st.markdown("**Kelompok 35 - Deep Learning**")
