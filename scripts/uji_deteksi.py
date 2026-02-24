import os
import librosa
import numpy as np
import tensorflow as tf
from pathlib import Path

def prediksi_sirene(file_path, model_path="models/siren_classifier_model.h5"):
    """
    Melakukan klasifikasi pada 1 file audio.
    """
    if not os.path.exists(model_path):
        # Fallback to current dir
        if os.path.exists("siren_classifier_model.h5"):
            model_path = "siren_classifier_model.h5"
        else:
            print(f"Eror: Model tidak ditemukan di {model_path}. Latih model terlebih dahulu!")
            return

    try:
        model = tf.keras.models.load_model(model_path)
        
        # Load & Preprocess (Triple-Feature: MFCC + Delta + Delta²)
        audio, sr = librosa.load(file_path, sr=16000, res_type='kaiser_fast')
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
        delta = librosa.feature.delta(mfcc)
        delta2 = librosa.feature.delta(mfcc, order=2)
        mfccs = np.concatenate((mfcc, delta, delta2), axis=0)
        
        # Penyeragaman panjang (94 frames = 3.0 Detik)
        max_pad = 94
        if mfccs.shape[1] > max_pad:
            mfccs = mfccs[:, :max_pad]
        else:
            pad_width = max_pad - mfccs.shape[1]
            mfccs = np.pad(mfccs, pad_width=((0, 0), (0, pad_width)), mode='constant')
            
        # Normalisasi
        scaling_path = "data/features/scaling_info.npy"
        if os.path.exists(scaling_path):
            s_mean, s_std = np.load(scaling_path)
            mfccs = (mfccs - s_mean) / (s_std + 1e-8)
        
        # Reshape untuk input CNN (120 fitur = Triple-Feature)
        X = mfccs.reshape(1, 120, 94, 1)
        
        # Prediksi
        prediksi = model.predict(X, verbose=0)
        kelas_idx = np.argmax(prediksi)
        skor = np.max(prediksi) * 100
        
        kategori = ["Ambulans", "Polisi", "Damkar", "Noise (Bukan Sirene)"]
        
        print(f"\n" + "="*30)
        print(f"HASIL DETEKSI: {kategori[kelas_idx]}")
        print(f"Keyakinan: {skor:.2f}%")
        print("="*30)
        
    except Exception as e:
        print(f"Gagal melakukan deteksi: {e}")

if __name__ == "__main__":
    file_uji = input("Masukkan path file audio (.wav) untuk diuji: ")
    if os.path.exists(file_uji):
        prediksi_sirene(file_uji)
    else:
        print("File tidak ditemukan.")
