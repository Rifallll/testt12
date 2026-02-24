import os
import numpy as np
import librosa
import tensorflow as tf
import sounddevice as sd
from plyer import notification
import time
from pathlib import Path
from collections import deque

# Parameter Audio (SUPREME 3S SYNC)
SR = 16000
DURATION = 3  # Jendela 3 detik standar SUPREME
CHUNK_SIZE = 1600  # Input 0.1 detik
AUDIO_BUFFER = deque(maxlen=SR * DURATION)
PREDICTION_HISTORY = deque(maxlen=10) # Memori untuk stabilitas Zero-Flicker
LAST_NOTIFIED_CLASS = None

def kirim_notifikasi(kelas, skor):
    """Mengirim notifikasi desktop Windows."""
    try:
        notification.notify(
            title="⚠️ SIREN TERDETEKSI (SUPREME)!",
            message=f"Jenis: {kelas} (Confidence: {skor:.2f}%)",
            app_name="SirenMaster Indonesia",
            timeout=3
        )
    except: pass

def monitor_live(model_path="models/siren_classifier_model.h5"):
    global LAST_NOTIFIED_CLASS
    
    if not os.path.exists(model_path):
        print(f"Eror: Model tidak ditemukan di {model_path}. Latih model terlebih dahulu!")
        return

    print("\n" + "="*50)
    print("   SIRENMASTER - MODE MONITORING SUPREME 3S")
    print("="*50)
    print(f"Mendengarkan... (Sensor 3 Detik Aktif)")
    
    try:
        model = tf.keras.models.load_model(model_path)
        scaling_path = "data/features/scaling_info.npy"
        s_mean, s_std = (None, None)
        if os.path.exists(scaling_path):
            s_mean, s_std = np.load(scaling_path)

        kategori = ["Ambulans", "Polisi", "Damkar", "Noise (Normal)"]
        chunk_counter = 0
        
        def callback(indata, frames, time_info, status):
            nonlocal chunk_counter
            global LAST_NOTIFIED_CLASS
            if status: print(status)
            
            AUDIO_BUFFER.extend(indata[:, 0])
            chunk_counter += 1
            
            # Analisis setiap 5 chunk (0.5 detik)
            if chunk_counter >= 5 and len(AUDIO_BUFFER) >= (SR * DURATION):
                chunk_counter = 0
                audio_array = np.array(list(AUDIO_BUFFER))
                
                # Ekstraksi Triple-Feature
                mfcc = librosa.feature.mfcc(y=audio_array, sr=SR, n_mfcc=40)
                delta = librosa.feature.delta(mfcc)
                delta2 = librosa.feature.delta(mfcc, order=2)
                mfccs = np.concatenate((mfcc, delta, delta2), axis=0)
                
                # Reshape ke 94 frames (Supreme)
                max_pad = 94
                if mfccs.shape[1] > max_pad: mfccs = mfccs[:, :max_pad]
                else:
                    pad_width = max_pad - mfccs.shape[1]
                    mfccs = np.pad(mfccs, pad_width=((0, 0), (0, pad_width)), mode='constant')
                
                if s_mean is not None:
                    mfccs = (mfccs - s_mean) / (s_std + 1e-8)
                
                # Reshape & Prediksi (94 frames)
                X = mfccs.reshape(1, 120, 94, 1)
                prediksi = model.predict(X, verbose=0)[0]
                PREDICTION_HISTORY.append(prediksi)
                avg_preds = np.mean(list(PREDICTION_HISTORY), axis=0)
                best_class_idx = np.argmax(avg_preds)
                avg_score = avg_preds[best_class_idx] * 100
                current_status = kategori[best_class_idx]
                
                # Threshold Stabilitas
                is_siren = best_class_idx < 3 and avg_preds[best_class_idx] > 0.65
                
                if is_siren:
                    if LAST_NOTIFIED_CLASS is not None and LAST_NOTIFIED_CLASS != current_status:
                        if avg_preds[best_class_idx] < 0.75: current_status = LAST_NOTIFIED_CLASS
                    
                    if current_status != LAST_NOTIFIED_CLASS:
                        print(f"\n[!!!] TERDETEKSI: {current_status} ({avg_score:.2f}%)")
                        kirim_notifikasi(current_status, avg_score)
                        LAST_NOTIFIED_CLASS = current_status
                else:
                    if avg_preds[3] > 0.70:
                        if LAST_NOTIFIED_CLASS is not None:
                            print(f"\nStatus: Kembali Normal...               ")
                            LAST_NOTIFIED_CLASS = None
                        print(f"Status: Mendengar ({avg_preds[3]*100:.1f}%)         ", end="\r")

        with sd.InputStream(channels=1, callback=callback, samplerate=SR, blocksize=CHUNK_SIZE):
            while True: time.sleep(0.1)
                
    except KeyboardInterrupt: print("\nMonitoring dihentikan.")
    except Exception as e: print(f"Terjadi kesalahan: {e}")

if __name__ == "__main__":
    monitor_live()
