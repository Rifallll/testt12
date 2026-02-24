import os
import numpy as np
import librosa
import tensorflow as tf
import sounddevice as sd
import threading
import time
import customtkinter as ctk
from PIL import Image
from collections import deque

# Parameter Audio (SUPREME 3S SYNC)
SR = 16000
DURATION = 3 
CHUNK_SIZE = 1600 
AUDIO_BUFFER = deque(maxlen=SR * DURATION)
PREDICTION_HISTORY = deque(maxlen=8) # Memori lebih pendek agar lebih responsif

class SmartwatchSimulator(ctk.CTk):
    def __init__(self, model_path="models/siren_classifier_model.h5"):
        super().__init__()

        self.title("SirenMaster - Smartwatch Simulator SUPREME 3.2")
        self.geometry("450x650")
        self.configure(fg_color="#0a0a0a")

        # Load Model
        self.model = None
        try:
            os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
            self.model = tf.keras.models.load_model(model_path)
        except Exception as e:
            print(f"Gagal memuat model: {e}")
            
        scaling_path = "data/features/scaling_info.npy"
        self.s_mean, self.s_std = (None, None)
        if os.path.exists(scaling_path):
            self.s_mean, self.s_std = np.load(scaling_path)
        
        self.kategori = ["AMBULANS", "POLISI", "DAMKAR", "NORMAL"]
        self.colors = {
            "AMBULANS": "#ff3b30", # Red Pro
            "POLISI": "#007aff",   # Blue Pro
            "DAMKAR": "#ff9500",   # Orange Pro
            "NORMAL": "#34c759"    # Green Pro
        }

        self.is_running = True
        self.last_status = "NORMAL"
        self.chunk_counter = 0
        self.current_vol = 0
        
        self.setup_ui()
        
        # Start Listen Thread
        self.listen_thread = threading.Thread(target=self.start_monitoring, daemon=True)
        self.listen_thread.start()

    def safe_config(self, widget, **kwargs):
        try:
            if self.is_running and widget.winfo_exists():
                widget.configure(**kwargs)
        except: pass

    def setup_ui(self):
        # Frame Jam
        self.watch_outer = ctk.CTkFrame(self, width=320, height=320, corner_radius=160, 
                                        fg_color="#1c1c1e", border_width=8, border_color="#3a3a3c")
        self.watch_outer.pack(pady=30)

        # Label Status Utama
        self.status_label = ctk.CTkLabel(self.watch_outer, text="SIAP SIAGA", 
                                         font=("Outfit", 28, "bold"), text_color="white")
        self.status_label.place(relx=0.5, rely=0.4, anchor="center")

        # Score / Confidence
        self.score_label = ctk.CTkLabel(self.watch_outer, text="Mendengarkan...", 
                                        font=("Outfit", 16), text_color="#8e8e93")
        self.score_label.place(relx=0.5, rely=0.55, anchor="center")

        # Volume Meter (Indikator Mikrofon)
        self.vol_bar = ctk.CTkProgressBar(self.watch_outer, width=150, height=6, progress_color="#34c759", fg_color="#3a3a3c")
        self.vol_bar.place(relx=0.5, rely=0.68, anchor="center")
        self.vol_bar.set(0)

        # Haptic Dot
        self.haptic_ind = ctk.CTkFrame(self.watch_outer, width=24, height=24, corner_radius=12, fg_color="#3a3a3c")
        self.haptic_ind.place(relx=0.5, rely=0.8, anchor="center")

        # Diagnostik Panel
        self.diag_panel = ctk.CTkFrame(self, fg_color="#1c1c1e", corner_radius=15)
        self.diag_panel.pack(fill="x", padx=30, pady=10)
        
        self.prob_labels = {}
        for kat in self.kategori:
            lbl = ctk.CTkLabel(self.diag_panel, text=f"{kat}: 0%", font=("Outfit", 11), text_color="#8e8e93")
            lbl.pack(side="left", expand=True, pady=5)
            self.prob_labels[kat] = lbl

        # Info & Button
        ctk.CTkLabel(self, text="Supreme 3S Engine (94 Frames Sync)", font=("Outfit", 12), text_color="#48484a").pack()
        
        self.stop_btn = ctk.CTkButton(self, text="TUTUP SIMULATOR", fg_color="#ff3b30", hover_color="#ff453a",
                                      font=("Outfit", 14, "bold"), height=45, corner_radius=10,
                                      command=self.on_closing)
        self.stop_btn.pack(pady=20, padx=50, fill="x")

    def trigger_haptic_visual(self, color):
        def animate():
            for _ in range(4):
                if not self.is_running: break
                self.safe_config(self.watch_outer, border_color=color)
                self.safe_config(self.haptic_ind, fg_color=color)
                time.sleep(0.1)
                self.safe_config(self.watch_outer, border_color="#3a3a3c")
                self.safe_config(self.haptic_ind, fg_color="#3a3a3c")
                time.sleep(0.1)
        threading.Thread(target=animate, daemon=True).start()

    def start_monitoring(self):
        def callback(indata, frames, time_info, status):
            if not self.is_running: return
            volume_norm = np.linalg.norm(indata) * 10
            self.current_vol = min(1.0, volume_norm)
            
            AUDIO_BUFFER.extend(indata[:, 0])
            self.chunk_counter += 1
            
            # Analisis setiap 0.2 detik (Cepat tapi stabil)
            if self.chunk_counter >= 2 and len(AUDIO_BUFFER) >= (SR * DURATION):
                self.chunk_counter = 0
                audio_array = np.array(list(AUDIO_BUFFER))
                
                # Ekstraksi Supreme (94 frames)
                mfcc = librosa.feature.mfcc(y=audio_array, sr=SR, n_mels=40, n_mfcc=40)
                delta = librosa.feature.delta(mfcc)
                delta2 = librosa.feature.delta(mfcc, order=2)
                mfccs = np.concatenate((mfcc, delta, delta2), axis=0)
                
                max_pad = 94
                if mfccs.shape[1] > max_pad: mfccs = mfccs[:, :max_pad]
                else:
                    pad_width = max_pad - mfccs.shape[1]
                    mfccs = np.pad(mfccs, pad_width=((0, 0), (0, pad_width)), mode='constant')
                
                if self.s_mean is not None:
                    mfccs = (mfccs - self.s_mean) / (self.s_std + 1e-8)
                
                # Prediksi
                X = mfccs.reshape(1, 120, 94, 1)
                if self.model:
                    try:
                        pred = self.model.predict(X, verbose=0)[0]
                        PREDICTION_HISTORY.append(pred)
                        avg_pred = np.mean(list(PREDICTION_HISTORY), axis=0)
                        
                        # Update Diagnostik Probabilitas
                        for i, kat in enumerate(self.kategori):
                            self.safe_config(self.prob_labels[kat], text=f"{kat}: {avg_pred[i]*100:.0f}%")

                        best_idx = np.argmax(avg_pred)
                        score = avg_pred[best_idx]
                        status = self.kategori[best_idx]

                        # SENSITIVITAS TINGGI: Threshold diturunkan ke 40% untuk respon awal
                        if status != "NORMAL" and score > 0.40:
                            self.update_ui_supreme(status, score)
                            if status != self.last_status:
                                self.trigger_haptic_visual(self.colors[status])
                                self.last_status = status
                        else:
                            # Jika dominan Normal atau skor rendah
                            if avg_pred[3] > 0.5:
                                self.update_ui_supreme("NORMAL", avg_pred[3])
                                self.last_status = "NORMAL"
                    except: pass

        # Update Volume Bar secara berkala
        def update_vol_gui():
            while self.is_running:
                try: self.vol_bar.set(self.current_vol)
                except: pass
                time.sleep(0.05)
        threading.Thread(target=update_vol_gui, daemon=True).start()

        try:
            with sd.InputStream(channels=1, callback=callback, samplerate=SR, blocksize=CHUNK_SIZE):
                while self.is_running: time.sleep(0.1)
        except: pass

    def update_ui_supreme(self, status, score):
        color = self.colors[status]
        self.safe_config(self.status_label, text=status, text_color=color)
        self.safe_config(self.score_label, text=f"Keyakinan AI: {score*100:.1f}%")
        if status != "NORMAL":
            self.safe_config(self.watch_outer, border_color=color)
            self.safe_config(self.vol_bar, progress_color=color)
        else:
            self.safe_config(self.watch_outer, border_color="#3a3a3c")
            self.safe_config(self.vol_bar, progress_color="#34c759")

    def on_closing(self):
        self.is_running = False
        self.destroy()

if __name__ == "__main__":
    try:
        app = SmartwatchSimulator()
        app.protocol("WM_DELETE_WINDOW", app.on_closing)
        app.mainloop()
    except: pass
