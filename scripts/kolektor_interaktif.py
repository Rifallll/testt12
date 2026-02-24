import os
import numpy as np
import librosa
import librosa.display
import tensorflow as tf
import sounddevice as sd
import soundfile as sf
import threading
import time
import customtkinter as ctk
from datetime import datetime
from collections import deque
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# Parameter Global (Supreme Sync 3.0)
SR = 16000
DURATION = 3.0 
CHANNELS = 1
CHUNK_SIZE = 4096 
AUDIO_BUFFER = deque(maxlen=int(SR * DURATION))

def ekstrak_fitur_deteksi(audio, sr=16000):
    try:
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
        delta = librosa.feature.delta(mfcc)
        delta2 = librosa.feature.delta(mfcc, order=2)
        mfccs = np.concatenate((mfcc, delta, delta2), axis=0)
        
        max_pad = 94
        if mfccs.shape[1] > max_pad: mfccs = mfccs[:, :max_pad]
        else:
            pad_width = max_pad - mfccs.shape[1]
            mfccs = np.pad(mfccs, pad_width=((0, 0), (0, pad_width)), mode='constant')
        return mfccs
    except: return None

class InteractiveCollector(ctk.CTk):
    def __init__(self, model_path="models/siren_classifier_model.h5"):
        super().__init__()

        self.title("SirenMaster - Elite Interactive Collector 2.4 SUPREME")
        self.geometry("1100x800")
        self.configure(fg_color="#0a0a0a")

        self.model = None
        self.model_status = "⚠️ MODE MANUAL AKTIF"
        try:
            os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
            if os.path.exists(model_path):
                self.model = tf.keras.models.load_model(model_path)
                # Sinkronisasi 3s = 94 frames
                if self.model.input_shape[2] == 94:
                    self.model_status = "✅ MODEL SUPREME 3S AKTIF"
                else:
                    self.model_status = "❌ MODEL MISMATCH (Latih Ulang!)"
                    self.model = None
            
            scaling_path = "data/features/scaling_info.npy"
            self.s_mean, self.s_std = (None, None)
            if os.path.exists(scaling_path):
                self.s_mean, self.s_std = np.load(scaling_path)
        except: pass
        
        self.kategori = ["AMBULANS", "POLISI", "DAMKAR", "NORMAL"]
        self.is_running = True
        self.auto_pilot_mode = False
        self.auto_target = None
        self.save_counter = 0

        self.setup_ui()
        
        self.monitor_thread = threading.Thread(target=self.start_monitoring, daemon=True)
        self.monitor_thread.start()
        self.live_gui_loop()

    def setup_ui(self):
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self.ctrl_panel = ctk.CTkFrame(self, width=350, fg_color="#1a1a1a", corner_radius=0)
        self.ctrl_panel.grid(row=0, column=0, sticky="nsew")

        ctk.CTkLabel(self.ctrl_panel, text="SUPREME COLLECTOR", font=("Outfit", 22, "bold"), text_color="#3498db").pack(pady=20)
        
        self.auto_switch = ctk.CTkSwitch(self.ctrl_panel, text="MODUS AUTO-PILOT", font=("Outfit", 12, "bold"),
                                         command=self.toggle_auto_pilot, progress_color="#e74c3c")
        self.auto_switch.pack(pady=10)
        
        self.status_label = ctk.CTkLabel(self.ctrl_panel, text="SIAP MENDENGAR (3s)", font=("Outfit", 14), text_color="#2ecc71")
        self.status_label.pack(pady=5)

        self.model_lbl = ctk.CTkLabel(self.ctrl_panel, text=self.model_status, font=("Outfit", 11), text_color="#aaaaaa")
        self.model_lbl.pack(pady=2)

        self.score_bar = ctk.CTkProgressBar(self.ctrl_panel, width=250, height=15)
        self.score_bar.pack(pady=10)
        self.score_bar.set(0)

        self.btn_frame = ctk.CTkFrame(self.ctrl_panel, fg_color="transparent")
        self.btn_frame.pack(pady=15)
        
        self.btns = {}
        for kat in self.kategori:
            btn = ctk.CTkButton(self.btn_frame, text=kat, width=220, height=45,
                                font=("Outfit", 14, "bold"),
                                command=lambda k=kat: self.handle_click(k))
            btn.pack(pady=5)
            self.btns[kat] = btn

        self.btn_stop = ctk.CTkButton(self.ctrl_panel, text="STOP AUTO-CAPTURE", fg_color="#c0392b", width=220, height=45,
                                      state="disabled", command=self.stop_everything)
        self.btn_stop.pack(pady=10)

        self.btn_retrain = ctk.CTkButton(self.ctrl_panel, text="🔥 LATIH ULANG (SUPREME)", fg_color="#27ae60",
                                         width=220, height=50, font=("Outfit", 14, "bold"),
                                         command=self.start_retrain_flow)
        self.btn_retrain.pack(pady=20)

        self.log_info = ctk.CTkLabel(self.ctrl_panel, text="Sistem Anti-Crash: Aktif", font=("Outfit", 10), text_color="#555555")
        self.log_info.pack(side="bottom", pady=20)

        self.viz_panel = ctk.CTkFrame(self, fg_color="#050505", corner_radius=0)
        self.viz_panel.grid(row=0, column=1, sticky="nsew")

        self.fig, self.ax = plt.subplots(figsize=(6, 5), dpi=100)
        self.fig.patch.set_facecolor('#050505')
        self.ax.set_facecolor('#050505')
        
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.viz_panel)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=20, pady=20)

    def safe_config(self, widget, **kwargs):
        """Helper proteksi widget untuk mencegah TclError."""
        try:
            if self.is_running and widget.winfo_exists():
                widget.configure(**kwargs)
        except: pass

    def toggle_auto_pilot(self):
        try:
            self.auto_pilot_mode = self.auto_switch.get()
            if not self.auto_pilot_mode:
                self.stop_everything()
            else:
                self.safe_config(self.status_label, text="PILIH KATEGORI AUTO-SAVE", text_color="#f1c40f")
        except: pass

    def handle_click(self, category):
        if self.auto_pilot_mode:
            self.start_auto_cycle(category)
        else:
            self.save_data_manual(category)

    def start_auto_cycle(self, category):
        self.auto_target = category
        self.safe_config(self.btn_stop, state="normal")
        for k, b in self.btns.items():
            if k == category: self.safe_config(b, state="disabled", fg_color="#e74c3c", text=f"AUTO: {k}")
            else: self.safe_config(b, state="disabled")
        
        self.safe_config(self.status_label, text=f"MODUS AUTO-PILOT AKTIF", text_color="#e74c3c", font=("Outfit", 14, "bold"))
        self.continuous_save_loop()

    def continuous_save_loop(self):
        if self.auto_pilot_mode and self.auto_target:
            self.save_data_manual(self.auto_target, is_auto=True)
            self.after(3000, self.continuous_save_loop)

    def stop_everything(self):
        self.auto_pilot_mode = False
        self.auto_target = None
        try: self.auto_switch.deselect()
        except: pass
        self.safe_config(self.btn_stop, state="disabled")
        for k, b in self.btns.items():
            self.safe_config(b, state="normal", fg_color=ctk.ThemeManager.theme["CTkButton"]["fg_color"], text=k)
        self.reset_recording()

    def live_gui_loop(self):
        if self.is_running:
            try:
                self.update_live_viz()
                self.after(100, self.live_gui_loop)
            except: pass

    def update_live_viz(self):
        try:
            audio = np.array(list(AUDIO_BUFFER))
            if len(audio) < 2048: return
            S = librosa.feature.melspectrogram(y=audio, sr=SR, n_mels=128, hop_length=512)
            S_dB = librosa.power_to_db(S, ref=np.max)
            self.ax.clear()
            librosa.display.specshow(S_dB, sr=SR, hop_length=512, ax=self.ax, cmap='magma')
            title = "AUTO-PILOT ACTIVE" if self.auto_pilot_mode else "SUPREME 3S ANALYZER"
            self.ax.set_title(title, color="#e74c3c" if self.auto_pilot_mode else "#3498db", fontsize=12, fontweight='bold')
            self.ax.axis('off')
            self.canvas.draw()
        except: pass

    def start_monitoring(self):
        def callback(indata, frames, time_info, status):
            AUDIO_BUFFER.extend(indata[:, 0])
        try:
            with sd.InputStream(channels=1, samplerate=SR, callback=callback, blocksize=4096):
                while self.is_running:
                    if self.model and len(AUDIO_BUFFER) >= AUDIO_BUFFER.maxlen:
                        audio_snap = np.array(list(AUDIO_BUFFER))
                        feat = ekstrak_fitur_deteksi(audio_snap)
                        if feat is not None:
                            if self.s_mean is not None:
                                feat = (feat - self.s_mean) / (self.s_std + 1e-8)
                            X = feat.reshape(1, 120, 94, 1) # 3.0s/94 frames standar Supreme
                            pred = self.model.predict(X, verbose=0)[0]
                            try:
                                if self.is_running: self.score_bar.set(np.max(pred))
                            except: pass
                    time.sleep(0.5)
        except: pass

    def save_data_manual(self, category, is_auto=False):
        try:
            audio_to_save = np.array(list(AUDIO_BUFFER))
            if len(audio_to_save) < SR * 2.8: return

            cat_map = {"AMBULANS":"ambulance", "POLISI":"police", "DAMKAR":"fire", "NORMAL":"noise"}
            cat_folder = cat_map.get(category, "noise")
            target_dir = Path(f"data/raw/{cat_folder}")
            target_dir.mkdir(parents=True, exist_ok=True)
            
            stft = librosa.stft(audio_to_save)
            mag, _ = librosa.magphase(stft)
            clean_audio = librosa.istft(stft * (mag > np.median(mag)*2.5))

            prefix = "auto" if is_auto else "manual"
            filename = f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.wav"
            sf.write(str(target_dir / filename), clean_audio, SR)
            
            with open("data/raw/data_log.csv", "a") as f:
                f.write(f"{datetime.now()},{filename},{cat_folder},{prefix}_collector\n")
                
            self.save_counter += 1
            try: self.bell()
            except: pass
            
            self.safe_config(self.status_label, text=f"DATA TERIMA ({self.save_counter}) ✅", text_color="#2ecc71")
            self.safe_config(self.log_info, text=f"File: {cat_folder}/{filename}", text_color="#2ecc71")
            
            if not is_auto:
                self.after(1500, self.reset_recording)
        except: pass

    def reset_recording(self):
        if self.is_running and not self.auto_pilot_mode:
            self.safe_config(self.status_label, text="SIAP MENDENGAR (3s)", text_color="#2ecc71", font=("Outfit", 14))
            try: self.score_bar.set(0)
            except: pass

    def start_retrain_flow(self):
        self.safe_config(self.btn_retrain, state="disabled", text="⚠️ RETRAINING...")
        threading.Thread(target=self.run_pipeline_bg, daemon=True).start()

    def run_pipeline_bg(self):
        try:
            os.system("python scripts/pembersihan.py")
            os.system("python scripts/ekstraksi_fitur.py")
            os.system("python scripts/latih_model.py")
            # Reload Model
            try:
                if os.path.exists("models/siren_classifier_model.h5"):
                    self.model = tf.keras.models.load_model("models/siren_classifier_model.h5")
                    self.safe_config(self.model_lbl, text="✅ MODEL SUPREME AKTIF", text_color="#2ecc71")
            except: pass
            self.safe_config(self.log_info, text="✅ UPGRADE SUKSES!", text_color="#2ecc71")
        except: pass
        finally:
            self.after(0, lambda: self.safe_config(self.btn_retrain, state="normal", text="🔥 LATIH ULANG (SUPREME)"))

    def on_closing(self):
        self.is_running = False
        self.destroy()

if __name__ == "__main__":
    try:
        app = InteractiveCollector()
        app.protocol("WM_DELETE_WINDOW", app.on_closing)
        app.mainloop()
    except KeyboardInterrupt: pass
