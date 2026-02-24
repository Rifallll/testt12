import os
import librosa
import soundfile as sf
import numpy as np
from scipy.signal import wiener
from pathlib import Path

def bersihkan_audio(input_path, output_path, target_sr=16000):
    """
    Membersihkan audio: trim silence, normalisasi, dan resample.
    """
    try:
        # Load audio
        y, sr = librosa.load(input_path, sr=target_sr, mono=True)
        
        # 1. Trim silence (menghilangkan bagian kosong di awal/akhir)
        y_trimmed, _ = librosa.effects.trim(y, top_db=20)
        
        # 2. AUTO-CLEAN (Noise Reduction Otonom)
        # Menggunakan filter Wiener untuk mereduksi noise statis
        y_cleaned = wiener(y_trimmed)
        
        # 3. Normalisasi volume
        y_normalized = librosa.util.normalize(y_cleaned)
        
        # Simpan hasil
        sf.write(output_path, y_normalized, target_sr)
        return True
    except Exception as e:
        print(f"Gagal memproses {input_path}: {e}")
        return False

def proses_semua_kategori():
    base_raw = Path("data/raw")
    base_processed = Path("data/processed")
    
    for category_dir in base_raw.iterdir():
        if category_dir.is_dir():
            print(f"Memproses kategori: {category_dir.name}")
            target_dir = base_processed / category_dir.name
            target_dir.mkdir(parents=True, exist_ok=True)
            
            # Cari semua file audio (webm, m4v, m4a, wav, mp3)
            extensions = ['*.wav', '*.webm', '*.m4a', '*.mp3', '*.m4v']
            for ext in extensions:
                for audio_file in category_dir.glob(ext):
                    # Output selalu .wav untuk konsistensi dataset
                    output_file = target_dir / (audio_file.stem + ".wav")
                    if bersihkan_audio(str(audio_file), str(output_file)):
                        print(f"  Selesai: {audio_file.name} -> {output_file.name}")

if __name__ == "__main__":
    proses_semua_kategori()
