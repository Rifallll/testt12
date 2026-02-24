import os
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

def buat_visualisasi(audio_path, output_dir):
    """
    Membuat plot Waveform dan Spectrogram.
    """
    nama_file = Path(audio_path).stem
    y, sr = librosa.load(audio_path, sr=16000)
    
    plt.figure(figsize=(12, 8))
    
    # 1. Waveform
    plt.subplot(2, 1, 1)
    librosa.display.waveshow(y, sr=sr)
    plt.title(f'Waveform: {nama_file}')
    plt.xlabel('Waktu (detik)')
    plt.ylabel('Amplitudo')

    # 2. Spectrogram
    plt.subplot(2, 1, 2)
    D = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
    librosa.display.specshow(D, y_axis='log', x_axis='time', sr=sr)
    plt.colorbar(format='%+2.0f dB')
    plt.title(f'Spectrogram: {nama_file}')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"visual_{nama_file}.png"))
    plt.close()
    print(f"  Visualisasi disimpan: visual_{nama_file}.png")

def proses_visualisasi_sampel():
    base_processed = Path("data/processed")
    output_dir = Path("laporan/visualisasi")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("Membuat visualisasi sampel untuk skripsi...")
    
    # Ambil 1 sampel dari tiap kategori di folder processed
    for category_dir in base_processed.iterdir():
        if category_dir.is_dir():
            files = list(category_dir.glob("*.wav"))
            if files:
                buat_visualisasi(str(files[0]), str(output_dir))

if __name__ == "__main__":
    proses_visualisasi_sampel()
