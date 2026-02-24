import os
import librosa
import soundfile as sf
import numpy as np
from audiomentations import Compose, AddBackgroundNoise, PolarityInversion, TimeStretch
from pathlib import Path

def buat_augmentasi(noise_path):
    """
    Membuat fungsi augmentasi yang mencampur suara latar (noise).
    """
    return Compose([
        AddBackgroundNoise(sounds_path=noise_path, min_snr_db=-3, max_snr_db=10, p=1.0),
        PolarityInversion(p=0.5),
        TimeStretch(min_rate=0.8, max_rate=1.2, p=0.5),
    ])

def augmentasi_dataset():
    noise_dir = "data/processed/noise"
    base_processed = Path("data/processed")
    target_augmented = Path("data/augmented")
    
    if not os.path.exists(noise_dir) or not any(Path(noise_dir).glob("*.wav")):
        print("Peringatan: Folder noise kosong atau tidak ditemukan. Augmentasi latar belakang akan dilewati.")
        augmenter = Compose([PolarityInversion(p=0.5), TimeStretch(min_rate=0.9, max_rate=1.1, p=0.5)])
    else:
        augmenter = buat_augmentasi(noise_dir)

    for category_dir in base_processed.iterdir():
        if category_dir.is_dir() and category_dir.name != "noise":
            print(f"Meng-augmentasi kategori: {category_dir.name}")
            target_dir = target_augmented / category_dir.name
            target_dir.mkdir(parents=True, exist_ok=True)
            
            for audio_file in category_dir.glob("*.wav"):
                # Load audio
                y, sr = librosa.load(str(audio_file), sr=16000)
                
                # Tambahkan augmentasi (buat 2 variasi per file)
                for i in range(2):
                    y_aug = augmenter(samples=y, sample_rate=sr)
                    output_file = target_dir / f"aug_{i}_{audio_file.name}"
                    sf.write(str(output_file), y_aug, sr)
                    print(f"  Sudah di-augmentasi: {output_file.name}")

if __name__ == "__main__":
    augmentasi_dataset()
