import os
import librosa
import numpy as np
from pathlib import Path
from tqdm import tqdm

def ekstrak_mfcc(file_path, n_mfcc=40, max_pad_len=94):
    """
    Mengekstrak fitur MFCC dari file audio.
    """
    try:
        # Load audio dengan parameter konstan
        audio, sample_rate = librosa.load(file_path, sr=16000, res_type='kaiser_fast')
        # Ekstraksi Triple-Feature (MFCC + Delta + Delta-Delta)
        # Memberikan detail 'perubahan nada' yang sangat tajam bagi AI
        mfcc = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=n_mfcc)
        delta = librosa.feature.delta(mfcc)
        delta2 = librosa.feature.delta(mfcc, order=2)
        mfccs = np.concatenate((mfcc, delta, delta2), axis=0) # Total 120 fitur
        
        # Penyeragaman panjang ke 3.0 detik untuk SUPREME SYNC
        # 3.0 detik * 16000 SR = 48000 samples. 48000 / 512 hop = 93.75 -> 94 frames.
        max_pad_len = 94
        if mfccs.shape[1] > max_pad_len:
            mfccs = mfccs[:, :max_pad_len]
        else:
            pad_width = max_pad_len - mfccs.shape[1]
            mfccs = np.pad(mfccs, pad_width=((0, 0), (0, pad_width)), mode='constant')
            
        return mfccs
    except Exception as e:
        print(f"Eror saat memproses {file_path}: {e}")
        return None

def buat_dataset_fitur():
    X = []
    y = []
    
    # Kategori: ambulans, polisi, damkar, noise
    # Kita gunakan folder data/augmented (yang sudah ada noise-nya) dan data/processed (untuk noise kontrol)
    categories = {
        "ambulance": 0,
        "police": 1,
        "fire": 2,
        "noise": 3
    }
    
    # Proses data sirene yang sudah di-augmentasi
    base_aug = Path("data/augmented")
    if base_aug.exists():
        for category, label in categories.items():
            cat_path = base_aug / category
            if cat_path.exists():
                print(f"Mengekstrak fitur untuk {category}...")
                for audio_file in tqdm(list(cat_path.glob("*.wav"))):
                    feature = ekstrak_mfcc(str(audio_file))
                    if feature is not None:
                        X.append(feature)
                        y.append(label)
    
    # Proses noise kontrol dari data/processed
    noise_path = Path("data/processed/noise")
    if noise_path.exists():
        print("Mengekstrak fitur untuk noise (kontrol)...")
        for audio_file in tqdm(list(noise_path.glob("*.wav"))):
            feature = ekstrak_mfcc(str(audio_file))
            if feature is not None:
                X.append(feature)
                y.append(categories["noise"])

    # Simpan dataset
    output_dir = Path("data/features")
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "X_dataset.npy", X)
    np.save(output_dir / "y_labels.npy", y)
    print(f"Dataset berhasil disimpan! Total sampel: {len(X)}")

if __name__ == "__main__":
    buat_dataset_fitur()
