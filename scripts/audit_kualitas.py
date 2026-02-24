import os
import librosa
import numpy as np
from pathlib import Path
from tqdm import tqdm

def audit_file(file_path):
    """
    Memeriksa apakah file audio 'sehat' atau 'zonk'.
    """
    try:
        y, sr = librosa.load(file_path, sr=16000)
        
        # 1. Cek Durasi (Min 3.0 detik untuk SUPREME)
        duration = librosa.get_duration(y=y, sr=sr)
        if duration < 3.0:
            return False, "Terlalu pendek (< 3s - Standar Supreme)"
            
        # 2. Cek Kesenyapan (Jika file isinya cuma hening)
        rms = librosa.feature.rms(y=y)
        if np.mean(rms) < 0.01:
            return False, "Terlalu senyap (Zonk)"
            
        # 3. Cek Outlier (Amplitudo ekstrem)
        if np.max(np.abs(y)) < 0.05:
            return False, "Amplitudo terlalu rendah"
            
        return True, "Sehat"
    except Exception as e:
        return False, f"Rusak: {e}"

def jalankan_audit():
    base_raw = Path("data/raw")
    laporan_audit = []
    
    print("\n[AUDIT] Memulai pemeriksaan kualitas dataset...")
    
    categories = [d for d in base_raw.iterdir() if d.is_dir()]
    for category_dir in categories:
        print(f"Mengaudit kategori: {category_dir.name}")
        files = list(category_dir.glob("*.*"))
        
        for f in tqdm(files):
            # Lewati jika bukan audio
            if f.suffix.lower() not in ['.wav', '.mp3', '.webm', '.m4a', '.mp4']:
                continue
                
            is_ok, reason = audit_file(str(f))
            if not is_ok:
                laporan_audit.append(f"{f.name} ({category_dir.name}) -> {reason}")
    
    # Simpan hasil audit
    output_path = Path("laporan/audit_kualitas.txt")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, "w", encoding="utf-8") as f:
        if not laporan_audit:
            f.write("AUDIT SELESAI: Semua data dalam kondisi SEMPURNA.\n")
        else:
            f.write(f"AUDIT SELESAI: Ditemukan {len(laporan_audit)} file bermasalah.\n")
            f.write("Silakan hapus atau ganti file berikut:\n\n")
            for item in laporan_audit:
                f.write(f"- {item}\n")
    
    print(f"\nAudit selesai! Hasil disimpan di: {output_path}")
    if laporan_audit:
        print(f"PERINGATAN: Ditemukan {len(laporan_audit)} file yang bisa merusak akurasi AI.")
    else:
        print("SEMUA DATA BERSIH: Dataset Anda sudah layak masuk kriteria Supreme!")

if __name__ == "__main__":
    jalankan_audit()
