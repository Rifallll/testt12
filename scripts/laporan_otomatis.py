import os
from pathlib import Path

def hitung_sampel(direktori):
    if not os.path.exists(direktori):
        return 0
    return len(list(Path(direktori).glob("*.wav")))

def buat_laporan():
    base_raw = Path("data/raw")
    base_processed = Path("data/processed")
    base_augmented = Path("data/augmented")
    
    output_path = "laporan/ringkasan_dataset.md"
    os.makedirs("laporan", exist_ok=True)
    
    kategori_labels = {
        "ambulance": "Ambulans",
        "police": "Polisi",
        "fire": "Pemadam Kebakaran",
        "noise": "Noise (Kontrol)"
    }
    
    report = "# Ringkasan Statistik Dataset Sirene\n\n"
    report += "Laporan ini dihasilkan secara otomatis untuk membantu penulisan Bab 3 dan 4 Skripsi.\n\n"
    
    report += "## 1. Distribusi Data Mentah (Raw Data)\n"
    report += "| Kategori | Jumlah Sampel |\n"
    report += "| :--- | :--- |\n"
    for cat, label in kategori_labels.items():
        count = hitung_sampel(base_raw / cat)
        report += f"| {label} | {count} file |\n"
        
    report += "\n## 2. Distribusi Data Setelah Augmentasi\n"
    report += "Data ini digunakan untuk melatih model agar lebih tahan terhadap kebisingan jalanan.\n\n"
    report += "| Kategori | Jumlah Sampel |\n"
    report += "| :--- | :--- |\n"
    for cat, label in kategori_labels.items():
        if cat == "noise":
            count = hitung_sampel(base_processed / cat) # Noise tidak di-aug, langsung dari processed
        else:
            count = hitung_sampel(base_augmented / cat)
        report += f"| {label} | {count} file |\n"
        
    report += "\n## 3. Spesifikasi Teknis\n"
    report += "- **Sample Rate**: 16,000 Hz\n"
    report += "- **Channel**: Mono\n"
    report += "- **Ekstraksi Fitur**: MFCC (40 Koefisien)\n"
    report += "- **Model AI**: Convolutional Neural Network (CNN)\n"
    
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report)
    
    print(f"Laporan berhasil dibuat di: {output_path}")

if __name__ == "__main__":
    buat_laporan()
