# Ringkasan Statistik Dataset Sirene

Laporan ini dihasilkan secara otomatis untuk membantu penulisan Bab 3 dan 4 Skripsi.

## 1. Distribusi Data Mentah (Raw Data)
| Kategori | Jumlah Sampel |
| :--- | :--- |
| Ambulans | 400 file |
| Polisi | 454 file |
| Pemadam Kebakaran | 400 file |
| Noise (Kontrol) | 421 file |

## 2. Distribusi Data Setelah Augmentasi
Data ini digunakan untuk melatih model agar lebih tahan terhadap kebisingan jalanan.

| Kategori | Jumlah Sampel |
| :--- | :--- |
| Ambulans | 800 file |
| Polisi | 908 file |
| Pemadam Kebakaran | 800 file |
| Noise (Kontrol) | 421 file |

## 3. Spesifikasi Teknis
- **Sample Rate**: 16,000 Hz
- **Channel**: Mono
- **Ekstraksi Fitur**: MFCC (40 Koefisien)
- **Model AI**: Convolutional Neural Network (CNN)
