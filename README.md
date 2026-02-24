# SirenMaster Indonesia: Toolkit Skripsi Deteksi Sirene (SUPREME 3.0)

Selamat datang! Ini adalah toolkit AI canggih yang dirancang untuk riset deteksi kendaraan darurat. Versi **SUPREME 3.0** ini membawa stabilitas dan akurasi ke level tertinggi.

## 🌟 Fitur Utama (Supreme Upgrade)

- **Supreme 3.0s Engine**: Menggunakan jendela audio 3.0 detik (94 frames) untuk akurasi mutlak.
- **Auto-Pilot Mode**: Pengumpulan data otomatis tanpa klik manual. Sangat efektif untuk menabung dataset.
- **Smartwatch Simulator**: Antarmuka wearable untuk simulasi deteksi di jam tangan pintar.
- **Anti-Crash Stabilization**: Proteksi UI tingkat tinggi untuk memastikan kelancaran riset.
- **Triple-Feature Engineering**: Menggabungkan MFCC, Delta, dan Delta-Delta untuk sidik jari suara yang sangat tajam.

## 📊 Statistik Riset Terkini

- **Akurasi Pelatihan**: 99.9%
- **Akurasi Validasi**: 96.6% (Sangat Layak untuk Implementasi Lapangan)

## Cara Menggunakan (Dashboard Utama)

Cukup jalankan **SirenMaster.py**:

```bash
python SirenMaster.py
```

## Struktur Proyek Utama

- `SirenMaster.py`: Dashboard Utama.
- `scripts/`: Mesin AI dan Utilitas.
- `data/`: Dataset Audio (Dikelola oleh .gitignore agar tetap ringan).
- `models/`: Model AI (.h5 dan .tflite untuk TinyML).
- `laporan/`: Grafik visiualisasi otomatis untuk naskah skripsi.

## Urutan Eksekusi Skrip

1. **Unduh Data**: Menu [1] (scripts/unduh_sampel.py)
2. **Bersihkan**: Menu [2] (scripts/pembersihan.py)
3. **Augmentasi**: Menu [3] (scripts/augmentasi.py)
4. **Fitur**: Menu [4] (scripts/ekstraksi_fitur.py)
5. **Latih**: Menu [5] (scripts/latih_model.py)
6. **Deteksi Live**: Menu [9] atau [10] (Simulator)

---
*Dibuat untuk memajukan riset AI di Indonesia.* 🎓🛰️🔊
