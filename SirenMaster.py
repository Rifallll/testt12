import os
import shutil

def check_status():
    status = {}
    # 1. Pengumpulan (Cek raw data)
    raw_dirs = ["ambulance", "police", "fire", "noise"]
    has_raw = all([os.path.exists(f"data/raw/{d}") and len(os.listdir(f"data/raw/{d}")) > 0 for d in raw_dirs])
    status[1] = "[SUDAH]" if has_raw else "[BELUM]"
    
    # 2. Proses (Cek processed data)
    has_processed = os.path.exists("data/processed") and len(os.listdir("data/processed")) > 0
    status[2] = "[SUDAH]" if has_processed else "[BELUM]"
    
    # 3. Augmentasi
    has_augmented = os.path.exists("data/augmented") and len(os.listdir("data/augmented")) > 0
    status[3] = "[SUDAH]" if has_augmented else "[BELUM]"
    
    # 4. Ekstraksi (Cek .npy)
    has_features = os.path.exists("data/features/X_dataset.npy") or os.path.exists("X_dataset.npy")
    status[4] = "[SUDAH]" if has_features else "[BELUM]"
    
    # 5. Latih (Cek .h5)
    has_model = os.path.exists("models/siren_classifier_model.h5") or os.path.exists("siren_classifier_model.h5")
    status[5] = "[SUDAH]" if has_model else "[BELUM]"
    
    # 6. Check for new data (Human-in-the-loop flag)
    raw_files = sum([len(files) for r, d, files in os.walk("data/raw")])
    proc_files = sum([len(files) for r, d, files in os.walk("data/processed")])
    status['new_data'] = raw_files > proc_files
    
    return status

def otonom_diagnostik():
    """
    Sistem Deteksi & Perbaikan Mandiri (Self-Healing).
    """
    print("\n[OTONOM] Memulai pemeriksaan kesehatan sistem...")
    perbaikan = False
    
    # 1. Cek Folder Dasar
    folders = ["data/raw", "data/processed", "data/augmented", "data/features", "models", "scripts", "laporan"]
    for f in folders:
        if not os.path.exists(f):
            os.makedirs(f, exist_ok=True)
            print(f"  - FIXED: Membuat folder {f} yang hilang.")
            perbaikan = True
            
    # 2. Cek Sinkronisasi Raw vs Processed
    raw_files = sum([len(files) for r, d, files in os.walk("data/raw")])
    proc_files = sum([len(files) for r, d, files in os.walk("data/processed")])
    if raw_files > proc_files:
        print(f"  - SMART: Terdeteksi {raw_files - proc_files} data baru belum diproses.")
        print("    Sistem merekomendasikan menjalankan Menu [2] dan [4].")
        
    if not perbaikan:
        print("  - STATUS: Semua komponen sistem dalam kondisi SEHAT.")
    else:
        print("  - STATUS: Perbaikan mandiri selesai dilakukan.")
    
    input("\nTekan ENTER untuk kembali...")

def tampilkan_menu():
    st = check_status()
    os.system('cls' if os.name == 'nt' else 'clear')
    print("\n" + "╔" + "═"*54 + "╗")
    print("║   SIRENMASTER INDONESIA - DASBOR RISET AI CERDAS     ║")
    print("╠" + "═"*54 + "╣")
    
    if st.get('new_data'):
        print("║   🔥 >>> !!! DATA BARU TERSEDIA (BELUM DILATIH) !!!  ║")
        print("╠" + "═"*54 + "╣")
        
    print(f"║ 1. [PENGUMPULAN] Unduh Data YouTube        {st[1]}    ║")
    print(f"║ 2. [PROSES] Bersihkan & Normalisasi Audio  {st[2]}    ║")
    print(f"║ 3. [PROSES] Augmentasi (Tambah Noise)      {st[3]}    ║")
    print(f"║ 4. [FITUR] Ekstraksi MFCC (Ubah ke Tabel)  {st[4]}    ║")
    print(f"║ 5. [LATIH] Latih Model AI (Deep Learning)  {st[5]}    ║")
    print(f"║ 6. [VISUALISASI] Grafik Skripsi (Spectrogram)        ║")
    print(f"║ 7. [UJI] Tes Suara Sirene (Uji Model)                ║")
    print(f"║ 8. [LAPORAN] Ringkasan Statistik Dataset             ║")
    print(f"║ 9. [CERDAS] Monitor Live (Deteksi Otomatis)         ║")
    print(f"║ 10. [ULTRA] Smartwatch Simulator (Wearable GUI)    ║")
    print(f"║ 11. [KOLEKTOR] Pengumpul Data Interaktif (Manual)  ║")
    print(f"║ A. [AUDIT] Audit Kualitas Data (Deteksi Rusak)     ║")
    print(f"║ T. [TINYML] Ekspor Model ke Gelang (Pkt. Keras)    ║")
    print(f"║ D. [OTONOM] Diagnostik & Perbaikan Mandiri         ║")
    print("║ 0. Keluar                                            ║")
    print("╚" + "═"*54 + "╝")
    print("\n[INFO] Status [SUDAH] berarti tahap tersebut telah selesai.")

def jalankan_skrip(nama_skrip):
    path = os.path.join("scripts", nama_skrip)
    print(f"\n" + "═"*56)
    print(f"  RUNNING: {nama_skrip}")
    print("═"*56 + "\n")
    try:
        # Gunakan subprocess jika ingin kontrol lebih (tapi os.system cukup untuk sekarang dengan penanganan interrupt)
        os.system(f"python {path}")
    except KeyboardInterrupt:
        print("\n\n[INFO] Proses dihentikan paksa oleh pengguna.")
    except Exception as e:
        print(f"\n\n[ERROR] Gagal menjalankan skrip: {e}")
        
    print("\n" + "═"*56)
    input("  Tekan ENTER untuk kembali ke Menu...")

def main():
    try:
        while True:
            tampilkan_menu()
            try:
                pilihan = input("\nPilih menu (0-11/A/T/D): ")
            except EOFError:
                break
            
            if pilihan == "1": jalankan_skrip("unduh_sampel.py")
            elif pilihan == "2": jalankan_skrip("pembersihan.py")
            elif pilihan == "3": jalankan_skrip("augmentasi.py")
            elif pilihan == "4": jalankan_skrip("ekstraksi_fitur.py")
            elif pilihan == "5": jalankan_skrip("latih_model.py")
            elif pilihan == "6": jalankan_skrip("visualisasi.py")
            elif pilihan == "7": jalankan_skrip("uji_deteksi.py")
            elif pilihan == "8": jalankan_skrip("laporan_otomatis.py")
            elif pilihan == "9": jalankan_skrip("monitor_langsung.py")
            elif pilihan == "10": jalankan_skrip("simulator_watch.py")
            elif pilihan == "11": jalankan_skrip("kolektor_interaktif.py")
            elif pilihan.upper() == "A": jalankan_skrip("audit_kualitas.py")
            elif pilihan.upper() == "T": jalankan_skrip("export_tflite.py")
            elif pilihan.upper() == "D": otonom_diagnostik()
            elif pilihan == "0":
                print("\nTerima kasih! Semoga sukses sidangnya! 🎓")
                break
            else:
                print("Pilihan tidak valid.")
    except KeyboardInterrupt:
        print("\n\nSirenMaster dihentikan. Sampai jumpa! 👋")

if __name__ == "__main__":
    main()
