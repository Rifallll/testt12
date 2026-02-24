import os
import shutil
from pathlib import Path

def reorganisasi():
    base_sirennet = Path("data/raw/sirennet/sireNNet")
    target_raw = Path("data/raw")
    
    mapping = {
        "ambulance": "ambulance",
        "police": "police",
        "firetruck": "fire",
        "traffic": "noise"
    }
    
    print("Memulai reorganisasi dataset cerdas...")
    
    for src_cat, dest_cat in mapping.items():
        src_dir = base_sirennet / src_cat
        dest_dir = target_raw / dest_cat
        
        if src_dir.exists():
            files = list(src_dir.glob("*.wav"))
            print(f"Memindahkan {len(files)} file dari {src_cat} ke {dest_cat}...")
            
            for f in files:
                shutil.move(str(f), str(dest_dir / f.name))
        else:
            print(f"Peringatan: Folder {src_cat} tidak ditemukan di hasil ekstrak.")
            
    print("\n[SUKSES] Dataset profesional berhasil diintegrasikan!")
    
    # Hapus folder sementara
    try:
        shutil.rmtree("data/raw/sirennet")
    except:
        pass

if __name__ == "__main__":
    reorganisasi()
