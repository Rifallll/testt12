import os
import sys
import subprocess

def cari_ffmpeg():
    """
    Mencari lokasi ffmpeg.exe secara otomatis.
    """
    # 1. Coba cek di folder proyek sekarang
    proyek_ffmpeg = os.path.join(os.getcwd(), "ffmpeg.exe")
    if os.path.exists(proyek_ffmpeg):
        return proyek_ffmpeg
    
    # 2. Coba cek di folder download spesifik user
    user_download_ffmpeg = r"C:\Users\ASUS\Downloads\ffmpeg\bin\ffmpeg.exe"
    if os.path.exists(user_download_ffmpeg):
        return user_download_ffmpeg

    # 3. Coba cek di PATH (menggunakan 'where' di Windows)
    try:
        res = subprocess.run(["where", "ffmpeg"], capture_output=True, text=True)
        if res.returncode == 0:
            return "ffmpeg" # Sudah ada di PATH
    except:
        pass
        
    return None

def unduh_audio(query, output_dir, limit=5):
    """
    Mengunduh audio dari YouTube dengan filter cerdas.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    print(f"\n[CERDAS] Mencari audio murni untuk: {query}...")
    
    ffmpeg_path = cari_ffmpeg()
    
    # Kata kunci terlarang untuk menyaring konten bicara/vlog
    forbidden_keywords = ["vlog", "berita", "news", "kenali", "arti", "makna", "penjelasan", "talking", "podcast", "tutorial"]
    
    # Filter tambahan untuk memastikan hanya SFX murni
    cmd = [
        sys.executable, "-m", "yt_dlp",
        f"ytsearch{limit}:{query}",
        "--extract-audio",
        "--audio-format", "wav",
        "--output", f"{output_dir}/%(title)s.%(ext)s",
        "--no-playlist",
        "--match-filter", f"duration < 45 & !is_live", # Lebih ketat: < 45 detik
        "--add-metadata",
        "--postprocessor-args", "ffmpeg:-ar 16000 -ac 1",
        "--reject-title", "|".join(forbidden_keywords) # Tolak video dengan judul mengandung kata terlarang
    ]
    
    if ffmpeg_path and ffmpeg_path != "ffmpeg":
        cmd.extend(["--ffmpeg-location", ffmpeg_path])
    
    try:
        print(f"   Searching with smart filters...")
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
             # yt-dlp sering memberikan error jika video dilewati (normal)
             pass
        print(f"   [OK] Proses kategori ini selesai.")
    except Exception as e:
        print(f"Terjadi kesalahan: {e}")

if __name__ == "__main__":
    # Kriteria pencarian EMAS (Gold Standard): Fokus pada isolasi total
    queries = {
        "ambulance": '"ambulance siren isolated wail loop" OR "sirene ambulans murni sound effect" -talking -music -vlog',
        "police": '"pure police siren yelp isolated sfx" OR "suara sirine polisi bersih" -talking -vlog -news',
        "fire": '"firetruck siren mechanical manual isolated" OR "sirine damkar murni sfx" -talking -news -vlog',
        "noise": '"pure street traffic noise indonesia" OR "human talking conversation sfx" OR "crowd chatter noise" -music'
    }
    
    for category, query in queries.items():
        path = os.path.join("data", "raw", category)
        limit = 25 if category == "noise" else 15
        unduh_audio(query, path, limit=limit) 
