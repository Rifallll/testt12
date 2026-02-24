import tensorflow as tf
import os

def ekspor_ke_tflite(model_path="models/siren_classifier_model.h5"):
    """
    Mengubah model berat (.h5) menjadi model ringan (.tflite) untuk gelang getar.
    """
    if not os.path.exists(model_path):
        print(f"Error: Model {model_path} tidak ditemukan!")
        return

    print(f"\n[HARDWARE] Mengonversi model {model_path} ke format TinyML (.tflite)...")
    
    try:
        # 1. Load Model
        model = tf.keras.models.load_model(model_path)
        
        # 2. Konversi ke TFLite
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        
        # Optimasi Opsional (Quantization agar lebih ringan di ESP32/Arduino)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        
        tflite_model = converter.convert()
        
        # 3. Simpan
        output_path = "models/siren_classifier_tiny.tflite"
        with open(output_path, "wb") as f:
            f.write(tflite_model)
            
        print(f"BERHASIL: Model TinyML disimpan di: {output_path}")
        print("Model ini sekarang siap dimasukkan ke dalam hardware gelang getar Anda!")
    except Exception as e:
        print(f"Gagal konversi: {e}")

if __name__ == "__main__":
    ekspor_ke_tflite()
