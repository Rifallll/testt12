import os

# Matikan Optimasi OneDNN untuk menghindari error DLL di Windows
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

def muat_data():
    X_path = "data/features/X_dataset.npy"
    y_path = "data/features/y_labels.npy"
    
    if not os.path.exists(X_path): X_path = "X_dataset.npy"
    if not os.path.exists(y_path): y_path = "y_labels.npy"
    
    X = np.load(X_path)
    y = np.load(y_path)
    
    # Normalisasi Standar (Z-Score)
    X_mean = X.mean()
    X_std = X.std()
    X = (X - X_mean) / (X_std + 1e-8)
    
    # Simpan info scaling (Mean & Std) untuk sinkronisasi live monitor
    np.save("data/features/scaling_info.npy", np.array([X_mean, X_std]))
    
    # Reshape ke (Sample, Features, Frames, 1)
    # Frames = 94 untuk durasi 3.0 detik (STANDAR SUPREME)
    X = X.reshape(X.shape[0], X.shape[1], 94, 1)
    return X, y

def buat_model(input_shape, num_classes):
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), padding='same', input_shape=input_shape),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        
        layers.Conv2D(64, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        
        layers.Conv2D(128, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.SpatialDropout2D(0.2),
        layers.MaxPooling2D((2, 2)),
        
        layers.Flatten(),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    return model

def latih():
    try:
        X, y = muat_data()
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        input_shape = (X.shape[1], X.shape[2], 1)
        num_classes = 4
        
        model_path = "models/siren_classifier_model.h5"
        if os.path.exists(model_path):
            try:
                print(">>> Memeriksa kompatibilitas model lama...")
                temp_model = tf.keras.models.load_model(model_path)
                if temp_model.input_shape[2] == 94:
                    print(">>> Model kompatibel 3s. Melakukan FINE-TUNING...")
                    model = temp_model
                    optimizer = tf.keras.optimizers.Adam(learning_rate=0.0001)
                else:
                    print(">>> Ukuran tidak cocok. Membuat model SUPREME 3S baru...")
                    model = buat_model(input_shape, num_classes)
                    optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)
            except:
                model = buat_model(input_shape, num_classes)
                optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)
        else:
            model = buat_model(input_shape, num_classes)
            optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)

        model.compile(optimizer=optimizer, loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        
        # Auto-Balancing
        from sklearn.utils import class_weight
        weights = class_weight.compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
        dict_weights = dict(enumerate(weights))
        
        callbacks = [
            tf.keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=8, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3)
        ]
        
        model.fit(X_train, y_train, epochs=30, validation_data=(X_test, y_test),
                  batch_size=32, class_weight=dict_weights, callbacks=callbacks, verbose=2)
        
        os.makedirs("models", exist_ok=True)
        model.save(model_path)
        print(f"Model SUPREME 3S berhasil disimpan di: {model_path}")
        
    except Exception as e:
        print(f"Terjadi kesalahan: {e}")

if __name__ == "__main__":
    latih()
