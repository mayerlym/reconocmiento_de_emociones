# regresion.py
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from sklearn.utils import shuffle
from glob import glob

# ==========================
# CONFIGURACIÓN
# ==========================
IMG_HEIGHT, IMG_WIDTH = 96, 96
BATCH_SIZE = 64
EPOCHS = 30
LEARNING_RATE = 0.0001

# Rutas
train_img_dir = "data/train_set/images"
train_ann_dir = "data/train_set/annotations"
val_img_dir = "data/val_set/val_set/images"
val_ann_dir = "data/val_set/val_set/annotations"

print("✅ Configuración lista.")


# ==========================
# FUNCIÓN PARA CARGAR DATASET DE REGRESIÓN
# ==========================
def load_dataset_regresion(img_dir, ann_dir):
    images, labels = [], []
    img_files = sorted(glob(os.path.join(img_dir, "*.jpg")))

    print(f"📂 Cargando {len(img_files)} imágenes desde {img_dir} ...")

    for img_path in img_files:
        img_name = os.path.basename(img_path).replace(".jpg", "")

        val_file = os.path.join(ann_dir, img_name + "_val.npy")
        aro_file = os.path.join(ann_dir, img_name + "_aro.npy")

        # Si faltan anotaciones, saltar
        if not os.path.exists(val_file) or not os.path.exists(aro_file):
            continue

        # cargar imagen
        img = image.load_img(img_path, target_size=(IMG_HEIGHT, IMG_WIDTH))
        img_array = image.img_to_array(img) / 255.0

        # cargar anotaciones
        valence = float(np.load(val_file, allow_pickle=True))
        arousal = float(np.load(aro_file, allow_pickle=True))

        images.append(img_array)
        labels.append([valence, arousal])  # vector con 2 valores

    print(f"✅ Se cargaron {len(images)} imágenes con etiquetas válidas.")
    return np.array(images), np.array(labels)


# ==========================
# CARGA DE TRAIN Y VAL
# ==========================
print("🔄 Cargando dataset de entrenamiento...")
X_train, y_train = load_dataset_regresion(train_img_dir, train_ann_dir)

print("🔄 Cargando dataset de validación...")
X_val, y_val = load_dataset_regresion(val_img_dir, val_ann_dir)

# Mezclar
if len(X_train) > 0:
    X_train, y_train = shuffle(X_train, y_train, random_state=42)

print(f"📊 Train: {X_train.shape}, Val: {X_val.shape}")

if len(X_train) == 0 or len(X_val) == 0:
    raise ValueError("❌ No se cargaron datos. Revisa las rutas de imágenes y anotaciones.")


# ==========================
# MODELO CNN REGRESIÓN
# ==========================
print("🧠 Construyendo el modelo CNN para regresión (valence/arousal)...")

model = Sequential([
    Conv2D(32, (3,3), activation="relu", input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)),
    MaxPooling2D((2,2)),
    Conv2D(64, (3,3), activation="relu"),
    MaxPooling2D((2,2)),
    Conv2D(128, (3,3), activation="relu"),
    MaxPooling2D((2,2)),
    Flatten(),
    Dense(128, activation="relu"),
    Dropout(0.5),
    Dense(2, activation="linear")  # ✅ salida de 2 valores: [valence, arousal]
])

model.compile(optimizer=Adam(learning_rate=LEARNING_RATE),
              loss="mse",   # Error cuadrático medio
              metrics=["mae"])  # Error absoluto medio

print("✅ Modelo compilado.")


# ==========================
# ENTRENAMIENTO
# ==========================
print("🚀 Iniciando entrenamiento...")
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    verbose=1
)

print("🎉 Entrenamiento finalizado.")


# ==========================
# GUARDAR MODELO
# ==========================
model.save("regresion.h5")
print("💾 Modelo guardado como regresion.h5")

