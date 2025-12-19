import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.optimizers import Adam
from glob import glob

# ==========================
# CONFIGURACIÓN
# ==========================
IMG_HEIGHT, IMG_WIDTH = 96, 96
val_img_dir = "data/val_set/val_set/images"
val_ann_dir = "data/val_set/val_set/annotations"

# ==========================
# FUNCIÓN PARA CARGAR DATASET DE REGRESIÓN
# ==========================
def load_dataset_regresion(img_dir, ann_dir):
    images, labels = [], []
    img_files = sorted(glob(os.path.join(img_dir, "*.jpg")))

    for img_path in img_files:
        img_name = os.path.basename(img_path).replace(".jpg", "")
        val_file = os.path.join(ann_dir, img_name + "_val.npy")
        aro_file = os.path.join(ann_dir, img_name + "_aro.npy")
        if not os.path.exists(val_file) or not os.path.exists(aro_file):
            continue
        img = image.load_img(img_path, target_size=(IMG_HEIGHT, IMG_WIDTH))
        img_array = image.img_to_array(img) / 255.0
        valence = float(np.load(val_file, allow_pickle=True))
        arousal = float(np.load(aro_file, allow_pickle=True))
        images.append(img_array)
        labels.append([valence, arousal])
    return np.array(images), np.array(labels)

# ==========================
# CARGAR DATASET Y MODELO
# ==========================
print("🔄 Cargando dataset de validación (regresión)...")
X_val, y_val = load_dataset_regresion(val_img_dir, val_ann_dir)
if X_val.size == 0:
    raise SystemExit("❌ No se pudo cargar el dataset. Revisa las rutas.")
print(f"✅ Validación cargada: {X_val.shape}")

print("📥 Cargando modelo entrenado...")
model = load_model("regresion.h5", compile=False)  # <-- Solución al error de carga
model.compile(optimizer=Adam(learning_rate=0.0001), loss="mean_squared_error", metrics=["mae"])
print("✅ Modelo cargado.")

# ==========================
# PREDICCIONES
# ==========================
print("🤖 Generando predicciones...")
y_pred = model.predict(X_val, verbose=1)

# ==========================
# MÉTRICAS DE REGRESIÓN
# ==========================
mse = mean_squared_error(y_val, y_pred)
mae = mean_absolute_error(y_val, y_pred)
r2 = r2_score(y_val, y_pred)

print(f"\n📊 Métricas de Regresión (Valence/Arousal):")
print(f"MSE: {mse:.4f}")
print(f"MAE: {mae:.4f}")
print(f"R²: {r2:.4f}")

# Métricas por componente
for i, name in enumerate(["Valence", "Arousal"]):
    mse_i = mean_squared_error(y_val[:,i], y_pred[:,i])
    mae_i = mean_absolute_error(y_val[:,i], y_pred[:,i])
    r2_i = r2_score(y_val[:,i], y_pred[:,i])
    print(f"\n{name}:")
    print(f"  MSE: {mse_i:.4f}")
    print(f"  MAE: {mae_i:.4f}")
    print(f"  R²: {r2_i:.4f}")

# ==========================
# GRÁFICOS DE DISPERSIÓN
# ==========================
plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
plt.scatter(y_val[:,0], y_pred[:,0], alpha=0.5)
plt.xlabel("Valence Real")
plt.ylabel("Valence Predicho")
plt.title("Valence: Real vs Predicho")
plt.grid(True)

plt.subplot(1,2,2)
plt.scatter(y_val[:,1], y_pred[:,1], alpha=0.5)
plt.xlabel("Arousal Real")
plt.ylabel("Arousal Predicho")
plt.title("Arousal: Real vs Predicho")
plt.grid(True)