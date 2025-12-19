# metricas.py mejorado
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, precision_score, recall_score, f1_score
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from glob import glob

# ==========================
# CONFIGURACIÓN
# ==========================
IMG_HEIGHT, IMG_WIDTH = 96, 96
NUM_CLASSES = 8   # Solo 8 emociones reales (0–7)
val_img_dir = "data/val_set/val_set/images"
val_ann_dir = "data/val_set/val_set/annotations"

# Mapeo de etiquetas
emotion_labels = {
    0: "Neutral",
    1: "Happiness",
    2: "Sadness",
    3: "Surprise",
    4: "Fear",
    5: "Disgust",
    6: "Anger",
    7: "Contempt"
}

# ==========================
# FUNCIÓN PARA CARGAR DATASET
# ==========================
def load_dataset_classification(img_dir, ann_dir):
    images, labels = [], []
    img_files = sorted(glob(os.path.join(img_dir, "*.jpg")))

    if len(img_files) == 0:
        print("⚠️ No se encontraron imágenes en:", img_dir)
        return np.array([]), np.array([])

    print(f"📂 Cargando {len(img_files)} imágenes desde {img_dir}...")

    for img_path in img_files:
        img_name = os.path.basename(img_path).replace(".jpg", "")
        exp_file = os.path.join(ann_dir, img_name + "_exp.npy")

        if not os.path.exists(exp_file):
            continue

        # cargar imagen
        img = image.load_img(img_path, target_size=(IMG_HEIGHT, IMG_WIDTH))
        img_array = image.img_to_array(img) / 255.0

        # cargar etiqueta
        exp_label = int(np.load(exp_file, allow_pickle=True))
        if exp_label > 7:  # solo emociones válidas
            continue

        images.append(img_array)
        labels.append(exp_label)

    return np.array(images), np.array(labels)


# ==========================
# CARGAR DATASET Y MODELO
# ==========================
print("🔄 Cargando dataset de validación (emociones)...")
X_val, y_val = load_dataset_classification(val_img_dir, val_ann_dir)

if X_val.size == 0:
    raise SystemExit("❌ No se pudo cargar el dataset. Revisa las rutas.")

print(f"✅ Validación cargada: {X_val.shape}")

print("📥 Cargando modelo entrenado...")
model = load_model("clasificacion_8clases.h5")
print("✅ Modelo cargado.")


# ==========================
# PREDICCIONES
# ==========================
print("🤖 Generando predicciones...")
y_pred_probs = model.predict(X_val, verbose=1)
y_pred = np.argmax(y_pred_probs, axis=1)


# ==========================
# MÉTRICAS
# ==========================
print("\n📊 Reporte de Clasificación:")
report = classification_report(y_val, y_pred, target_names=list(emotion_labels.values()))
print(report)

# ==========================
# MATRIZ DE CONFUSIÓN
# ==========================
cm = confusion_matrix(y_val, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=list(emotion_labels.values()),
            yticklabels=list(emotion_labels.values()))
plt.xlabel("Predicción")
plt.ylabel("Etiqueta Real")
plt.title("Matriz de Confusión - Validación")
plt.tight_layout()
plt.savefig("matriz_confusion.png")
plt.show()

# ==========================
# GRÁFICAS DE PRECISIÓN / RECALL / F1
# ==========================
precisiones = precision_score(y_val, y_pred, average=None, labels=range(NUM_CLASSES))
recalls = recall_score(y_val, y_pred, average=None, labels=range(NUM_CLASSES))
f1s = f1_score(y_val, y_pred, average=None, labels=range(NUM_CLASSES))

x_labels = list(emotion_labels.values())
x = np.arange(len(x_labels))

plt.figure(figsize=(12,6))
plt.bar(x - 0.2, precisiones, 0.2, label='Precisión')
plt.bar(x, recalls, 0.2, label='Recall')
plt.bar(x + 0.2, f1s, 0.2, label='F1-score')

plt.xticks(x, x_labels, rotation=45)
plt.ylim(0,1)
plt.ylabel("Valor")
plt.title("Métricas por Clase (Validación)")
plt.legend()
plt.tight_layout()
plt.savefig("metricas_por_clase.png")
plt.show()
