import cv2
import numpy as np
import tensorflow as tf
from collections import deque
import matplotlib.pyplot as plt

# ==========================
# CONFIGURACIÓN
# ==========================
IMG_HEIGHT, IMG_WIDTH = 96, 96
SMOOTH_WINDOW = 10  # suavizado temporal (N frames)

# Cargar modelos
model_emotion = tf.keras.models.load_model("clasificacion.h5")
model_va = tf.keras.models.load_model("regresion.h5", compile=False)

# Etiquetas de emociones 
emotion_labels = [
    "Neutral", "Feliz", "Triste", "Sorpresa",
    "Miedo", "Enojo", "Disgusto", "Desprecio"
]

# Buffers para suavizado
emo_history = deque(maxlen=SMOOTH_WINDOW)
val_history = deque(maxlen=SMOOTH_WINDOW)
aro_history = deque(maxlen=SMOOTH_WINDOW)

# Detector de rostros Haarcascade
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# ==========================
# CONFIG PLOT
# ==========================
plt.ion()
fig, ax = plt.subplots()
ax.set_xlim([-1, 1])
ax.set_ylim([-1, 1])
ax.set_xlabel("Valence (Negativo → Positivo)")
ax.set_ylabel("Arousal (Bajo → Alto)")
ax.set_title("Plano Circumplejo de las Emociones")

# Dibujar líneas de referencia
ax.axhline(0, color="gray", linestyle="--", linewidth=0.7)
ax.axvline(0, color="gray", linestyle="--", linewidth=0.7)

# Punto dinámico
point, = ax.plot(0, 0, "ro", markersize=10)

plt.show(block=False)

# ==========================
# VIDEO EN TIEMPO REAL
# ==========================
cap = cv2.VideoCapture(0)
print("🎥 Cámara iniciada... presiona 'q' para salir.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)

    for (x, y, w, h) in faces:
        face = frame[y:y+h, x:x+w]
        face_resized = cv2.resize(face, (IMG_WIDTH, IMG_HEIGHT))
        face_array = face_resized.astype("float32") / 255.0
        face_array = np.expand_dims(face_array, axis=0)

        # ===== Predicciones =====
        # Emoción
        emo_pred = model_emotion.predict(face_array, verbose=0)
        emo_class = np.argmax(emo_pred[0])
        emo_prob = np.max(emo_pred[0])
        emotion = emotion_labels[emo_class]

        # VA
        va_pred = model_va.predict(face_array, verbose=0)[0]
        valence, arousal = float(va_pred[0]), float(va_pred[1])

        # Guardar en históricos
        emo_history.append(emo_class)
        val_history.append(valence)
        aro_history.append(arousal)

        # Promedios suavizados
        smooth_emo = int(np.bincount(emo_history).argmax())  # moda
        smooth_val = np.mean(val_history)
        smooth_aro = np.mean(aro_history)

        # ===== Dibujar en frame =====
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        text = f"{emotion_labels[smooth_emo]} ({emo_prob:.2f})"
        cv2.putText(frame, text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

        va_text = f"Val: {smooth_val:.2f}, Aro: {smooth_aro:.2f}"
        cv2.putText(frame, va_text, (x, y+h+20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,0), 2)

        # ===== Actualizar punto en gráfico =====
        point.set_data([smooth_val], [smooth_aro])  # <-- Cambio: pasar listas
        fig.canvas.draw()
        fig.canvas.flush_events()

    cv2.imshow("Reconocimiento Emociones + VA", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
plt.ioff()
plt.show()
