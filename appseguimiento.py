# app.py

import streamlit as st
import cv2
import numpy as np
import tensorflow as tf
import tempfile
import os, shutil, time
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase
from collections import Counter, deque
from datetime import datetime
import matplotlib.pyplot as plt
import pandas as pd
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
import mediapipe as mp
import math

# -------------------------
# CONFIGURACIÓN INICIAL
# -------------------------
st.set_page_config(
    page_title="🎮 Estimación de Engagement",
    layout="wide",
    initial_sidebar_state="expanded"
)

IMG_HEIGHT, IMG_WIDTH = 96, 96
SAMPLE_EVERY_N_FRAMES = 5
# Solo los dos tipos solicitados
ROOM_LIST = ["Juego para pensar", "Juego emocionante"]

EMOTION_LABELS = [
    "Neutral", "Feliz", "Triste", "Sorpresa",
    "Miedo", "Enojo", "Disgusto", "Desprecio"
]

# -------------------------
# CABECERA
# -------------------------
st.title("🎮 Estimación de Engagement en Juegos (en tiempo real)")
st.markdown("""
Inicia la cámara, selecciona el **tipo de juego**, presiona **Iniciar sesión** cuando un jugador esté participando, 
y **Detener sesión** cuando termine.  
Luego puedes **generar un reporte PDF** con métricas, gráficas y porcentajes de engagement por tipo de juego.
""")
st.markdown("---")

col1, col2 = st.columns([2, 1])
with col1:
    selected_room = st.selectbox("🎯 Selecciona la sala o tipo de juego", ROOM_LIST)
with col2:
    st.subheader("📊 Sesiones guardadas:")
    if "rooms" not in st.session_state:
        st.session_state["rooms"] = {r: {"sessions": []} for r in ROOM_LIST}
    for r in ROOM_LIST:
        st.write(f"• **{r}**: {len(st.session_state['rooms'][r]['sessions'])} sesiones")

st.markdown("---")

# -------------------------
# FUNCIONES DE ENGAGEMENT (CALIBRADAS)
# -------------------------
def score_arousal_fn(arousal, target, scale=0.5):
    return max(0.0, 1.0 - (abs(arousal - target) / scale))

def score_valence_fn(valence, mode):
    if mode == "positive":
        return (valence + 1.0) / 2.0
    elif mode == "neutral":
        return 1.0 - abs(valence)
    elif mode == "abs":
        return abs(valence)
    else:
        return (valence + 1.0) / 2.0

BASE_EMOTION_WEIGHTS = {
    "Feliz": 0.30, "Sorpresa": 0.25, "Neutral": 0.15,
    "Triste": -0.25, "Enojo": -0.20, "Miedo": -0.10,
    "Disgusto": -0.20, "Desprecio": -0.25
}

def emotion_score_from_raw(raw):
    # raw expected between -0.25..0.30 roughly -> normalize to 0..1 safely
    # clip raw to sensible bounds first, then scale
    r = float(raw)
    r = np.clip(r, -0.3, 0.3)
    return (r + 0.3) / 0.6

def compute_engagement_emotional(valence, arousal, emotion, tipo_juego):
    # configuraciones por tipo de juego (solo dos relevantes)
    if tipo_juego == "Juego para pensar":
        cfg = dict(arousal_target=0.45, valence_mode="neutral", w_a=0.45, w_v=0.20, w_e=0.35)
    elif tipo_juego == "Juego emocionante":
        cfg = dict(arousal_target=0.65, valence_mode="positive", w_a=0.45, w_v=0.20, w_e=0.35)
    else:
        cfg = dict(arousal_target=0.5, valence_mode="positive", w_a=0.5, w_v=0.25, w_e=0.25)

    sa = score_arousal_fn(arousal, cfg["arousal_target"])
    sv = score_valence_fn(valence, cfg["valence_mode"])
    raw_em = BASE_EMOTION_WEIGHTS.get(emotion, 0.0)
    se = emotion_score_from_raw(raw_em)
    e_raw = cfg["w_a"] * sa + cfg["w_v"] * sv + cfg["w_e"] * se
    return float(max(0.0, min(1.0, e_raw)))

# UMBRALES REALISTAS:
# - Bajo: < 0.45
# - Medio: [0.45, 0.75)
# - Alto: >= 0.75
def classify_engagement_level(e):
    if e >= 0.75:
        return "Alto"
    elif e >= 0.45:
        return "Medio"
    else:
        return "Bajo"

# -------------------------
# MEDIAPIPE CONFIG + UTILIDADES OCULARES
# -------------------------
mp_face_mesh = mp.solutions.face_mesh

# Landmarks importantes (puntos MediaPipe que representan ojos)
# Nota: tus índices previos se mantienen; la fórmula se adapta a ellos.
LEFT_EYE_LANDMARKS = [33, 133, 159, 145]     # approx: left-most, right-most, top, bottom (dependiente del mapa)
RIGHT_EYE_LANDMARKS = [362, 263, 386, 374]   # idem

def euclidean_dist(a, b):
    return float(np.linalg.norm(np.array(a) - np.array(b)))

def get_eye_aspect_ratio_from_lm(lm, ids, img_w, img_h):
    """
    EAR estabilizado:
    - vertical: distancia entre top (ids[2]) y bottom (ids[3])
    - horizontal: distancia entre outer (ids[0]) y inner (ids[1])
    - EAR = vertical / (horizontal + eps), luego se normaliza/clampa para evitar valores exagerados.
    """
    try:
        outer = (lm[ids[0]].x * img_w, lm[ids[0]].y * img_h)
        inner = (lm[ids[1]].x * img_w, lm[ids[1]].y * img_h)
        top = (lm[ids[2]].x * img_w, lm[ids[2]].y * img_h)
        bottom = (lm[ids[3]].x * img_w, lm[ids[3]].y * img_h)

        vertical = euclidean_dist(top, bottom)
        horizontal = euclidean_dist(outer, inner) + 1e-6
        ear = vertical / horizontal

        # Normalizar por un factor realista: typical EAR around 0.15-0.35 depending on face; convert to 0..1 scale
        # We'll map EAR in [0.05, 0.45] -> [0,1] linearly, then clip.
        ear_norm = (ear - 0.05) / (0.45 - 0.05)
        ear_norm = float(np.clip(ear_norm, 0.0, 1.0))
        return ear_norm
    except Exception:
        return 0.0

def get_gaze_center_from_lm(lm, img_w, img_h):
    left = np.mean([(lm[i].x * img_w, lm[i].y * img_h) for i in LEFT_EYE_LANDMARKS], axis=0)
    right = np.mean([(lm[i].x * img_w, lm[i].y * img_h) for i in RIGHT_EYE_LANDMARKS], axis=0)
    center = ((left[0] + right[0]) / 2.0, (left[1] + right[1]) / 2.0)
    return center

# -------------------------------------------------------
# MÉTRICAS COGNITIVAS (las que diseñamos — sin conductual)
# -------------------------------------------------------
def compute_cognitive_metrics(gaze_history, screen_w, screen_h):
    """
    Devuelve: fixation, stability, offscreen_score, dispersion
    - Todos normalizados entre 0 y 1.
    - fixation: inversa de desviación estándar normalizada por tamaño de pantalla
    - stability: inversa de velocidad (movimiento medio) normalizada por diagonal
    - dispersion: inversa de distancia media al centro (normalizada por diagonal)
    - offscreen_score: proporción de muestras dentro de pantalla
    """
    if len(gaze_history) < 5:
        return 0.5, 0.5, 0.5, 0.5

    arr = np.array(gaze_history, dtype=float)
    # pantalla diagonal para normalizar movimientos
    diag = math.hypot(screen_w, screen_h) + 1e-6

    # desviaciones (std) normalizadas por dimensiones -> menor std => mayor fijación
    std_x = np.std(arr[:, 0])
    std_y = np.std(arr[:, 1])
    norm_std = (std_x / (screen_w + 1e-6) + std_y / (screen_h + 1e-6)) / 2.0
    fixation = 1.0 - norm_std
    fixation = float(np.clip(fixation, 0.0, 1.0))

    # offscreen ratio: proporción dentro de la pantalla
    inside = np.logical_and.reduce((arr[:, 0] >= 0, arr[:, 0] <= screen_w, arr[:, 1] >= 0, arr[:, 1] <= screen_h))
    prop_inside = float(np.mean(inside))
    offscreen_score = float(np.clip(prop_inside, 0.0, 1.0))

    # stability: movimientos medios entre frames -> menor movimiento = más estabilidad
    diffs = np.abs(np.diff(arr, axis=0))
    mean_move = float(np.mean(np.sqrt(np.sum(diffs ** 2, axis=1)))) if diffs.size else 0.0
    norm_move = mean_move / diag
    stability = 1.0 - norm_move
    stability = float(np.clip(stability, 0.0, 1.0))

    # dispersion: distancia media desde el centro de las muestras (inversa)
    centroid = np.mean(arr, axis=0)
    dists = np.sqrt(((arr - centroid) ** 2).sum(axis=1))
    mean_dist = float(np.mean(dists))
    norm_mean_dist = mean_dist / diag
    dispersion = 1.0 - norm_mean_dist
    dispersion = float(np.clip(dispersion, 0.0, 1.0))

    return fixation, stability, offscreen_score, dispersion

def compute_cognitive_engagement(fixation, stability, offscreen, dispersion):
    # pesos claros y justificables: fixation (máximo impacto), stability, dispersion, offscreen
    cognitive = 0.55 * fixation + 0.20 * stability + 0.15 * dispersion + 0.10 * offscreen
    return float(np.clip(cognitive, 0.0, 1.0))

# Pesos finales por tipo de juego: ahora solo emotion + cognitive
# He ajustado para que sumen 1 y reflejen la naturaleza del juego:
# - Juego para pensar: mayor peso cognitivo
# - Juego emocionante: mayor peso emocional
GAME_WEIGHTS = {
    "Juego para pensar": {"emotion": 0.25, "cognitive": 0.75},
    "Juego emocionante": {"emotion": 0.75, "cognitive": 0.25}
}

def compute_final_engagement(emotional, cognitive, game_type):
    w = GAME_WEIGHTS.get(game_type, {"emotion": 0.5, "cognitive": 0.5})
    return float(np.clip(w["emotion"] * emotional + w["cognitive"] * cognitive, 0.0, 1.0))

# -------------------------
# VIDEO TRANSFORMER (integrado)
# -------------------------
class EmotionTransformer(VideoTransformerBase):
    model_emotion = None
    model_va = None
    face_mesh = None

    def __init__(self):
        # cargar modelos si no cargados
        if EmotionTransformer.model_emotion is None:
            EmotionTransformer.model_emotion = tf.keras.models.load_model("clasificacion.h5")
        if EmotionTransformer.model_va is None:
            EmotionTransformer.model_va = tf.keras.models.load_model("regresion.h5", compile=False)
        if EmotionTransformer.face_mesh is None:
            EmotionTransformer.face_mesh = mp_face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
        # estado de sesión
        self.current_room = None
        self.recording = False
        self.start_time = None
        self.end_time = None
        self.hist = []  # historial de muestras
        self._frame_count = 0
        self.gaze_history = deque(maxlen=60)  # buffer de posiciones de mirada (px coords)

    def start_session(self, game_type: str):
        self.current_room = game_type
        self.recording = True
        self.start_time = datetime.now()
        self.hist = []
        self._frame_count = 0
        self.gaze_history.clear()
        print(f"[INFO] Sesión iniciada: {game_type}")

    def stop_session(self):
        self.recording = False
        self.end_time = datetime.now()
        print(f"[INFO] Sesión detenida: {self.current_room}")

    def transform(self, frame):
        img = frame.to_ndarray(format="bgr24")
        img_h, img_w = img.shape[:2]
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # MediaPipe Face Mesh
        results = EmotionTransformer.face_mesh.process(rgb)

        # pred defaults if not detect
        face_crop = None
        emotion = "Neutral"
        emo_prob = 1.0
        valence = 0.0
        arousal = 0.0

        if results.multi_face_landmarks:
            lm = results.multi_face_landmarks[0].landmark

            # obtener bounding box aproximada desde landmarks
            xs = [p.x for p in lm]
            ys = [p.y for p in lm]
            x_min = int(max(0, min(xs) * img_w - 10))
            x_max = int(min(img_w, max(xs) * img_w + 10))
            y_min = int(max(0, min(ys) * img_h - 10))
            y_max = int(min(img_h, max(ys) * img_h + 10))

            # extraer recorte facial (BGR)
            face_crop = img[y_min:y_max, x_min:x_max]
            if face_crop.size != 0:
                try:
                    face_resized = cv2.resize(face_crop, (IMG_WIDTH, IMG_HEIGHT))
                except Exception:
                    face_resized = cv2.resize(face_crop, (IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_LINEAR)
                arr = np.expand_dims(face_resized.astype("float32") / 255.0, axis=0)

                # predicción emoción (manteniendo tu modelo)
                emo_pred = EmotionTransformer.model_emotion.predict(arr, verbose=0)[0]
                emo_class = int(np.argmax(emo_pred))
                emo_prob = float(np.max(emo_pred))
                emotion = EMOTION_LABELS[emo_class] if emo_class < len(EMOTION_LABELS) else "Neutral"

                # predicción valence/arousal
                va_pred = EmotionTransformer.model_va.predict(arr, verbose=0)[0]
                valence, arousal = float(va_pred[0]), float(va_pred[1])

            # ---------------------------
            # OCULAR: EAR y gaze center
            # ---------------------------
            try:
                ear_l = get_eye_aspect_ratio_from_lm(lm, LEFT_EYE_LANDMARKS, img_w, img_h)
                ear_r = get_eye_aspect_ratio_from_lm(lm, RIGHT_EYE_LANDMARKS, img_w, img_h)
                ear_avg = float(np.clip((ear_l + ear_r) / 2.0, 0.0, 1.0))
            except Exception:
                ear_avg = 0.0

            try:
                gaze_cx, gaze_cy = get_gaze_center_from_lm(lm, img_w, img_h)
            except Exception:
                gaze_cx, gaze_cy = img_w // 2, img_h // 2

            # guardar en histórico de gaze (px)
            self.gaze_history.append((gaze_cx, gaze_cy))

            # ------- calcular métricas cognitivas -----
            fixation, stability, offscreen_score, dispersion = compute_cognitive_metrics(self.gaze_history, img_w, img_h)
            cognitive_eng = compute_cognitive_engagement(fixation, stability, offscreen_score, dispersion)

            # engagement emocional
            game_for_calc = self.current_room if self.current_room else selected_room
            emotional_eng = compute_engagement_emotional(valence, arousal, emotion, game_for_calc)

            # final fusionado por tipo de juego (solo emo + cog)
            final_eng = compute_final_engagement(emotional_eng, cognitive_eng, game_for_calc)

            # aumentar contador de frames y guardar muestra periódica
            self._frame_count += 1
            if self.recording and (self._frame_count % SAMPLE_EVERY_N_FRAMES == 0):
                sample = {
                    "ts": time.time(),
                    # emociones / va
                    "emotion": emotion,
                    "emotion_prob": emo_prob,
                    "valence": valence,
                    "arousal": arousal,
                    # engagement emocional (por tu modelo)
                    "engagement_val": emotional_eng,
                    # engagement por componente cognitiva
                    "engagement_cognitive": cognitive_eng,
                    "engagement_final": final_eng,
                    # ocular
                    "EAR_avg": ear_avg,
                    "fixation": fixation,
                    "stability": stability,
                    "offscreen_score": offscreen_score,
                    "dispersion": dispersion,
                    "gaze_cx": float(gaze_cx),
                    "gaze_cy": float(gaze_cy)
                }
                self.hist.append(sample)

            # -------- dibujar overlays informativos ----------
            # rect facial
            cv2.rectangle(img, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
            # gaze point
            cv2.circle(img, (int(gaze_cx), int(gaze_cy)), 3, (0, 255, 255), -1)
            # textos
            cv2.putText(img, f"{emotion} ({emo_prob:.2f})", (x_min, y_min-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(img, f"V:{valence:.2f} A:{arousal:.2f}", (x_min, y_max+20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 0), 2)
            cv2.putText(img, f"E_em:{emotional_eng:.2f}", (x_min, y_max+40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 200), 2)
            cv2.putText(img, f"E_cog:{cognitive_eng:.2f}", (x_min, y_max+60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 200), 2)
            cv2.putText(img, f"E_final:{final_eng:.2f}", (x_min, y_max+80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 200), 2)

        else:
            # si no hay rostro detected, opcional: vaciar gaze history?
            pass

        return img

# -------------------------
# CÁLCULO DE MÉTRICAS (SESION)
# -------------------------
def safe_mean(arr):
    arr = [a for a in arr if a is not None and not (isinstance(a, float) and np.isnan(a))]
    return float(np.mean(arr)) if arr else 0.0

def compute_session_metrics(hist, start_time, end_time, tipo_juego):
    duration_s = (end_time - start_time).total_seconds() if (start_time and end_time) else 0
    n = len(hist)
    if n == 0:
        return {
            "duration_s": duration_s,
            "n_samples": 0,
            "emotion_counts": {},
            "avg_valence": 0.0,
            "avg_arousal": 0.0,
            "engagement_counts": {"Alto": 0, "Medio": 0, "Bajo": 0},
            "engagement_avg": 0.0,
            "avg_cognitive": 0.0,
            "avg_EAR": 0.0,
            "avg_fixation": 0.0,
            "avg_dispersion": 0.0
        }

    emotions = [h.get("emotion", "Neutral") for h in hist]
    emotion_counts = dict(Counter(emotions))
    avg_valence = safe_mean([h.get("valence", 0.0) for h in hist])
    avg_arousal = safe_mean([h.get("arousal", 0.0) for h in hist])

    # engagement emocional (tu medida)
    emo_eng_vals = [h.get("engagement_val", 0.0) for h in hist]
    emo_eng_avg = safe_mean(emo_eng_vals)

    # engagement final (fusionado)
    final_vals = [h.get("engagement_final", 0.0) for h in hist]
    final_avg = safe_mean(final_vals)

    # engagement componente cognitivo
    cog_vals = [h.get("engagement_cognitive", 0.0) for h in hist]
    cog_avg = safe_mean(cog_vals)

    # engagement levels from final_vals
    eng_levels = [classify_engagement_level(v) for v in final_vals]
    eng_counts = dict(Counter(eng_levels))
    for k in ["Alto", "Medio", "Bajo"]:
        eng_counts.setdefault(k, 0)

    avg_ear = safe_mean([h.get("EAR_avg", 0.0) for h in hist])
    avg_fix = safe_mean([h.get("fixation", 0.0) for h in hist])
    avg_disp = safe_mean([h.get("dispersion", 0.0) for h in hist])

    return {
        "duration_s": duration_s,
        "n_samples": n,
        "emotion_counts": emotion_counts,
        "avg_valence": avg_valence,
        "avg_arousal": avg_arousal,
        "engagement_counts": eng_counts,
        "engagement_avg": final_avg,
        "avg_cognitive": cog_avg,
        "avg_EAR": avg_ear,
        "avg_fixation": avg_fix,
        "avg_dispersion": avg_disp
    }

# -------------------------
# STREAMING Y CONTROLES
# -------------------------
st.markdown("### 🎥 Cámara en tiempo real")
webrtc_ctx = webrtc_streamer(
    key="emotion-stream",
    video_transformer_factory=EmotionTransformer,
    media_stream_constraints={"video": True, "audio": False},
    async_transform=True
)

c1, c2, c3 = st.columns(3)
with c1:
    if st.button("🔴 Iniciar sesión"):
        if webrtc_ctx.video_transformer:
            vt = webrtc_ctx.video_transformer
            vt.start_session(selected_room)
            st.success(f"✅ Sesión iniciada en: {selected_room}")
        else:
            st.warning("Primero inicia la cámara (Start en el recuadro).")

with c2:
    if st.button("⏹️ Detener sesión"):
        if webrtc_ctx.video_transformer and webrtc_ctx.video_transformer.recording:
            vt = webrtc_ctx.video_transformer
            vt.stop_session()
            metrics = compute_session_metrics(vt.hist, vt.start_time, vt.end_time, vt.current_room)
            st.session_state["rooms"][vt.current_room]["sessions"].append({
                "start": vt.start_time,
                "end": vt.end_time,
                "metrics": metrics,
                "raw_hist": vt.hist
            })
            st.success(f"💾 Sesión guardada ({metrics['duration_s']:.1f}s, {metrics['n_samples']} muestras)")

            # Guardar evolución del engagement (imagen) para incluir en PDF
            if len(vt.hist) >= 3:
                try:
                    df = pd.DataFrame(vt.hist).sort_values("ts").reset_index(drop=True)
                    df["t_rel"] = df["ts"] - df["ts"].iloc[0]
                    plt.figure(figsize=(6, 3))
                    plt.plot(df["t_rel"], df["engagement_final"], linewidth=2)
                    plt.xlabel("Tiempo (s)")
                    plt.ylabel("Engagement Final")
                    plt.title(f"Evolución del Engagement - {vt.current_room}")
                    plt.grid(True)
                    plt.tight_layout()
                    evol_path = os.path.join(os.getcwd(), f"evolucion_{vt.current_room}.png")
                    plt.savefig(evol_path)
                    plt.close()
                    if "evol_paths" not in st.session_state:
                        st.session_state["evol_paths"] = {}
                    st.session_state["evol_paths"][vt.current_room] = evol_path
                except Exception as e:
                    print("Error guardando evolución:", e)
        else:
            st.warning("No hay sesión activa para detener.")

with c3:
    if st.button("📄 Generar Reporte PDF"):
        rooms_data = st.session_state["rooms"]
        total_sessions = sum(len(rooms_data[r]["sessions"]) for r in rooms_data)
        if total_sessions == 0:
            st.warning("⚠️ No hay sesiones registradas todavía.")
        else:
            tmpdir = tempfile.mkdtemp(prefix="reporte_")
            images_for_pdf = {}
            try:
                for game_type, info in rooms_data.items():
                    sessions = info["sessions"]
                    if not sessions:
                        continue
                    total_time = sum(s["metrics"].get("duration_s", 0.0) for s in sessions)
                    total_samples = sum(s["metrics"].get("n_samples", 0) for s in sessions)
                    agg_em, agg_eng = Counter(), Counter()
                    sum_val, sum_aro, sum_eng = 0.0, 0.0, 0.0
                    sum_cog, sum_ear, sum_fix, sum_disp = 0.0, 0.0, 0.0, 0.0
                    total_weight = 0
                    for s in sessions:
                        m = s["metrics"]
                        agg_em.update(m.get("emotion_counts", {}))
                        agg_eng.update(m.get("engagement_counts", {}))
                        n_samples = max(1, m.get("n_samples", 0))
                        sum_val += m.get("avg_valence", 0.0) * n_samples
                        sum_aro += m.get("avg_arousal", 0.0) * n_samples
                        sum_eng += m.get("engagement_avg", 0.0) * n_samples
                        sum_cog += m.get("avg_cognitive", 0.0) * n_samples
                        sum_ear += m.get("avg_EAR", 0.0) * n_samples
                        sum_fix += m.get("avg_fixation", 0.0) * n_samples
                        sum_disp += m.get("avg_dispersion", 0.0) * n_samples
                        total_weight += n_samples

                    # seguridad ante división por cero
                    denom = max(1, total_weight)
                    avg_val = sum_val / denom
                    avg_aro = sum_aro / denom
                    avg_eng = sum_eng / denom
                    avg_cog = sum_cog / denom
                    avg_ear = sum_ear / denom
                    avg_fix = sum_fix / denom
                    avg_disp = sum_disp / denom

                    total_eng = sum(agg_eng.values()) or 1
                    eng_pct = {k: (v / total_eng) * 100 for k, v in agg_eng.items()}

                    # guardar gráficas temporales
                    emot_fig_path = os.path.join(tmpdir, f"{game_type}_emotions.png")
                    plt.figure(figsize=(6, 3))
                    labels = list(agg_em.keys())
                    counts = [agg_em[k] for k in labels]
                    if labels:
                        plt.bar(labels, counts)
                    plt.xticks(rotation=30)
                    plt.title(f"Distribución de emociones - {game_type}")
                    plt.tight_layout()
                    plt.savefig(emot_fig_path)
                    plt.close()

                    circ_fig_path = os.path.join(tmpdir, f"{game_type}_circ.png")
                    plt.figure(figsize=(4, 4))
                    plt.axhline(0, linestyle="--")
                    plt.axvline(0, linestyle="--")
                    plt.scatter([avg_val], [avg_aro], s=100)
                    plt.xlim(-1, 1)
                    plt.ylim(-1, 1)
                    plt.xlabel("Valence")
                    plt.ylabel("Arousal")
                    plt.title(f"Valence-Arousal promedio - {game_type}")
                    plt.tight_layout()
                    plt.savefig(circ_fig_path)
                    plt.close()

                    eyefig_path = os.path.join(tmpdir, f"{game_type}_eye_metrics.png")
                    plt.figure(figsize=(6, 3))
                    plt.subplot(1, 2, 1)
                    plt.bar(["Cognitive"], [avg_cog])
                    plt.ylim(0, 1)
                    plt.title("Cognitive (avg)")
                    plt.subplot(1, 2, 2)
                    emo_vals = []
                    for s in sessions:
                        raw = s.get("raw_hist", [])
                        if raw:
                            emo_vals += [r.get("engagement_val", 0.0) for r in raw]
                    emo_avg = float(np.mean(emo_vals)) if emo_vals else 0.0
                    plt.bar(["Emotional"], [emo_avg])
                    plt.ylim(0, 1)
                    plt.title("Emotional (avg)")
                    plt.tight_layout()
                    plt.savefig(eyefig_path)
                    plt.close()

                    images_for_pdf[game_type] = {
                        "emot": emot_fig_path,
                        "circ": circ_fig_path,
                        "eye": eyefig_path,
                        "total_time": total_time,
                        "total_samples": total_samples,
                        "agg_eng": eng_pct,
                        "avg_valence": avg_val,
                        "avg_arousal": avg_aro,
                        "avg_engagement": avg_eng,
                        "avg_cognitive": avg_cog,
                        "avg_EAR": avg_ear,
                        "avg_fixation": avg_fix,
                        "avg_dispersion": avg_disp,
                        "n_sessions": len(sessions)
                    }

                # -------------------------------
                # 🧾 GENERAR PDF
                # -------------------------------
                pdf_path = os.path.join(os.getcwd(), "reporte_engagement_juegos.pdf")
                c = canvas.Canvas(pdf_path, pagesize=letter)
                width, height = letter

                c.setFont("Helvetica-Bold", 18)
                c.drawString(150, height - 50, "Reporte de Engagement por Tipo de Juego")
                c.setFont("Helvetica", 10)
                c.drawString(40, height - 70, f"Generado: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

                y_cursor = height - 100

                for game_type, d in images_for_pdf.items():
                    # salto de página si no hay suficiente espacio
                    if y_cursor < 400:
                        c.showPage()
                        c.setFont("Helvetica-Bold", 18)
                        c.drawString(150, height - 50, "Reporte de Engagement por Tipo de Juego (cont.)")
                        c.setFont("Helvetica", 10)
                        c.drawString(40, height - 70, f"Continuación - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
                        y_cursor = height - 100

                    # Cabecera
                    c.setFont("Helvetica-Bold", 14)
                    c.drawString(40, y_cursor, f"Tipo de juego: {game_type}")
                    y_cursor -= 20

                    c.setFont("Helvetica", 11)
                    c.drawString(50, y_cursor, f"Sesiones: {d['n_sessions']} | Muestras: {d['total_samples']}")
                    y_cursor -= 15
                    c.drawString(50, y_cursor, f"Valence: {d['avg_valence']:.2f} | Arousal: {d['avg_arousal']:.2f}")
                    y_cursor -= 15
                    c.drawString(50, y_cursor, f"⭐ Engagement promedio: {d['avg_engagement']:.2f}")
                    y_cursor -= 15

                    eng_text = " | ".join([f"{k}: {v:.1f}%" for k, v in d["agg_eng"].items()]) if d.get("agg_eng") else "N/A"
                    c.drawString(50, y_cursor, f"Distribución de engagement: {eng_text}")
                    y_cursor -= 25

                    c.drawString(50, y_cursor, f"Cognitive avg: {d['avg_cognitive']:.2f}")
                    y_cursor -= 15
                    c.drawString(50, y_cursor, f"EAR avg: {d['avg_EAR']:.3f} | Fixation avg: {d['avg_fixation']:.2f} | Dispersion avg: {d['avg_dispersion']:.2f}")
                    y_cursor -= 25

                    try:
                        # Gráficas
                        if os.path.exists(d["emot"]):
                            c.drawImage(ImageReader(d["emot"]), 50, y_cursor - 130, width=300, height=120)
                        if os.path.exists(d["circ"]):
                            c.drawImage(ImageReader(d["circ"]), 370, y_cursor - 130, width=170, height=170)

                        y_cursor -= 180  # espacio después de gráficas

                        if os.path.exists(d["eye"]):
                            if y_cursor - 140 < 100:
                                c.showPage()
                                c.setFont("Helvetica-Bold", 18)
                                c.drawString(150, height - 50, "Reporte de Engagement por Tipo de Juego (cont.)")
                                c.setFont("Helvetica", 10)
                                c.drawString(40, height - 70, f"Continuación - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
                                y_cursor = height - 120
                            c.drawImage(ImageReader(d["eye"]), 60, y_cursor - 140, width=480, height=120)
                            y_cursor -= 160

                    except Exception as e:
                        print("Error al insertar imágenes en PDF:", e)

                    # Separador y espacio final
                    c.line(40, y_cursor, width - 40, y_cursor)
                    y_cursor -= 60

                c.save()

                # Descargar PDF
                with open(pdf_path, "rb") as f:
                    st.download_button(
                        "⬇️ Descargar Reporte PDF",
                        f.read(),
                        file_name="reporte_engagement_juegos.pdf",
                        mime="application/pdf"
                    )

                # También ofrecer CSV/Excel
                # Generar CSV con todas las sesiones
                all_rows = []
                for game_type, info in rooms_data.items():
                    for s in info["sessions"]:
                        # agregar fila resumen por sesión
                        metrics = s.get("metrics", {})
                        row = {
                            "game_type": game_type,
                            "start": s.get("start"),
                            "end": s.get("end"),
                            "duration_s": metrics.get("duration_s", 0.0),
                            "n_samples": metrics.get("n_samples", 0),
                            "avg_valence": metrics.get("avg_valence", 0.0),
                            "avg_arousal": metrics.get("avg_arousal", 0.0),
                            "engagement_avg": metrics.get("engagement_avg", 0.0),
                            "avg_cognitive": metrics.get("avg_cognitive", 0.0),
                            "avg_EAR": metrics.get("avg_EAR", 0.0)
                        }
                        all_rows.append(row)
                df_all = pd.DataFrame(all_rows)
                csv_path = os.path.join(os.getcwd(), "sessions_summary.csv")
                df_all.to_csv(csv_path, index=False)
                with open(csv_path, "rb") as f:
                    st.download_button("⬇️ Descargar CSV resumen", f.read(), file_name="sessions_summary.csv", mime="text/csv")
                # Excel
                excel_path = os.path.join(os.getcwd(), "sessions_summary.xlsx")
                df_all.to_excel(excel_path, index=False)
                with open(excel_path, "rb") as f:
                    st.download_button("⬇️ Descargar Excel resumen", f.read(), file_name="sessions_summary.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

            finally:
                try:
                    shutil.rmtree(tmpdir)
                except Exception:
                    pass

# -------------------------
# GRÁFICA EN TIEMPO REAL (NO BLOQUEANTE)
# -------------------------
st.markdown("---")
st.markdown("## 📈 Evolución del Engagement (en la sesión activa)")

# mostramos la evolución en cada recarga si hay datos suficientes
if webrtc_ctx.video_transformer:
    vt = webrtc_ctx.video_transformer
    if len(vt.hist) >= 3:
        df_live = pd.DataFrame(vt.hist).sort_values("ts").reset_index(drop=True)
        df_live["t_rel"] = df_live["ts"] - df_live["ts"].iloc[0]
        chart_df = pd.DataFrame({"Engagement_Final": df_live["engagement_final"].values}, index=df_live["t_rel"].values)
        st.line_chart(chart_df)
        st.write(f"Último engagement final: **{df_live['engagement_final'].iloc[-1]:.2f}**")
        st.write(f"Muestras en sesión: {len(df_live)} | Tiempo transcurrido: {df_live['t_rel'].iloc[-1]:.1f}s")
        st.write("Últimas métricas oculares y de componente:")
        st.write({
            "emotion": df_live["emotion"].iloc[-1],
            "eng_emotional": df_live["engagement_val"].iloc[-1],
            "eng_cognitive": df_live["engagement_cognitive"].iloc[-1],
            "EAR_avg": df_live["EAR_avg"].iloc[-1] if "EAR_avg" in df_live.columns else None,
            "fixation": df_live["fixation"].iloc[-1]
        })
    else:
        st.info("🎮 Esperando suficientes muestras (mínimo 3) para graficar evolución...")
else:
    st.info("Inicia la cámara y una sesión para ver la evolución del engagement en tiempo real.")

# -------------------------
# RESUMEN EN PANTALLA
# -------------------------
st.markdown("---")
st.markdown("## 📊 Resumen por tipo de juego")
for game_type, info in st.session_state["rooms"].items():
    st.subheader(f"🎯 {game_type}")
    sessions = info["sessions"]
    if not sessions:
        st.write("No hay sesiones registradas aún.")
        continue
    total_sessions = len(sessions)
    total_time = sum(s["metrics"].get("duration_s", 0.0) for s in sessions)
    total_samples = sum(s["metrics"].get("n_samples", 0) for s in sessions)
    agg_em, agg_eng = Counter(), Counter()
    for s in sessions:
        agg_em.update(s["metrics"].get("emotion_counts", {}))
        agg_eng.update(s["metrics"].get("engagement_counts", {}))
    total_eng = sum(agg_eng.values()) or 1
    eng_pct = {k: (v / total_eng) * 100 for k, v in agg_eng.items()}
    eng_avg = np.mean([s["metrics"].get("engagement_avg", 0.0) for s in sessions]) if sessions else 0.0

    st.write(f"**Sesiones:** {total_sessions} | **Tiempo total:** {total_time:.1f}s | **Muestras:** {total_samples}")
    st.write("**Emociones detectadas:**", dict(agg_em))
    st.write("**Distribución de engagement (%):**", {k: f"{v:.1f}%" for k, v in eng_pct.items()})
    if eng_avg >= 0.75:
        label = "Alto"
    elif eng_avg >= 0.45:
        label = "Medio"
    else:
        label = "Bajo"
    st.write(f"⭐ **Engagement promedio (final):** {eng_avg:.2f} ({label})")


