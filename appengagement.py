# app.py
import streamlit as st
import cv2
import numpy as np
import tensorflow as tf
import tempfile
import os, shutil, time
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase
from collections import Counter
from datetime import datetime
import matplotlib.pyplot as plt
import pandas as pd
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader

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
ROOM_LIST = ["Juego para pensar", "Juego emocionante", "Juego relajante"]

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
    return (raw + 0.3) / 0.6

def compute_engagement(valence, arousal, emotion, tipo_juego):
    # configuraciones solicitadas (ajustadas según tu petición)
    if tipo_juego == "Juego para pensar":
        cfg = dict(arousal_target=0.45, valence_mode="neutral", w_a=0.45, w_v=0.25, w_e=0.30)
    elif tipo_juego == "Juego emocionante":
        cfg = dict(arousal_target=0.55, valence_mode="positive", w_a=0.40, w_v=0.25, w_e=0.35)
    elif tipo_juego == "Juego relajante":
        cfg = dict(arousal_target=0.3, valence_mode="positive", w_a=0.35, w_v=0.40, w_e=0.25)
    else:
        cfg = dict(arousal_target=0.5, valence_mode="positive", w_a=0.6, w_v=0.3, w_e=0.1)

    sa = score_arousal_fn(arousal, cfg["arousal_target"])
    sv = score_valence_fn(valence, cfg["valence_mode"])
    raw_em = BASE_EMOTION_WEIGHTS.get(emotion, 0.0)
    se = emotion_score_from_raw(raw_em)
    e_raw = cfg["w_a"] * sa + cfg["w_v"] * sv + cfg["w_e"] * se
    return float(max(0.0, min(1.0, e_raw)))

def classify_engagement_level(e):
    if e >= 0.7:
        return "Alto"
    elif e >= 0.4:
        return "Medio"
    else:
        return "Bajo"

# ============================================================
#  ENGAGEMENT ENGINE - módulo integrado 
# ============================================================
import time
from collections import deque

class EngagementEngine:
    def __init__(self, window_size=60):
        self.arousal_history = deque(maxlen=window_size)
        self.valence_history = deque(maxlen=window_size)
        self.face_presence_history = deque(maxlen=window_size)
        self.session_start = time.time()

    # Engagement emocional: delega a compute_engagement 
    def emotional_engagement(self, valence, arousal, emotion_label, tipo_juego, compute_engagement_fn):
        emotional_value = compute_engagement_fn(valence, arousal, emotion_label, tipo_juego)
        return max(0, min(emotional_value, 1))

    # Engagement cognitivo: estabilidad del arousal + presencia del rostro
    def cognitive_engagement(self, arousal, face_detected):
        self.arousal_history.append(arousal)
        self.face_presence_history.append(1 if face_detected else 0)

        if len(self.arousal_history) > 5:
            var_arousal = np.var(self.arousal_history)
        else:
            var_arousal = 0.1

        arousal_stability = 1 - np.tanh(var_arousal)
        face_attention = np.mean(self.face_presence_history)

        cognitive_score = (0.6 * arousal_stability) + (0.4 * face_attention)
        return max(0, min(cognitive_score, 1))

    # Engagement conductual: tiempo en sesión, presencia y estabilidad emocional
    def behavioral_engagement(self):
        elapsed = time.time() - self.session_start
        session_time_norm = min(elapsed / 600, 1)  # normaliza a 10 minutos

        if len(self.face_presence_history) > 5:
            presence = np.mean(self.face_presence_history)
        else:
            presence = 1

        if len(self.valence_history) > 5:
            emotional_stability = 1 - np.std(self.valence_history)
        else:
            emotional_stability = 0.8

        behavioral_score = (0.5 * session_time_norm) + (0.3 * presence) + (0.2 * emotional_stability)
        return max(0, min(behavioral_score, 1))

    # update: llamada por frame
    def update(self, valence, arousal, emotion_label, tipo_juego, face_detected, compute_engagement_fn):
        # registrar valence para estadísticas internas
        self.valence_history.append(valence)

        emotional = self.emotional_engagement(valence, arousal, emotion_label, tipo_juego, compute_engagement_fn)
        cognitive = self.cognitive_engagement(arousal, face_detected)
        behavioral = self.behavioral_engagement()

        total = (0.4 * emotional) + (0.35 * cognitive) + (0.25 * behavioral)

        return {
            "emotional": float(emotional),
            "cognitive": float(cognitive),
            "behavioral": float(behavioral),
            "total_engagement": float(total)
        }

# -------------------------
# VIDEO TRANSFORMER
# -------------------------
class EmotionTransformer(VideoTransformerBase):
    model_emotion = None
    model_va = None
    face_cascade = None

    def __init__(self):
        if EmotionTransformer.model_emotion is None:
            # carga modelos (asegúrate de tener estos .h5 en la carpeta)
            EmotionTransformer.model_emotion = tf.keras.models.load_model("clasificacion.h5")
            EmotionTransformer.model_va = tf.keras.models.load_model("regresion.h5", compile=False)
            EmotionTransformer.face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            )
        self.current_room = None
        self.recording = False
        self.start_time = None
        self.end_time = None
        self.hist = []
        self._frame_count = 0

        # instancia local del engine (una por transformer)
        self.eng_engine = EngagementEngine(window_size=60)

    def start_session(self, game_type: str):
        self.current_room = game_type
        self.recording = True
        self.start_time = datetime.now()
        self.hist = []
        self._frame_count = 0
        # reset engine session start time
        self.eng_engine.session_start = time.time()
        # también limpiar historiales internos del engine
        self.eng_engine.arousal_history.clear()
        self.eng_engine.valence_history.clear()
        self.eng_engine.face_presence_history.clear()
        print(f"[INFO] Sesión iniciada: {game_type}")

    def stop_session(self):
        self.recording = False
        self.end_time = datetime.now()
        print(f"[INFO] Sesión detenida: {self.current_room}")

    def transform(self, frame):
        img = frame.to_ndarray(format="bgr24")
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = EmotionTransformer.face_cascade.detectMultiScale(gray, 1.1, 5)

        if len(faces) > 0:
            x, y, w, h = faces[0]
            face = img[y:y+h, x:x+w]
            # redimensionar seguro
            try:
                face_resized = cv2.resize(face, (IMG_WIDTH, IMG_HEIGHT))
            except Exception:
                face_resized = cv2.resize(face, (IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_LINEAR)
            arr = np.expand_dims(face_resized.astype("float32") / 255.0, axis=0)

            # predicción emoción
            emo_pred = EmotionTransformer.model_emotion.predict(arr, verbose=0)[0]
            emo_class = int(np.argmax(emo_pred))
            emo_prob = float(np.max(emo_pred))
            emotion = EMOTION_LABELS[emo_class]

            # predicción valence/arousal
            va_pred = EmotionTransformer.model_va.predict(arr, verbose=0)[0]
            valence, arousal = float(va_pred[0]), float(va_pred[1])

            current_game = self.current_room if self.current_room else selected_room
            eng_val = compute_engagement(valence, arousal, emotion, current_game)
            eng_level = classify_engagement_level(eng_val)

            # --- NUEVO: calcular engagement multidimensional (usa compute_engagement sin modificar)
            eng_mult = self.eng_engine.update(
                valence=valence,
                arousal=arousal,
                emotion_label=emotion,
                tipo_juego=current_game,
                face_detected=True,
                compute_engagement_fn=compute_engagement
            )
            # extraer componentes
            emotional_eng = eng_mult.get("emotional", eng_val)
            cognitive_eng = eng_mult.get("cognitive", 0.0)
            behavioral_eng = eng_mult.get("behavioral", 0.0)
            total_eng = eng_mult.get("total_engagement", eng_val)

            self._frame_count += 1
            if self.recording and (self._frame_count % SAMPLE_EVERY_N_FRAMES == 0):
                # mantener compatibilidad: seguimos guardando engagement_val y engagement_level
                # además guardamos los nuevos indicadores para análisis posterior
                self.hist.append({
                    "ts": time.time(),
                    "emotion": emotion,
                    "emotion_prob": emo_prob,
                    "valence": valence,
                    "arousal": arousal,
                    "engagement_val": eng_val,
                    "engagement_level": eng_level,
                    # nuevos campos
                    "emotional_eng": emotional_eng,
                    "cognitive_eng": cognitive_eng,
                    "behavioral_eng": behavioral_eng,
                    "total_engagement": total_eng
                })

            # dibujar sobre frame (manteniendo tu info original y añadiendo total_eng)
            cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(img, f"{emotion} ({emo_prob:.2f})", (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(img, f"V:{valence:.2f} A:{arousal:.2f}", (x, y+h+20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 0), 2)
            # muestra tu engagement original y el engagement total calculado
            cv2.putText(img, f"E:{eng_val:.2f} ({eng_level})", (x, y+h+40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 200), 2)
            cv2.putText(img, f"T:{total_eng:.2f}", (x, y+h+60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        return img

# -------------------------
# CÁLCULO DE MÉTRICAS
# -------------------------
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
            # nuevos campos por compatibilidad
            "emotional_avg": 0.0,
            "cognitive_avg": 0.0,
            "behavioral_avg": 0.0,
            "emotional_counts": {"Alto": 0, "Medio": 0, "Bajo": 0},
            "cognitive_counts": {"Alto": 0, "Medio": 0, "Bajo": 0},
            "behavioral_counts": {"Alto": 0, "Medio": 0, "Bajo": 0}
        }

    emotions = [h["emotion"] for h in hist]
    emotion_counts = dict(Counter(emotions))
    avg_valence = float(np.mean([h["valence"] for h in hist]))
    avg_arousal = float(np.mean([h["arousal"] for h in hist]))

    # Engagement original (tu cálculo)
    eng_vals = [h.get("engagement_val", 0.0) for h in hist]
    eng_avg = float(np.mean(eng_vals))
    eng_levels = [h.get("engagement_level", classify_engagement_level(v)) for h, v in zip(hist, eng_vals)]
    eng_counts = dict(Counter(eng_levels))
    for k in ["Alto", "Medio", "Bajo"]:
        eng_counts.setdefault(k, 0)

    # Nuevos componentes: emocional, cognitivo, conductual (por muestra)
    emotional_vals = [h.get("emotional_eng", h.get("engagement_val", 0.0)) for h in hist]
    cognitive_vals = [h.get("cognitive_eng", 0.0) for h in hist]
    behavioral_vals = [h.get("behavioral_eng", 0.0) for h in hist]

    emotional_avg = float(np.mean(emotional_vals)) if len(emotional_vals) else 0.0
    cognitive_avg = float(np.mean(cognitive_vals)) if len(cognitive_vals) else 0.0
    behavioral_avg = float(np.mean(behavioral_vals)) if len(behavioral_vals) else 0.0

    # Conteos por nivel para cada componente (por muestra)
    emotional_levels = [classify_engagement_level(v) for v in emotional_vals]
    cognitive_levels = [classify_engagement_level(v) for v in cognitive_vals]
    behavioral_levels = [classify_engagement_level(v) for v in behavioral_vals]

    emotional_counts = dict(Counter(emotional_levels))
    cognitive_counts = dict(Counter(cognitive_levels))
    behavioral_counts = dict(Counter(behavioral_levels))

    for k in ["Alto", "Medio", "Bajo"]:
        emotional_counts.setdefault(k, 0)
        cognitive_counts.setdefault(k, 0)
        behavioral_counts.setdefault(k, 0)

    return {
        "duration_s": duration_s,
        "n_samples": n,
        "emotion_counts": emotion_counts,
        "avg_valence": avg_valence,
        "avg_arousal": avg_arousal,
        "engagement_counts": eng_counts,
        "engagement_avg": eng_avg,
        # nuevos campos
        "emotional_avg": emotional_avg,
        "cognitive_avg": cognitive_avg,
        "behavioral_avg": behavioral_avg,
        "emotional_counts": emotional_counts,
        "cognitive_counts": cognitive_counts,
        "behavioral_counts": behavioral_counts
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

            # --- MODIFICADO: guardar también las muestras (samples) para cada sesión
            # guardamos vt.hist completo dentro de la sesión para análisis correcto posterior
            metrics = compute_session_metrics(vt.hist, vt.start_time, vt.end_time, vt.current_room)
            st.session_state["rooms"][vt.current_room]["sessions"].append({
                "start": vt.start_time,
                "end": vt.end_time,
                "metrics": metrics,
                "samples": list(vt.hist)  # MODIFICADO: guardo las muestras (hist)
            })
            st.success(f"💾 Sesión guardada ({metrics['duration_s']:.1f}s, {metrics['n_samples']} muestras)")

            # Guardar evolución del engagement (imagen) para incluir en PDF
            # Ahora generamos una gráfica que incluye engagement_val y, si existen, total_engagement,
            # emotional_eng, cognitive_eng y behavioral_eng.
            if len(vt.hist) >= 3:
                try:
                    df = pd.DataFrame(vt.hist).sort_values("ts").reset_index(drop=True)
                    df["t_rel"] = df["ts"] - df["ts"].iloc[0]

                    plt.figure(figsize=(8, 3.5))
                    # Always plot engagement_val
                    if "engagement_val" in df.columns:
                        plt.plot(df["t_rel"], df["engagement_val"], label="engagement_val", linewidth=2)
                    # Optional series
                    if "total_engagement" in df.columns:
                        plt.plot(df["t_rel"], df["total_engagement"], label="total_engagement", linewidth=2, linestyle='--')
                    if "emotional_eng" in df.columns:
                        plt.plot(df["t_rel"], df["emotional_eng"], label="emotional_eng", linewidth=1.5)
                    if "cognitive_eng" in df.columns:
                        plt.plot(df["t_rel"], df["cognitive_eng"], label="cognitive_eng", linewidth=1.5)
                    if "behavioral_eng" in df.columns:
                        plt.plot(df["t_rel"], df["behavioral_eng"], label="behavioral_eng", linewidth=1.5)

                    plt.xlabel("Tiempo (s)")
                    plt.ylabel("Engagement")
                    plt.title(f"Evolución del Engagement - {vt.current_room}")
                    plt.legend(loc="upper right")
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
                    total_time = sum(s["metrics"]["duration_s"] for s in sessions)
                    total_samples = sum(s["metrics"]["n_samples"] for s in sessions)

                    # agregadores
                    agg_em, agg_eng = Counter(), Counter()
                    sum_val, sum_aro, sum_eng = 0.0, 0.0, 0.0
                    sum_emotional, sum_cognitive, sum_behavioral = 0.0, 0.0, 0.0

                    # ---- MODIFICADO: reconstruir listas por muestra desde sessions[].get('samples', [])
                    emotional_vals_all = []
                    cognitive_vals_all = []
                    behavioral_vals_all = []
                    for s in sessions:
                        m = s["metrics"]
                        agg_em.update(m["emotion_counts"])
                        agg_eng.update(m["engagement_counts"])

                        # acumular medias ponderadas por muestras
                        sum_val += m["avg_valence"] * max(1, m["n_samples"])
                        sum_aro += m["avg_arousal"] * max(1, m["n_samples"])
                        sum_eng += m["engagement_avg"] * max(1, m["n_samples"])

                        # nuevos componentes (si existen) para medias ponderadas por muestras
                        sum_emotional += m.get("emotional_avg", 0.0) * max(1, m["n_samples"])
                        sum_cognitive += m.get("cognitive_avg", 0.0) * max(1, m["n_samples"])
                        sum_behavioral += m.get("behavioral_avg", 0.0) * max(1, m["n_samples"])

                        # extraer samples (si se guardaron) y acumular por muestra
                        for samp in s.get("samples", []):
                            if "emotional_eng" in samp:
                                emotional_vals_all.append(float(samp.get("emotional_eng", samp.get("engagement_val", 0.0))))
                            else:
                                emotional_vals_all.append(float(samp.get("engagement_val", 0.0)))

                            cognitive_vals_all.append(float(samp.get("cognitive_eng", 0.0)))
                            behavioral_vals_all.append(float(samp.get("behavioral_eng", 0.0)))

                    avg_val = sum_val / max(1, total_samples)
                    avg_aro = sum_aro / max(1, total_samples)
                    avg_eng = sum_eng / max(1, total_samples)
                    avg_emotional = sum_emotional / max(1, total_samples)
                    avg_cognitive = sum_cognitive / max(1, total_samples)
                    avg_behavioral = sum_behavioral / max(1, total_samples)

                    total_eng = sum(agg_eng.values()) or 1
                    eng_pct = {k: (v / total_eng) * 100 for k, v in agg_eng.items()}

                    # ---- MODIFICADO: calcular porcentajes por componente usando listas por muestra
                    def pct_from_vals(vals_list):
                        if len(vals_list) == 0:
                            return {"Alto": 0.0, "Medio": 0.0, "Bajo": 0.0}
                        highs = sum(1 for v in vals_list if classify_engagement_level(v) == "Alto")
                        mids = sum(1 for v in vals_list if classify_engagement_level(v) == "Medio")
                        lows = sum(1 for v in vals_list if classify_engagement_level(v) == "Bajo")
                        tot = highs + mids + lows or 1
                        return {"Alto": (highs / tot) * 100, "Medio": (mids / tot) * 100, "Bajo": (lows / tot) * 100}

                    emot_comp_pct = pct_from_vals(emotional_vals_all)
                    cog_comp_pct = pct_from_vals(cognitive_vals_all)
                    beh_comp_pct = pct_from_vals(behavioral_vals_all)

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

                    images_for_pdf[game_type] = {
                        "emot": emot_fig_path,
                        "circ": circ_fig_path,
                        "total_time": total_time,
                        "total_samples": total_samples,
                        "agg_eng": eng_pct,
                        "avg_valence": avg_val,
                        "avg_arousal": avg_aro,
                        "avg_engagement": avg_eng,
                        "n_sessions": len(sessions),
                        # nuevos campos
                        "avg_emotional": avg_emotional,
                        "avg_cognitive": avg_cognitive,
                        "avg_behavioral": avg_behavioral,
                        "emotional_pct": emot_comp_pct,
                        "cognitive_pct": cog_comp_pct,
                        "behavioral_pct": beh_comp_pct
                    }

                # -------------------------------
                # 🧾 BLOQUE CORREGIDO DE GENERAR PDF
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
                    if y_cursor < 420:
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

                    # nuevos promedios por componente
                    c.drawString(50, y_cursor, f"Engagement emocional promedio: {d.get('avg_emotional', 0.0):.2f}")
                    y_cursor -= 12
                    c.drawString(50, y_cursor, f"Engagement cognitivo promedio: {d.get('avg_cognitive', 0.0):.2f}")
                    y_cursor -= 12
                    c.drawString(50, y_cursor, f"Engagement conductual promedio: {d.get('avg_behavioral', 0.0):.2f}")
                    y_cursor -= 18

                    # Distribuciones
                    eng_text = " | ".join([f"{k}: {v:.1f}%" for k, v in d["agg_eng"].items()])
                    c.drawString(50, y_cursor, f"Distribución de engagement (global): {eng_text}")
                    y_cursor -= 15

                    # Distribuciones por componente (si existen)
                    emot_text = " | ".join([f"{k}: {d['emotional_pct'].get(k,0):.1f}%" for k in ["Alto","Medio","Bajo"]])
                    c.drawString(50, y_cursor, f"Emocional: {emot_text}")
                    y_cursor -= 12
                    cog_text = " | ".join([f"{k}: {d['cognitive_pct'].get(k,0):.1f}%" for k in ["Alto","Medio","Bajo"]])
                    c.drawString(50, y_cursor, f"Cognitivo: {cog_text}")
                    y_cursor -= 12
                    beh_text = " | ".join([f"{k}: {d['behavioral_pct'].get(k,0):.1f}%" for k in ["Alto","Medio","Bajo"]])
                    c.drawString(50, y_cursor, f"Conductual: {beh_text}")
                    y_cursor -= 20

                    try:
                        # Gráficas principales
                        if os.path.exists(d["emot"]):
                            c.drawImage(ImageReader(d["emot"]), 50, y_cursor - 130, width=300, height=120)
                        if os.path.exists(d["circ"]):
                            c.drawImage(ImageReader(d["circ"]), 370, y_cursor - 130, width=170, height=170)

                        y_cursor -= 180  # espacio después de gráficas

                        evol_paths = st.session_state.get("evol_paths", {})
                        if game_type in evol_paths and os.path.exists(evol_paths[game_type]):
                            # salto de página si no hay espacio
                            if y_cursor - 160 < 100:
                                c.showPage()
                                c.setFont("Helvetica-Bold", 18)
                                c.drawString(150, height - 50, "Reporte de Engagement por Tipo de Juego (cont.)")
                                c.setFont("Helvetica", 10)
                                c.drawString(40, height - 70, f"Continuación - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
                                y_cursor = height - 120
                            c.drawImage(ImageReader(evol_paths[game_type]), 60, y_cursor - 160, width=480, height=140)
                            y_cursor -= 180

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
        chart_df = pd.DataFrame({"Engagement": df_live["engagement_val"].values}, index=df_live["t_rel"].values)

        # --- NUEVO: mostrar los 3 tipos de engagement en tiempo real (última muestra)
        # Comprobamos si las columnas nuevas existen (compatibilidad retroactiva)
        last_emotional = None
        last_cognitive = None
        last_behavioral = None
        last_total = None

        if "total_engagement" in df_live.columns:
            last_total = df_live["total_engagement"].iloc[-1]
        else:
            last_total = df_live["engagement_val"].iloc[-1]

        if "emotional_eng" in df_live.columns:
            last_emotional = df_live["emotional_eng"].iloc[-1]
        else:
            last_emotional = df_live["engagement_val"].iloc[-1]

        if "cognitive_eng" in df_live.columns:
            last_cognitive = df_live["cognitive_eng"].iloc[-1]
        else:
            last_cognitive = 0.0

        if "behavioral_eng" in df_live.columns:
            last_behavioral = df_live["behavioral_eng"].iloc[-1]
        else:
            last_behavioral = 0.0

        # mostrar métricas en Streamlit
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric("Emocional", f"{last_emotional:.2f}")
        with m2:
            st.metric("Cognitivo", f"{last_cognitive:.2f}")
        with m3:
            st.metric("Conductual", f"{last_behavioral:.2f}")
        with m4:
            st.metric("Total", f"{last_total:.2f}")

        # mostrar la gráfica original (engagement_val) como ya tenías
        st.line_chart(chart_df)
        st.write(f"Último engagement (val emocional): **{df_live['engagement_val'].iloc[-1]:.2f}** — Nivel: **{df_live['engagement_level'].iloc[-1]}**")
        st.write(f"Muestras en sesión: {len(df_live)} | Tiempo transcurrido: {df_live['t_rel'].iloc[-1]:.1f}s")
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
    total_time = sum(s["metrics"]["duration_s"] for s in sessions)
    total_samples = sum(s["metrics"]["n_samples"] for s in sessions)
    agg_em, agg_eng = Counter(), Counter()

    # ---- MODIFICADO: calcular porcentajes por componente a partir de todas las muestras guardadas
    emotional_vals_all = []
    cognitive_vals_all = []
    behavioral_vals_all = []

    for s in sessions:
        agg_em.update(s["metrics"]["emotion_counts"])
        agg_eng.update(s["metrics"]["engagement_counts"])
        for samp in s.get("samples", []):
            emotional_vals_all.append(float(samp.get("emotional_eng", samp.get("engagement_val", 0.0))))
            cognitive_vals_all.append(float(samp.get("cognitive_eng", 0.0)))
            behavioral_vals_all.append(float(samp.get("behavioral_eng", 0.0)))

    total_eng = sum(agg_eng.values()) or 1
    eng_pct = {k: (v / total_eng) * 100 for k, v in agg_eng.items()}
    eng_avg = np.mean([s["metrics"]["engagement_avg"] for s in sessions]) if sessions else 0.0

    # promedios de cada componente (por sesión, como antes)
    emo_avg = np.mean([s["metrics"].get("emotional_avg", 0.0) for s in sessions]) if sessions else 0.0
    cog_avg = np.mean([s["metrics"].get("cognitive_avg", 0.0) for s in sessions]) if sessions else 0.0
    beh_avg = np.mean([s["metrics"].get("behavioral_avg", 0.0) for s in sessions]) if sessions else 0.0

    # porcentajes por componente usando todas las muestras (MODIFICADO)
    def pct_from_vals_list(vals):
        if len(vals) == 0:
            return {"Alto": 0.0, "Medio": 0.0, "Bajo": 0.0}
        highs = sum(1 for v in vals if classify_engagement_level(v) == "Alto")
        mids = sum(1 for v in vals if classify_engagement_level(v) == "Medio")
        lows = sum(1 for v in vals if classify_engagement_level(v) == "Bajo")
        tot = highs + mids + lows or 1
        return { "Alto": (highs / tot) * 100, "Medio": (mids / tot) * 100, "Bajo": (lows / tot) * 100 }

    emot_pct = pct_from_vals_list(emotional_vals_all)
    cog_pct = pct_from_vals_list(cognitive_vals_all)
    beh_pct = pct_from_vals_list(behavioral_vals_all)

    st.write(f"**Sesiones:** {total_sessions} | **Tiempo total:** {total_time:.1f}s | **Muestras:** {total_samples}")
    st.write("**Emociones detectadas:**", dict(agg_em))
    st.write("**Distribución de engagement (%):**", {k: f"{v:.1f}%" for k, v in eng_pct.items()})
    st.write("**Engagement emoc./cog./cond. promedio:**", {
        "Emocional": f"{emo_avg:.2f}",
        "Cognitivo": f"{cog_avg:.2f}",
        "Conductual": f"{beh_avg:.2f}"
    })
    st.write("**Distribución por componente (Alto/Medio/Bajo):**")
    st.write("• Emocional:", {k: f"{v:.1f}%" for k, v in emot_pct.items()})
    st.write("• Cognitivo:", {k: f"{v:.1f}%" for k, v in cog_pct.items()})
    st.write("• Conductual:", {k: f"{v:.1f}%" for k, v in beh_pct.items()})

    if eng_avg >= 0.7:
        label = "Alto"
    elif eng_avg >= 0.4:
        label = "Medio"
    else:
        label = "Bajo"
    st.write(f"⭐ **Engagement promedio:** {eng_avg:.2f} ({label})")

