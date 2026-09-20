import streamlit as st
import cv2
import numpy as np
from PIL import Image
import os
import time
import pandas as pd
from datetime import datetime

# ========== CONFIGURATION TENSORFLOW ==========
# Suppression des warnings TensorFlow pour une sortie propre
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import tensorflow as tf
from tensorflow.keras.applications import VGG19
from tensorflow.keras.applications.vgg19 import preprocess_input
from tensorflow.keras.models import Model
from sklearn.metrics.pairwise import cosine_similarity

# ========== CONFIGURATION GÉNÉRALE ==========
KNOWN_FACES_DIR = "Known_faces"
LOG_FILE = "log.csv"
TOLERANCE = 0.55  # Seuil de similarité cosinus (plus élevé = plus strict)
IMG_SIZE = (224, 224)  # Taille d'entrée VGG19

# ========== PAGE STREAMLIT ==========
st.set_page_config(
    page_title="Contrôle d'Accès Facial - VGG19",
    page_icon="🔐",
    layout="wide"
)

# ========== STYLES CSS PERSONNALISÉS ==========
st.markdown("""
<style>
    .main-header {
        text-align: center;
        padding: 10px;
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        border-radius: 15px;
        margin-bottom: 20px;
        color: white;
    }
    .main-header h1 { color: #e94560; margin: 0; }
    .main-header p { color: #a7a7c4; margin: 5px 0 0 0; }
    .access-granted {
        background: linear-gradient(135deg, #0a3d0a, #1b5e20);
        border: 2px solid #4caf50;
        border-radius: 12px;
        padding: 15px;
        text-align: center;
        color: #a5d6a7;
        font-size: 1.3em;
        font-weight: bold;
        margin: 10px 0;
    }
    .access-denied {
        background: linear-gradient(135deg, #4a0000, #b71c1c);
        border: 2px solid #f44336;
        border-radius: 12px;
        padding: 15px;
        text-align: center;
        color: #ef9a9a;
        font-size: 1.3em;
        font-weight: bold;
        margin: 10px 0;
    }
    .info-card {
        background: #16213e;
        border-radius: 10px;
        padding: 15px;
        border: 1px solid #0f3460;
        margin: 10px 0;
    }
    .info-card h4 { color: #e94560; margin-top: 0; }
    .info-card p { color: #a7a7c4; }
    .stButton>button {
        background: linear-gradient(135deg, #e94560, #c62828);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 12px 30px;
        font-size: 1.1em;
        font-weight: bold;
        width: 100%;
    }
    .stat-box {
        background: #1a1a2e;
        border: 1px solid #0f3460;
        border-radius: 10px;
        padding: 12px;
        text-align: center;
    }
    .stat-box h3 { color: #e94560; margin: 0; }
    .stat-box p { color: #a7a7c4; margin: 5px 0 0 0; font-size: 0.85em; }
</style>
""", unsafe_allow_html=True)

# ========== CHARGEMENT DU MODÈLE VGG19 (TRANSFER LEARNING) ==========
@st.cache_resource
def load_vgg19_model():
    """
    Charge VGG19 pré-entraîné sur ImageNet et retire la couche de classification.
    On conserve uniquement les couches convolutives (feature extractor).
    Ceci constitue le Transfer Learning : réutiliser les poids appris sur ImageNet
    pour extraire des caractéristiques faciales sans ré-entraîner le réseau.
    """
    base_model = VGG19(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    # Couche de pooling global pour obtenir un vecteur 1D de caractéristiques (512 dim)
    model = Model(inputs=base_model.input, outputs=tf.keras.layers.GlobalAveragePooling2D()(base_model.output))
    return model

# ========== CHARGEMENT DU DÉTECTEUR DE VISAGES HAAR CASCADE (OpenCV) ==========
@st.cache_resource
def load_face_detector():
    """
    Charge le classifieur Haar Cascade d'OpenCV pour la détection frontale des visages.
    Ce détecteur est rapide et efficace pour du temps réel.
    """
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(cascade_path)
    return detector

# ========== FONCTION D'EXTRACTION DE CARACTÉRISTIQUES VGG19 ==========
def extract_face_features(image_rgb, face_detector, vgg_model):
    """
    Pipeline complet :
    1. Convertit en niveaux de gris pour la détection Haar Cascade
    2. Détecte les visages
    3. Découpe (crop) chaque visage
    4. Redimensionne en 224x224 (entrée VGG19)
    5. Prétraite avec preprocess_input de VGG19
    6. Passe le visage dans le réseau VGG19 pour obtenir le vecteur de caractéristiques (512D)
    """
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    faces = face_detector.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5, minSize=(60, 60))

    results = []
    for (x, y, w, h) in faces:
        # Découpage du visage avec une marge de 15%
        margin = int(0.15 * max(w, h))
        y1 = max(0, y - margin)
        y2 = min(image_rgb.shape[0], y + h + margin)
        x1 = max(0, x - margin)
        x2 = min(image_rgb.shape[1], x + w + margin)
        face_crop = image_rgb[y1:y2, x1:x2]

        if face_crop.size == 0:
            continue

        # Redimensionnement pour VGG19 (224x224)
        face_resized = cv2.resize(face_crop, IMG_SIZE)
        face_array = np.expand_dims(face_resized.astype(np.float32), axis=0)
        face_preprocessed = preprocess_input(face_array)

        # Extraction du vecteur de caractéristiques via VGG19
        features = vgg_model.predict(face_preprocessed, verbose=0)
        results.append({
            "features": features.flatten(),
            "bbox": (x, y, w, h)
        })

    return results

# ========== ENCODAGE DES VISAGES CONNUS ==========
@st.cache_data
def encode_known_faces(_face_detector, _vgg_model):
    """
    Parcourt le dossier Known_faces et encode chaque visage connu avec VGG19.
    Structure attendue : Known_faces/NomPersonne/photo.jpg
    """
    known_encodings = []
    known_names = []

    if not os.path.exists(KNOWN_FACES_DIR):
        return known_encodings, known_names

    for name in os.listdir(KNOWN_FACES_DIR):
        person_dir = os.path.join(KNOWN_FACES_DIR, name)
        if not os.path.isdir(person_dir):
            continue

        for filename in os.listdir(person_dir):
            if not filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue
            img_path = os.path.join(person_dir, filename)
            img = cv2.imread(img_path)
            if img is None:
                continue
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            faces = extract_face_features(rgb, _face_detector, _vgg_model)
            if faces:
                known_encodings.append(faces[0]["features"])
                known_names.append(name)

    return known_encodings, known_names

# ========== JOURNALISATION DES ACCÈS ==========
def log_access(name, status):
    """Enregistre chaque tentative d'accès dans un fichier CSV."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    entry = pd.DataFrame([[now, name, status]], columns=["Date/Heure", "Personne", "Statut"])
    if os.path.exists(LOG_FILE):
        entry.to_csv(LOG_FILE, mode='a', header=False, index=False)
    else:
        entry.to_csv(LOG_FILE, index=False)

# ========== INITIALISATION DES MODÈLES ==========
with st.spinner("⏳ Chargement du modèle VGG19 (Transfer Learning)..."):
    vgg_model = load_vgg19_model()
    face_detector = load_face_detector()

known_encodings, known_names = encode_known_faces(face_detector, vgg_model)

# ========== INTERFACE PRINCIPALE ==========
st.markdown("""
<div class="main-header">
    <h1>🔐 Contrôle d'Accès par Reconnaissance Faciale</h1>
    <p>Système intelligent basé sur OpenCV & VGG19 (Transfer Learning / CNN)</p>
</div>
""", unsafe_allow_html=True)

# --- Barre latérale ---
with st.sidebar:
    st.markdown("### ⚙️ Configuration")
    tolerance = st.slider("Seuil de similarité", 0.3, 0.95, TOLERANCE, 0.05,
                          help="Plus la valeur est élevée, plus la correspondance doit être exacte.")
    show_log = st.checkbox("📋 Afficher le journal d'accès", value=False)

    st.markdown("---")
    st.markdown("### 📊 Statistiques")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f'<div class="stat-box"><h3>{len(set(known_names))}</h3><p>Personnes</p></div>', unsafe_allow_html=True)
    with col2:
        st.markdown(f'<div class="stat-box"><h3>{len(known_encodings)}</h3><p>Photos</p></div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 🧠 Architecture")
    st.markdown("""
    <div class="info-card">
        <h4>Pipeline CNN</h4>
        <p>
        1. <b>Détection</b> : Haar Cascade (OpenCV)<br>
        2. <b>Extraction</b> : VGG19 pré-entraîné (ImageNet)<br>
        3. <b>Identification</b> : Similarité Cosinus<br>
        4. <b>Décision</b> : Accès Autorisé / Refusé
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### ➕ Ajouter une personne")
    new_name = st.text_input("Nom de la personne")
    uploaded_files = st.file_uploader("Photo(s) du visage", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
    if st.button("💾 Enregistrer") and new_name and uploaded_files:
        person_dir = os.path.join(KNOWN_FACES_DIR, new_name)
        os.makedirs(person_dir, exist_ok=True)
        for i, f in enumerate(uploaded_files):
            img = Image.open(f)
            if img.mode in ('RGBA', 'P'):
                img = img.convert('RGB')
            img.save(os.path.join(person_dir, f"{new_name}_{i+1}.jpg"))
        st.success(f"✅ {new_name} enregistré(e) avec {len(uploaded_files)} photo(s) !")
        st.cache_data.clear()
        st.rerun()

# --- Zone principale ---
if len(known_names) == 0:
    st.warning("⚠️ Aucune personne enregistrée. Utilisez la barre latérale pour ajouter des visages autorisés.")

# Colonnes pour la caméra et le statut
col_cam, col_status = st.columns([3, 1])

with col_cam:
    start_cam = st.button("📷 Démarrer le contrôle d'accès")

with col_status:
    status_placeholder = st.empty()

if start_cam:
    stframe = col_cam.empty()
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        st.error("❌ Impossible d'accéder à la webcam.")
    else:
        stop_button = col_cam.button("⏹️ Arrêter la webcam")
        last_log_time = {}

        while not stop_button:
            ret, frame = cap.read()
            if not ret:
                st.warning("⚠️ Problème de lecture vidéo.")
                break

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Détection et extraction des caractéristiques
            detected_faces = extract_face_features(rgb_frame, face_detector, vgg_model)

            current_status = None
            current_name = None

            for face_data in detected_faces:
                x, y, w, h = face_data["bbox"]
                face_features = face_data["features"].reshape(1, -1)

                name = "Inconnu"
                best_score = 0.0
                status = "REFUSÉ"
                color = (0, 0, 255)  # Rouge

                if len(known_encodings) > 0:
                    # Calcul de la similarité cosinus avec chaque visage connu
                    known_matrix = np.array(known_encodings)
                    similarities = cosine_similarity(face_features, known_matrix)[0]
                    best_idx = np.argmax(similarities)
                    best_score = similarities[best_idx]

                    if best_score >= tolerance:
                        name = known_names[best_idx]
                        status = "AUTORISÉ"
                        color = (0, 255, 0)  # Vert

                current_status = status
                current_name = name

                # Dessin du cadre et de l'étiquette
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 3)
                label = f"{name} ({best_score:.0%})"
                label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]

                # Fond du label
                cv2.rectangle(frame, (x, y - label_size[1] - 14), (x + label_size[0] + 10, y), color, -1)
                cv2.putText(frame, label, (x + 5, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

                # Sous-label statut
                status_label = f"ACCES {status}"
                cv2.putText(frame, status_label, (x, y + h + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                # Journalisation (au max toutes les 5 secondes par personne)
                now = time.time()
                log_key = name
                if log_key not in last_log_time or (now - last_log_time[log_key]) > 5:
                    log_access(name, status)
                    last_log_time[log_key] = now

            # Affichage du flux vidéo
            stframe.image(frame, channels="BGR", use_container_width=True)

            # Mise à jour du panneau de statut
            if current_status == "AUTORISÉ":
                status_placeholder.markdown(
                    f'<div class="access-granted">✅ ACCÈS AUTORISÉ<br>{current_name}</div>',
                    unsafe_allow_html=True
                )
            elif current_status == "REFUSÉ":
                status_placeholder.markdown(
                    f'<div class="access-denied">🚫 ACCÈS REFUSÉ<br>Personne non reconnue</div>',
                    unsafe_allow_html=True
                )
            else:
                status_placeholder.markdown(
                    '<div class="info-card"><h4>👁️ En attente...</h4><p>Aucun visage détecté</p></div>',
                    unsafe_allow_html=True
                )

        cap.release()

# --- Journal d'accès ---
if show_log and os.path.exists(LOG_FILE):
    st.markdown("---")
    st.markdown("### 📋 Journal d'Accès")
    log_df = pd.read_csv(LOG_FILE)
    st.dataframe(log_df.tail(20).iloc[::-1], use_container_width=True)
