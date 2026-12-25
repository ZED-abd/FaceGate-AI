"""FaceGate AI — Streamlit UI for local educational face-recognition simulation.

Uses OpenCV Haar Cascade for frontal face detection, pre-trained VGG19 (ImageNet,
frozen feature extractor) for 512-D embeddings, and cosine similarity for matching.

IMPORTANT: This application is an educational simulation prototype ONLY. It must NOT
be used as a production security or physical access control system.
"""

from __future__ import annotations

from pathlib import Path
import sys
import time

import numpy as np
import streamlit as st

# Ensure `src/` is importable when launched directly from a clean clone.
SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from facegate.camera import (  # noqa: E402
    CameraError,
    annotate_rgb_image,
    capture_single_frame_rgb,
    read_frame_rgb,
    webcam_session,
)
from facegate.config import AppConfig  # noqa: E402
from facegate.features import (  # noqa: E402
    MatchResult,
    MatchStatus,
    extract_face_features,
    load_vgg19_feature_extractor,
    match_embedding,
)
from facegate.image_processing import detect_faces, load_haar_detector  # noqa: E402
from facegate.storage import (  # noqa: E402
    EnrollmentReport,
    encode_known_faces,
    log_simulation_event,
    read_simulation_log,
    save_uploaded_face_images,
)
from facegate.validation import ValidationError, load_and_validate_image  # noqa: E402

CONFIG = AppConfig()

st.set_page_config(
    page_title="FaceGate AI — Simulation pédagogique (VGG19 + OpenCV)",
    page_icon="🧪",
    layout="wide",
)

st.markdown(
    """
<style>
    .main-header {
        text-align: center;
        padding: 14px 20px;
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        border-radius: 14px;
        margin-bottom: 16px;
        color: white;
    }
    .main-header h1 { color: #e94560; margin: 0; font-size: 1.9em; }
    .main-header p { color: #c7c7de; margin: 6px 0 0 0; }
    .warning-banner {
        background: #2b2112;
        border: 1px solid #f39c12;
        border-radius: 10px;
        padding: 10px 14px;
        color: #f8d48b;
        margin-bottom: 16px;
        font-size: 0.92em;
    }
    .status-ok {
        background: #103219;
        border: 2px solid #2ecc71;
        border-radius: 10px;
        padding: 12px;
        color: #b7f5cf;
        margin: 8px 0;
    }
    .status-ambiguous {
        background: #33250c;
        border: 2px solid #f39c12;
        border-radius: 10px;
        padding: 12px;
        color: #fde3a7;
        margin: 8px 0;
    }
    .status-denied {
        background: #3a1212;
        border: 2px solid #e74c3c;
        border-radius: 10px;
        padding: 12px;
        color: #f5b7b1;
        margin: 8px 0;
    }
    .stat-box {
        background: #1a1a2e;
        border: 1px solid #0f3460;
        border-radius: 10px;
        padding: 10px;
        text-align: center;
    }
    .stat-box h3 { color: #e94560; margin: 0; }
    .stat-box p { color: #a7a7c4; margin: 4px 0 0 0; font-size: 0.85em; }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def get_vgg19_model():
    return load_vgg19_feature_extractor()


@st.cache_resource
def get_face_detector():
    return load_haar_detector()


@st.cache_data(show_spinner=False)
def load_enrollment_report(
    known_faces_dir: str,
    cache_version: int,
    _face_detector,
    _vgg_model,
) -> EnrollmentReport:
    del cache_version  # Explicit cache invalidation key after local updates.
    return encode_known_faces(
        _face_detector,
        _vgg_model,
        known_faces_dir=Path(known_faces_dir),
        config=CONFIG,
    )


def analyze_rgb_image(
    image_rgb: np.ndarray,
    face_detector,
    vgg_model,
    report: EnrollmentReport,
    threshold: float,
    ambiguity_margin: float,
) -> list[tuple[tuple[int, int, int, int], MatchResult]]:
    """Run detection -> VGG19 embedding -> cosine matching for every face in an image."""
    embeddings = extract_face_features(image_rgb, face_detector, vgg_model, config=CONFIG)
    results = []
    for emb in embeddings:
        match = match_embedding(
            emb.features,
            report.encodings,
            report.names,
            threshold=threshold,
            ambiguity_margin=ambiguity_margin,
        )
        results.append((emb.bbox, match))
    return results


def render_match_card(result: MatchResult) -> None:
    """Display one simulation decision without misrepresenting cosine score as probability."""
    if result.status == MatchStatus.AUTHORIZED_SIMULATED:
        css_class = "status-ok"
    elif result.status == MatchStatus.DENIED_AMBIGUOUS:
        css_class = "status-ambiguous"
    else:
        css_class = "status-denied"

    secondary = ""
    if result.second_best_label is not None and result.second_best_score is not None:
        secondary = (
            f"<br><small>2e profil : {result.second_best_label} "
            f"(cos = {result.second_best_score:.3f})</small>"
        )

    st.markdown(
        f"""
        <div class="{css_class}">
            <strong>{result.status.value}</strong> — {result.label}<br>
            <span>Similarité cosinus : <code>{result.score:.3f}</code> (plage [-1, 1], ≠ probabilité)</span>
            {secondary}<br>
            <small>{result.reason}</small>
        </div>
        """,
        unsafe_allow_html=True,
    )


def safe_log(result: MatchResult, note: str, enable_logging: bool) -> None:
    if not enable_logging:
        return
    try:
        log_simulation_event(
            label=result.label,
            status=result.status.value,
            cosine_score=result.score,
            note=note,
            log_file=CONFIG.log_file,
        )
    except OSError as exc:
        st.warning(f"Journal local non mis à jour : {exc}")


def init_session_state() -> None:
    st.session_state.setdefault("enrollment_version", 0)
    st.session_state.setdefault("webcam_running", False)


def main() -> None:
    init_session_state()

    st.markdown(
        """
        <div class="main-header">
            <h1>🧪 FaceGate AI — Prototype de Reconnaissance Faciale</h1>
            <p>Simulation pédagogique locale · OpenCV (Haar Cascade) · VGG19 (TensorFlow/Keras) · Similarité cosinus</p>
        </div>
        <div class="warning-banner">
            <strong>Avertissement :</strong> Ce projet est un <strong>prototype pédagogique de simulation</strong>.
            Il ne constitue <strong>pas</strong> un système de contrôle d'accès sécurisé de production
            (aucun anti-spoofing/liveness, embeddings ImageNet génériques, stockage local non chiffré).
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        with st.spinner("Chargement du détecteur Haar Cascade et de VGG19 (Transfer Learning)..."):
            face_detector = get_face_detector()
            vgg_model = get_vgg19_model()
    except (ImportError, RuntimeError) as exc:
        st.error(f"Impossible d'initialiser les modèles de vision : {exc}")
        st.info(
            "Vérifiez votre installation locale : `pip install -r requirements.txt` "
            "(Python 3.10–3.12 recommandé avec TensorFlow et OpenCV)."
        )
        return

    report = load_enrollment_report(
        str(CONFIG.known_faces_dir),
        st.session_state["enrollment_version"],
        face_detector,
        vgg_model,
    )

    # --- Sidebar ---
    with st.sidebar:
        st.markdown("### ⚙️ Paramètres de simulation")
        threshold = st.slider(
            "Seuil de similarité cosinus",
            CONFIG.min_similarity_threshold,
            CONFIG.max_similarity_threshold,
            CONFIG.default_similarity_threshold,
            CONFIG.threshold_step,
            help=(
                "Score brut dans [-1, 1]. Plus le seuil est élevé, plus la règle de simulation "
                "est stricte. Ce score n'est ni une probabilité ni un taux de précision."
            ),
        )
        ambiguity_margin = st.slider(
            "Marge anti-ambiguïté (top-1 − top-2)",
            0.0,
            0.25,
            CONFIG.ambiguity_margin,
            0.01,
            help=(
                "Refuse la simulation si deux profils distincts obtiennent des scores trop proches."
            ),
        )
        enable_logging = st.checkbox(
            "Enregistrer les événements dans simulation_log.csv (local)",
            value=False,
        )
        show_log = st.checkbox("Afficher le journal local", value=False)

        st.markdown("---")
        st.markdown("### 📊 Base locale (non versionnée)")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(
                f'<div class="stat-box"><h3>{report.profile_count}</h3><p>Profils</p></div>',
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                f'<div class="stat-box"><h3>{report.image_count}</h3><p>Images valides</p></div>',
                unsafe_allow_html=True,
            )
        if report.warnings:
            with st.expander(f"⚠️ {len(report.warnings)} avertissement(s) d'enrôlement"):
                for msg in report.warnings:
                    st.caption(msg)

        st.markdown("---")
        st.markdown("### ➕ Enrôler un profil de test local")
        st.caption("Utilisez uniquement des images fictives ou autorisées.")
        new_name = st.text_input("Identifiant de profil (ex. User_A)")
        uploaded_files = st.file_uploader(
            "Photo(s) frontale(s) — JPG/PNG, max 5 Mo",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
        )
        if st.button("💾 Enregistrer localement", use_container_width=True):
            if not new_name or not uploaded_files:
                st.warning("Renseignez un identifiant et sélectionnez au moins une image.")
            else:
                items = [(f.name, f.getvalue()) for f in uploaded_files]
                try:
                    result = save_uploaded_face_images(
                        new_name,
                        items,
                        known_faces_dir=CONFIG.known_faces_dir,
                        config=CONFIG,
                        face_validator=lambda rgb: len(detect_faces(rgb, face_detector)),
                    )
                    if result.rejected:
                        st.session_state["last_upload_warnings"] = result.rejected
                    else:
                        st.session_state.pop("last_upload_warnings", None)
                    if result.saved_paths:
                        st.success(
                            f"{len(result.saved_paths)} image(s) enregistrée(s) localement "
                            f"pour `{result.sanitized_name}`."
                        )
                        st.session_state["enrollment_version"] += 1
                        st.rerun()
                except ValidationError as exc:
                    st.error(str(exc))

        for err in st.session_state.get("last_upload_warnings", []):
            st.warning(f"Image rejetée : {err}")

    if report.profile_count == 0:
        st.info(
            "Aucun profil de référence valide n'est présent dans `Known_faces/`. "
            "Ajoutez des profils de test autorisés via la barre latérale."
        )

    tab_capture, tab_stream = st.tabs(
        ["📸 Capture / Image (recommandé, non bloquant)", "🎥 Flux webcam local (session bornée)"]
    )

    with tab_capture:
        st.caption(
            "Mode recommandé : aucune boucle bloquante. La webcam est gérée directement par "
            "le navigateur ou relâchée immédiatement après la capture."
        )
        source_mode = st.radio(
            "Source d'image",
            ["Capture webcam (navigateur)", "Importer une image (JPG/PNG)", "Capture OpenCV unique"],
            horizontal=True,
        )
        rgb_image: np.ndarray | None = None
        source_note = ""

        if source_mode == "Capture webcam (navigateur)":
            cam_file = st.camera_input("Prendre une photo de test")
            if cam_file is not None:
                try:
                    pil_img = load_and_validate_image(cam_file.getvalue(), filename="capture.jpg", max_bytes=CONFIG.max_upload_bytes)
                    rgb_image = np.asarray(pil_img, dtype=np.uint8)
                    source_note = "camera_input"
                except ValidationError as exc:
                    st.error(f"Capture invalide : {exc}")
        elif source_mode == "Importer une image (JPG/PNG)":
            img_file = st.file_uploader("Choisir une image de test", type=["jpg", "jpeg", "png"], key="probe_upload")
            if img_file is not None:
                try:
                    pil_img = load_and_validate_image(
                        img_file.getvalue(),
                        filename=img_file.name,
                        max_bytes=CONFIG.max_upload_bytes,
                    )
                    rgb_image = np.asarray(pil_img, dtype=np.uint8)
                    source_note = "image_upload"
                except ValidationError as exc:
                    st.error(f"Image invalide : {exc}")
        else:
            if st.button("📷 Capturer une image (OpenCV)", use_container_width=False):
                try:
                    rgb_image = capture_single_frame_rgb(camera_index=0)
                    source_note = "opencv_snapshot"
                except (CameraError, ImportError) as exc:
                    st.error(str(exc))

        if rgb_image is not None:
            col_img, col_res = st.columns([2, 1])
            detections = analyze_rgb_image(
                rgb_image,
                face_detector,
                vgg_model,
                report,
                threshold=threshold,
                ambiguity_margin=ambiguity_margin,
            )
            annotated = annotate_rgb_image(rgb_image, detections)
            with col_img:
                st.image(annotated, channels="RGB", use_container_width=True)
            with col_res:
                st.markdown("#### Résultat de la simulation")
                if not detections:
                    st.warning("Aucun visage détecté dans l'image. Essayez un cadrage frontal bien éclairé.")
                else:
                    if len(detections) > 1:
                        st.info(f"{len(detections)} visages détectés — chaque visage est évalué séparément.")
                    for _bbox, res in detections:
                        render_match_card(res)
                        safe_log(res, source_note, enable_logging)

    with tab_stream:
        st.caption(
            "Session locale bornée en nombre d'images et en durée. "
            "La caméra est systématiquement libérée dans un bloc `finally` en cas d'arrêt ou d'erreur."
        )
        max_frames = st.slider(
            "Nombre maximal d'images par session",
            min_value=10,
            max_value=CONFIG.max_webcam_frames_limit,
            value=CONFIG.default_webcam_max_frames,
            step=10,
        )
        b_start, b_stop = st.columns(2)
        with b_start:
            if st.button("▶️ Démarrer la session bornée", use_container_width=True):
                st.session_state["webcam_running"] = True
        with b_stop:
            if st.button("⏹️ Arrêter", use_container_width=True):
                st.session_state["webcam_running"] = False

        if st.session_state["webcam_running"]:
            frame_placeholder = st.empty()
            status_placeholder = st.empty()
            progress = st.progress(0.0)
            last_log_time: dict[str, float] = {}
            start_ts = time.monotonic()
            frames_read = 0

            try:
                with webcam_session(camera_index=0) as cap:
                    while (
                        st.session_state["webcam_running"]
                        and frames_read < max_frames
                        and (time.monotonic() - start_ts) < CONFIG.max_webcam_duration_seconds
                    ):
                        rgb_frame = read_frame_rgb(cap)
                        if rgb_frame is None:
                            st.warning("Lecture vidéo interrompue : aucune image reçue.")
                            break

                        frames_read += 1
                        detections = analyze_rgb_image(
                            rgb_frame,
                            face_detector,
                            vgg_model,
                            report,
                            threshold=threshold,
                            ambiguity_margin=ambiguity_margin,
                        )
                        annotated = annotate_rgb_image(rgb_frame, detections)
                        frame_placeholder.image(annotated, channels="RGB", use_container_width=True)
                        progress.progress(min(1.0, frames_read / max_frames))

                        with status_placeholder.container():
                            if not detections:
                                st.info("En attente : aucun visage détecté.")
                            else:
                                now_mono = time.monotonic()
                                for _bbox, res in detections:
                                    render_match_card(res)
                                    last_ts = last_log_time.get(res.label, -999.0)
                                    if (now_mono - last_ts) >= CONFIG.log_cooldown_seconds:
                                        safe_log(res, "webcam_bounded", enable_logging)
                                        last_log_time[res.label] = now_mono
            except (CameraError, ImportError) as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Erreur pendant la session webcam : {exc}")
            finally:
                st.session_state["webcam_running"] = False
                st.info(f"Session terminée ({frames_read} image(s) traitée(s)). Webcam libérée.")

    if show_log:
        st.markdown("---")
        st.markdown("### 📋 Journal local de simulation")
        log_df = read_simulation_log(CONFIG.log_file, max_rows=CONFIG.max_log_rows_display)
        if log_df.empty:
            st.caption("Aucun événement enregistré dans `simulation_log.csv`.")
        else:
            st.dataframe(log_df, use_container_width=True)


if __name__ == "__main__":
    main()
