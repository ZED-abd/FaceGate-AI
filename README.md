# FaceGate AI

Educational local face-recognition **simulation** prototype built with **OpenCV (Haar Cascade)**, **pre-trained VGG19 (TensorFlow/Keras)**, **cosine similarity**, and **Streamlit**.

> **Disclaimer — Educational Prototype Only**
> FaceGate AI simulates an access-decision workflow for learning and portfolio demonstration. It is **not** a production security or physical access control system: it has no liveness/anti-spoofing detection, uses generic ImageNet features rather than a metric-learned face-recognition backbone, and stores local test artifacts unencrypted.

---

## Résumé (Français)

**FaceGate AI** est un prototype pédagogique local de reconnaissance faciale fonctionnant avec **OpenCV (Haar Cascade)**, **VGG19 pré-entraîné sur ImageNet (TensorFlow/Keras, extracteur figé 512D)**, la **similarité cosinus** et **Streamlit**.
- L'ancienne description mentionnant `dlib` a été corrigée : **`dlib` n'est pas utilisé** dans ce dépôt.
- La logique métier est séparée en modules testables (`src/facegate/`) : validation/sanitisation, traitement d'image, extraction de caractéristiques & matching anti-ambiguïté, stockage local, journalisation CSV sécurisée et gestion fiable de la webcam (`try/finally`).
- L'interface privilégie la capture/import d'image non bloquante (`st.camera_input` / upload) et borne toute session webcam locale.
- Les décisions affichées sont explicitement présentées comme des **simulations** basées sur un **score de similarité cosinus brut dans `[-1, 1]`** (ni une probabilité, ni un taux de précision).
- Aucune photo biométrique, identité réelle ou donnée de journal n'est versionnée.

---

## Objective

Demonstrate a clean, modular, testable Python computer-vision pipeline that:
1. Detects frontal faces in RGB images using OpenCV's Haar Cascade classifier.
2. Extracts 512-dimensional feature vectors using frozen convolutional layers of pre-trained **VGG19** (`include_top=False` + `GlobalAveragePooling2D`).
3. Compares embeddings against locally enrolled reference profiles using raw **cosine similarity** with both a configurable threshold and an inter-identity ambiguity margin.
4. Presents decisions transparently in a **Streamlit** UI as an **educational simulation**, never as a verified identity or security gate.

---

## Pipeline Architecture

```mermaid
flowchart LR
    A["Input Image / Bounded Webcam Frame"] --> B["Validation & RGB Conversion<br/>(PIL, size & extension checks)"]
    B --> C["Frontal Face Detection<br/>(OpenCV Haar Cascade)"]
    C --> D["Face Crop (+15% margin)<br/>& Resize to 224x224"]
    D --> E["VGG19 Preprocessing<br/>& Feature Extraction (512-D)"]
    E --> F["Cosine Similarity<br/>vs Local Reference Profiles"]
    F --> G{"Threshold &<br/>Ambiguity Margin"}
    G -->|"score >= threshold<br/>& gap >= margin"| H["Simulation: AUTHORIZED"]
    G -->|"top-1 - top-2 < margin"| I["Simulation: DENIED (AMBIGUOUS)"]
    G -->|"score < threshold<br/>or empty base"| J["Simulation: DENIED (UNKNOWN)"]
    G -->|"NaN / zero-norm /<br/>dim mismatch"| K["Simulation: DENIED (INVALID)"]
    H --> L["Annotated RGB Output<br/>+ Optional Local CSV Log"]
    I --> L
    J --> L
    K --> L
```

### Understanding Cosine Similarity vs Probability

The score displayed in the UI (`cos = 0.xx`) is the **raw cosine similarity** between two feature vectors $\mathbf{u}$ and $\mathbf{v}$:

$$\text{cos}(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|_2 \, \|\mathbf{v}\|_2} \in [-1, 1]$$

- It is **not** a calibrated probability (e.g. `0.72` does **not** mean "72% chance it is User_A").
- It is **not** an accuracy rate or benchmark score.
- No recognition accuracy, FAR, or FRR is claimed in this repository because no standardized biometric evaluation dataset was run.

---

## Tech Stack

| Layer | Technology | Role |
|---|---|---|
| Face detection | **OpenCV** (`haarcascade_frontalface_default.xml`) | Fast frontal face bounding-box detection |
| Feature extraction | **TensorFlow / Keras (`VGG19`, ImageNet weights)** | Frozen CNN feature extractor + `GlobalAveragePooling2D` (512-D vector) |
| Matching | **NumPy** | Raw cosine similarity + ambiguity margin across distinct profiles |
| Image I/O & validation | **Pillow**, **NumPy** | Safe decoding, bomb/size limits, RGB conversion |
| Local logging | **Pandas** | Sanitized CSV simulation log (`simulation_log.csv`, gitignored) |
| Web UI | **Streamlit** | Non-blocking capture/upload UI + bounded local webcam session |
| Testing & CI | **Pytest**, **GitHub Actions** | Synthetic/mocked unit tests across Python 3.11, 3.12, and 3.13 |

> **Correction:** Earlier documentation mentioned `dlib` (and leftover LFS/system config files referenced `*.dat`, `cmake`, and `build-essential`). **`dlib` is not used anywhere in the application** and those leftovers have been removed.

---

## Project Structure

```text
FaceGate-AI/
├── app.py                        # Streamlit UI (simulation modes, settings, safe enrollment)
├── src/
│   └── facegate/
│       ├── __init__.py           # Public package exports
│       ├── config.py             # Immutable AppConfig defaults
│       ├── validation.py         # Name sanitization, upload checks, CSV formula guard
│       ├── image_processing.py   # Haar Cascade loading/detection, cropping, VGG19 prep
│       ├── features.py           # Lazy VGG19 loader, embedding extraction, matching logic
│       ├── storage.py            # Local enrollment reports & sanitized simulation CSV log
│       └── camera.py             # Safe webcam context manager (finally release) & annotation
├── tests/
│   ├── conftest.py               # Synthetic image builders & mocked CV2/VGG19/camera fakes
│   ├── test_validation.py
│   ├── test_image_processing.py
│   ├── test_features.py
│   ├── test_storage.py
│   ├── test_camera.py
│   └── test_app_smoke.py
├── Known_faces/
│   └── .gitkeep                  # Empty placeholder (all contents are gitignored)
├── .github/workflows/ci.yml      # GitHub Actions CI (syntax check + mocked pytest)
├── packages.txt                  # Minimal Debian/Ubuntu libs for OpenCV
├── pyproject.toml                # Project metadata & pytest configuration
├── requirements.txt              # Full local runtime dependencies
└── requirements-dev.txt          # Lightweight test/CI dependencies (no TF/webcam)
```

---

## Installation

Python **3.13** is recommended (compatible with Python **3.10 – 3.13** with TensorFlow 2.20+).

```bash
git clone https://github.com/ZED-abd/FaceGate-AI.git
cd FaceGate-AI
python -m venv .venv
```

Activate the virtual environment:
- **Linux / macOS:** `source .venv/bin/activate`
- **Windows (PowerShell):** `.\.venv\Scripts\Activate.ps1`

Install runtime dependencies:
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> **Note:** On headless Linux servers without a webcam, `opencv-python-headless` can be used in place of `opencv-python`.

---

## Running the App

```bash
streamlit run app.py
```

On first launch, Keras downloads pre-trained ImageNet weights for **VGG19** (internet connection required once).

### Available Interaction Modes
1. **Capture / Image (recommended, non-blocking):**
   - Browser webcam snapshot (`st.camera_input`),
   - Image upload (`JPG`/`JPEG`/`PNG`, max 5 MiB),
   - Single OpenCV webcam snapshot (immediately released).
2. **Local Webcam Stream (bounded session):**
   - Runs inside a `webcam_session` context manager guaranteeing `cap.release()` in a `finally` block on stop or error.
   - Bounded by configurable max frames (`10–300`) and max duration (`30s`) to prevent indefinite blocking in Streamlit.

---

## Synthetic Demo Scenario (Fictitious Data Only)

The table below illustrates the simulation decision rules using **purely fictitious** profile names and illustrative synthetic scores (matching the unit tests in `tests/test_features.py`, with `threshold = 0.55` and `ambiguity_margin = 0.05`):

| Case | Reference Profiles | Top-1 Profile & Cosine | Top-2 Profile & Cosine | Decision (Simulation) | Reason |
|---|---|---|---|---|---|
| Clear match | `User_A`, `User_B` | `User_A` (`0.995`) | `User_B` (`0.102`) | `AUTORISÉ (SIMULATION)` | Score >= `0.55` and gap >= `0.05` |
| Multiple photos of same profile | `User_A` (2 refs), `User_B` | `User_A` (`1.000`) | `User_B` (`0.105`) | `AUTORISÉ (SIMULATION)` | Grouped per identity (no self-ambiguity) |
| Unknown subject | `User_A`, `User_B` | `User_A` (`0.099`) | `User_B` (`0.099`) | `REFUSÉ — INCONNU (SIMULATION)` | Best score < `0.55` |
| Ambiguous pair | `User_A`, `User_B` | `User_A` (`0.712`) | `User_B` (`0.702`) | `REFUSÉ — AMBIGU (SIMULATION)` | Top-1 − Top-2 (`0.010`) < `0.05` |
| Zero / NaN embedding | `User_A` | N/A (`0.000`) | — | `REFUSÉ — DONNÉE INVALIDE` | Invalid feature vector |

No real biometric photographs, real identities, or real access logs are included in this repository.

---

## Running Tests & CI

Install lightweight dev dependencies (does **not** require TensorFlow, OpenCV, a webcam, or real photos):

```bash
pip install -r requirements-dev.txt
python -m compileall -q app.py src tests
pytest -v
```

### Continuous Integration
GitHub Actions ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs on pushes and pull requests to `main` (and `refactor/**`) across Python **3.11**, **3.12**, and **3.13**:
1. Installs `requirements-dev.txt`.
2. Checks Python syntax with `compileall`.
3. Runs `pytest -v --cov=src/facegate --cov-report=term-missing` using synthetic images and mocked CV/ML dependencies.

---

## Limitations & Privacy

### Technical Limitations
- **Generic features:** VGG19 weights are trained on ImageNet object categories, not on dedicated face-verification benchmarks (e.g., ArcFace/FaceNet). Separation between visually similar faces is limited.
- **Haar Cascade sensitivity:** Sensitive to head pose, lighting, occlusion, glasses, and resolution.
- **No anti-spoofing:** A printed photo or screen replay is not distinguished from a live person.
- **No biometric accuracy benchmark:** No claim of recognition accuracy, precision, recall, FAR, or FRR is made.
- **Unencrypted local storage:** Test images placed in `Known_faces/` and optional `simulation_log.csv` entries remain plaintext on your local disk.

### Privacy & Security Controls
- `.gitignore` excludes `Known_faces/*` (except `.gitkeep`), `log.csv`, `simulation_log.csv`, `*.csv`, `*.npy`/`*.pkl`/`*.h5`/`*.keras`/`*.dat`, `.env*`, `.streamlit/secrets.toml`, keys, and certificates.
- Profile names are strictly sanitized (`sanitize_person_name`) to block path traversal, Windows reserved names, control characters, and unsafe symbols.
- Uploaded files are checked for extension, size (`<= 5 MiB`), pixel count (`<= 25M`), image integrity (`PIL.Image.verify()`), and optionally single-face presence.
- CSV log cells are prefixed against spreadsheet formula injection (`=`, `+`, `-`, `@`, tab, CR).
- Logging is **disabled by default** in the UI.
