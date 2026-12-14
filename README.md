# 🔍 Face Pore Analyzer

[![Streamlit App](https://streamlit.io)](https://streamlit.app)
[![Keep Streamlit App Alive](https://github.com)](https://github.com)
![Python](https://shields.io)
![PyTorch](https://shields.io)
![Docker](https://shields.io)

An end-to-end Computer Vision and Deep Learning web application for automated facial skin segmentation and pore condition analysis.

👉 **[Open Live Demo](https://streamlit.app)**

---

## 📌 Overview

**Face Pore Analyzer** takes a facial image, isolates relevant skin zones using semantic segmentation combined with classical Computer Vision filtering, extracts localized skin patches, and classifies pore conditions using a convolutional neural network.

The project covers the full ML engineering lifecycle: dataset curation, leakage-free validation, model training from scratch, containerization, and automated cloud uptime monitoring.

---

## ⚙️ Processing Pipeline

```text
Input Image ──▶ Facial Segmentation (BiSeNet) ──▶ Nostril & Artifact Filtering (OpenCV)
                                                               │
Final Visualization & Metrics ◀── Patch Classification (ResNet) ◀── Skin Patch Extraction
```

1. **Facial Region Segmentation (`BiSeNet`):** Segments anatomical facial zones and isolates target skin areas while excluding eyes, lips, hair, and background.
2. **Classical CV Refinement (`OpenCV`):** Filters out nostril regions from the segmented nose mask to eliminate false positives during skin analysis.
3. **Patch Extraction:** Crops target skin zones into standardized patches for localized evaluation.
4. **Pore Condition Classification (`ResNet`):** Evaluates each skin patch using a ResNet architecture trained from scratch.
5. **Interactive Visualization (`Streamlit`):** Aggregates patch-level predictions and renders visual masks and summary statistics in the web UI.

---

## 🏆 Key Results & Engineering Highlights

* **Validation Performance:** Achieved **F1 = 0.9254** on the hold-out validation set.
* **Strict Data Leakage Prevention:** Dataset splitting was performed strictly at the **patient level**, ensuring zero overlap of skin patches from the same individual between training and validation sets.
* **Reproducible Environment:** Fully containerized with **Docker** for consistent deployment across environments.
* **Zero-Downtime Cloud Demo:** Configured a **GitHub Actions + Playwright** workflow (`keep-alive.yml`) that checks the Streamlit Cloud instance every 6 hours, automatically wakes the container if idle, and maintains repository activity.

---

## 🛠 Tech Stack

| Category | Technologies |
| :--- | :--- |
| **Deep Learning & CV** | PyTorch, Torchvision, OpenCV, BiSeNet, ResNet |
| **Web Interface** | Streamlit |
| **DevOps & Automation** | Docker, GitHub Actions, Playwright |

---

## 📂 Repository Structure

```text
face-pore-analyzer/
├── .github/workflows/
│   └── keep-alive.yml     # Automated health check & wake-up pipeline
├── examples/              # Sample facial images for quick testing
├── models/                # Trained model weights & architecture definitions
├── src/                   # Segmentation, preprocessing, and inference modules
├── app.py                 # Streamlit web application entry point
├── Dockerfile             # Docker container configuration
└── requirements.txt       # Project dependencies
```

---

## 🚀 Local Installation & Usage

### Option 1: Run with Python

```bash
git clone https://github.com
cd face-pore-analyzer
pip install -r requirements.txt
streamlit run app.py
```

### Option 2: Run with Docker

```bash
git clone https://github.com
cd face-pore-analyzer
docker build -t face-pore-analyzer .
docker run -p 8501:8501 face-pore-analyzer
```

Open `http://localhost:8501` in your browser after starting the server.
