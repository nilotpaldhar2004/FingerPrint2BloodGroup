---
title: FingerPrint2BloodGroup
emoji: 🩸
colorFrom: blue
colorTo: purple
sdk: docker
pinned: false
---

# 🩸 FingerPrint2BloodGroup

> **Research Demo** — Predicting blood group from fingerprint images using a ResNet-50 model.

[![HuggingFace Space](https://img.shields.io/badge/🤗%20HuggingFace-Space-blue)](https://huggingface.co/spaces/nilotpaldhar2004/fingerprint-blood-group)
[![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-green?logo=fastapi)](https://fastapi.tiangolo.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2-red?logo=pytorch)](https://pytorch.org/)

---

## ⚠️ Disclaimer

This project is a **research and portfolio demonstration only**.  
Current validation accuracy is **~87.22%** (test: 87.00%). This model is **not suitable for clinical or diagnostic use**. Do not make any medical decisions based on its output.

---

## 🧠 What It Does

Upload a fingerprint image → the model predicts the corresponding blood group along with:

- **Predicted class** with confidence score
- **Class probability bar chart** (all 8 blood groups)
- **Grad-CAM heatmap** showing which regions of the fingerprint the model focused on

---

## 🏗️ Model Architecture

| Component | Detail |
|-----------|--------|
| Backbone | ResNet-50 |
| Fine-tuning | `layer3` and `layer4` are trainable; earlier backbone layers are frozen |
| Classifier | 2048 → 1024 → 512 → 128 → 64 → 8 |
| Classifier details | Batch normalization after 1024; ReLU activations; dropout rates 0.4, 0.2, and 0.1 |
| Loss | CrossEntropyLoss |
| Optimizer | Adam (lr=0.0001) |
| Input size | 448 × 448 × 3 |

---

## 📊 Training Results

| Epoch | Val Accuracy |
|-------|-------------|
| 1     | 34.67%      |
| 10    | 67.11%      |
| 22    | 84.00%      |
| 31    | 85.78%      |
| 74    | 86.11%      |
| 85    | **87.22%** ⭐ |

Training set: 4200 samples | Val: 900 | Test: 900 | Batch: 32 | Early stop: epoch 86/100

---

## 🗂️ Project Structure

```
FingerPrint2BloodGroup/
├── main.py
├── index.html
├── requirements.txt
├── Dockerfile
├── Finger Print Based Blood group.ipynb
├── LICENSE
├── .gitignore
└── .github/
    └── workflows/
        └── deploy_to_hf.yml
```

The runtime also requires `blood_group_resnet50_best.pth` and `blood_group_classes.npy` in the repository root. These files are not included in this repository by default.

---

## 🚀 Local Setup

```bash
# Clone
 git clone https://github.com/nilotpaldhar2004/FingerPrint2BloodGroup.git
cd FingerPrint2BloodGroup

# Install dependencies
pip install -r requirements.txt

# Place blood_group_resnet50_best.pth and blood_group_classes.npy in the repository root

# Run
uvicorn main:app --reload --port 8000

# Open http://localhost:8000
```

---

## 🐳 Docker

The model files must be present in the repository root before building the image; the Dockerfile copies both files into the image.

```bash
docker build -t fingerprint-blood-group .
docker run -p 7860:7860 fingerprint-blood-group
# Open http://localhost:7860
```

---

## ☁️ Deploy to Hugging Face Space

1. Create the `nilotpaldhar2004/fingerprint-blood-group` Space with the **Docker** SDK.
2. Add the `HF_TOKEN` GitHub Actions secret with a Hugging Face write token.
3. Ensure both model files are available in the GitHub checkout before the workflow runs. The Dockerfile requires them, and `.gitignore` excludes `*.pth` and `*.npy`; use Git LFS or update the workflow to retrieve the files as artifacts.
4. Push to `main` or run the `Sync to HuggingFace Space` workflow manually.

The workflow currently pushes the GitHub `main` branch to the Space. Uploading model files only through the Hugging Face web UI is not sufficient for this workflow, because a later push mirrors the GitHub branch to the Space.

---

## 🛠️ Tech Stack

- **Backend:** FastAPI, PyTorch, torchvision, OpenCV
- **Frontend:** Vanilla HTML/CSS/JS (no framework)
- **Explainability:** Grad-CAM on `layer4[-1]` of ResNet-50
- **Deployment:** Docker · Hugging Face Spaces · GitHub Actions

---

## 👤 Author

**Nilotpal** — CS | AI/ML  
[Hugging Face](https://huggingface.co/nilotpaldhar2004) · [GitHub](https://github.com/nilotpaldhar2004)

---

## 📄 License

MIT License — free to use for educational and research purposes.
