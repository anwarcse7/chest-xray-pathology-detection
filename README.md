<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0d1117,50:0a3060,100:1565c0&height=200&section=header&text=Chest%20X-Ray%20Pathology%20Detection&fontSize=36&fontColor=ffffff&animation=fadeIn&fontAlignY=38&desc=DenseNet121%20CheXNet%20%7C%2014-Class%20Multi-Label%20%7C%20DICOM%20Support&descSize=16&descAlignY=60&descColor=90caf9" width="100%"/>

</div>

<div align="center">

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.12+-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://tensorflow.org/)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)
[![Dataset](https://img.shields.io/badge/Dataset-NIH%20ChestX--ray14-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)](https://nihcc.app.box.com/v/ChestXray-NIHCC)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=for-the-badge&logo=docker&logoColor=white)](/)
[![DICOM](https://img.shields.io/badge/DICOM-Supported-00897B?style=for-the-badge)](/)

</div>

---

## 🫁 Overview

> *Multi-label detection of 14 thoracic pathologies from chest radiographs — replicating and extending the Stanford CheXNet paradigm with Class Activation Maps for spatial lesion localization.*

A single forward pass detects **14 diseases simultaneously**, enabling rapid triage in high-volume radiology settings. Deployed as a containerized FastAPI microservice with native DICOM ingestion.

---

## 🦠 Detectable Pathologies

| # | Pathology | # | Pathology |
|---|-----------|---|-----------|
| 1 | Atelectasis | 8 | Mass |
| 2 | Cardiomegaly | 9 | Nodule |
| 3 | Effusion | 10 | Pneumonia |
| 4 | Infiltration | 11 | Pneumothorax |
| 5 | Consolidation | 12 | COVID-19 |
| 6 | Edema | 13 | Tuberculosis |
| 7 | Emphysema | 14 | Fibrosis |

---

## 🏗️ Architecture

```
Input CXR (224×224×3)  [PA or AP view]
          │
          ▼
  ┌───────────────────────────┐
  │     DenseNet-121          │  ← CheXNet pretrained (NIH)
  │   Dense blocks (1-4)      │
  │   Transition layers       │
  │   Global Avg Pool         │
  └───────────────────────────┘
          │
          ▼
  ┌───────────────────────────┐
  │  14 Sigmoid Outputs       │  ← Multi-label BCE Loss
  │  (independent per class)  │
  └───────────────────────────┘
          │
          ▼
  ┌───────────────────────────┐
  │  Class Activation Maps    │  ← Lesion localization
  │  (per pathology heatmap)  │
  └───────────────────────────┘
```

---

## 📊 Results

| Pathology | AUC-ROC | | Pathology | AUC-ROC |
|-----------|---------|--|-----------|---------|
| Cardiomegaly | **0.912** | | Mass | **0.867** |
| Emphysema | **0.898** | | Pneumothorax | **0.876** |
| Effusion | **0.884** | | Atelectasis | **0.818** |
| Pneumonia | **0.841** | | Nodule | **0.793** |

---

## 🚀 Installation & Usage

```bash
git clone https://github.com/anwarcse7/chest-xray-pathology-detection.git
cd chest-xray-pathology-detection
pip install -r requirements.txt

# Train
python train.py --data-dir data/ --epochs 30

# Run API server
docker build -t cxr-api .
docker run -p 8000:8000 cxr-api

# Predict from DICOM
python inference.py --dicom path/to/study.dcm
```

---

## 📦 Stack

`TensorFlow` `DenseNet121` `CheXNet` `pydicom` `OpenCV` `FastAPI` `Docker` `NumPy` `scikit-learn`

---

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:1565c0,100:0d1117&height=80&section=footer" width="100%"/>

*Built by [Md Anwar Hossain](https://github.com/anwarcse7) · Medical AI Research*

</div>
