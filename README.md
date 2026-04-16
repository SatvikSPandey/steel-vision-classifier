# 🔩 Steel Surface Defect Classifier

A production-grade industrial computer vision system built entirely in **PyTorch** that classifies steel surface defects in real time, with **Grad-CAM explainability** showing exactly which regions of the surface triggered the prediction.

🚀 **[Live Demo](https://steel-vision-classifier-satvik.streamlit.app)**

---

## 📌 Why This Project

Modern manufacturing quality control relies on automated visual inspection. This project demonstrates a complete ML pipeline — from raw image data to a deployed, explainable classifier — targeting industrial defect detection use cases relevant to companies like **Siemens**, **Infineon**, and **Bosch**.

This project deliberately uses **PyTorch** (not TensorFlow/Keras) to demonstrate framework-level versatility, and implements a **custom training loop** rather than high-level wrappers — showing deep understanding of how gradient-based learning actually works.

---

## 🏗️ Architecture

Raw Images (NEU Metal Surface Defect Dataset)
│
▼
┌─────────────────────────────┐
│   Data Pipeline             │
│   Custom PyTorch Dataset    │
│   Augmentation + Normalize  │
│   DataLoader (batching)     │
└─────────────┬───────────────┘
│
▼
┌─────────────────────────────┐
│   ResNet-18 (Pretrained)    │
│   Backbone frozen initially │
│   FC layer → 6 classes      │
└─────────────┬───────────────┘
│
▼
┌─────────────────────────────┐
│   Two-Phase Training Loop   │
│   Phase 1: FC head only     │
│   Phase 2: Full fine-tune   │
│   Adam + ReduceLROnPlateau  │
└─────────────┬───────────────┘
│
▼
┌─────────────────────────────┐
│   Evaluation                │
│   Per-class Precision/      │
│   Recall/F1 + Confusion     │
│   Matrix                    │
└─────────────┬───────────────┘
│
▼
┌─────────────────────────────┐
│   Grad-CAM Explainability   │
│   Heatmap overlay showing   │
│   model attention regions   │
└─────────────┬───────────────┘
│
▼
┌─────────────────────────────┐
│   Deployment                │
│   Model → Hugging Face Hub  │
│   App → Streamlit Cloud     │
└─────────────────────────────┘

---

## 🧠 Key Concepts Demonstrated

**Custom PyTorch Training Loop** — Unlike Keras's `model.fit()`, the training loop is written from scratch: zero gradients → forward pass → loss → backward pass → optimizer step. This is what production PyTorch code looks like.

**Transfer Learning with Two-Phase Fine-tuning** — ResNet-18 pretrained on ImageNet is loaded, backbone is frozen, only the final FC layer (512 → 6) is trained first. Then the entire network is unfrozen and fine-tuned at a lower learning rate to avoid destroying pretrained features.

**Grad-CAM Explainability** — Gradient-weighted Class Activation Mapping hooks into the final convolutional layer to produce heatmaps showing which image regions the model focused on. Critical for industrial inspection where operators need to know *where* the defect is.

**MLOps Separation** — Model weights are hosted on Hugging Face Hub (model registry), application code is on GitHub. The Streamlit app downloads the model at startup. This mirrors how production ML deployments are structured.

---

## 📊 Results

| Metric | Score |
|--------|-------|
| Validation Accuracy | **100%** |
| Precision (macro avg) | **1.00** |
| Recall (macro avg) | **1.00** |
| F1 Score (macro avg) | **1.00** |

Per-class performance — all 6 defect classes achieved perfect precision, recall, and F1 on the 360-image validation set.

---

## 🗂️ Dataset

**NEU Metal Surface Defect Database** — A benchmark dataset widely used in industrial computer vision research.

| Class | Description |
|-------|-------------|
| `crazing` | Fine network of cracks from thermal stress |
| `inclusion` | Foreign particles embedded during manufacturing |
| `patches` | Irregular discoloured patches from uneven rolling |
| `pitted_surface` | Small pits from corrosion or gas bubbles |
| `rolled-in_scale` | Oxide scale pressed in during hot rolling |
| `scratches` | Linear damage from handling or processing |

1,800 images total — 200 per class, pre-split into train/validation sets.

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|------------|
| Framework | PyTorch + torchvision |
| Model | ResNet-18 (pretrained ImageNet) |
| Explainability | Grad-CAM |
| Image Processing | OpenCV, Pillow |
| Metrics | scikit-learn |
| App | Streamlit |
| Model Hosting | Hugging Face Hub |
| Deployment | Streamlit Cloud |

---

## 📁 Project Structure

steel-vision-classifier/
├── src/
│   ├── dataset.py        # Custom PyTorch Dataset + transforms
│   ├── model.py          # ResNet-18 with modified classification head
│   ├── train.py          # Two-phase training loop
│   ├── evaluate.py       # Metrics + confusion matrix
│   └── gradcam.py        # Grad-CAM implementation
├── app.py                # Streamlit app
├── requirements.txt
├── .streamlit/
│   └── config.toml
└── .gitignore

---

## 🚀 Run Locally

```bash
git clone https://github.com/SatvikSPandey/steel-vision-classifier.git
cd steel-vision-classifier
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

---

## 👤 Author

**Satvik Pandey** — AI Engineer | Python Developer | LLM Systems  
[Portfolio](https://satvikspandey.netlify.app) · [LinkedIn](https://www.linkedin.com/in/satvikpandey-433555365) · [GitHub](https://github.com/SatvikSPandey)