import os
import sys
import torch
import numpy as np
import streamlit as st
from PIL import Image
from huggingface_hub import hf_hub_download
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.model import build_model
from src.dataset import CLASS_NAMES
from src.gradcam import GradCAM, apply_heatmap, preprocess_image

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Steel Vision Classifier",
    page_icon="🔩",
    layout="wide"
)

# ── Constants ─────────────────────────────────────────────────────────────────
HF_REPO_ID  = "satvikspandey/steel-vision-classifier"
MODEL_FILE  = "best_model.pth"
LOCAL_MODEL = os.path.join(os.path.dirname(__file__), "models", "best_model.pth")

CLASS_DESCRIPTIONS = {
    "crazing"        : "Fine network of cracks on the steel surface caused by thermal stress.",
    "inclusion"      : "Foreign particles embedded in the steel during the manufacturing process.",
    "patches"        : "Irregular discoloured patches caused by uneven rolling or cooling.",
    "pitted_surface" : "Small pits or holes on the surface caused by corrosion or gas bubbles.",
    "rolled-in_scale": "Oxide scale pressed into the surface during hot rolling.",
    "scratches"      : "Linear surface damage caused by abrasion during handling or processing."
}


# ── Model loading ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    """
    Loads the trained ResNet-18 model.
    First tries to load from local models/ folder (for local development).
    Falls back to downloading from Hugging Face Hub (for Streamlit Cloud).
    @st.cache_resource ensures the model is loaded only once per session.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if os.path.exists(LOCAL_MODEL):
        model_path = LOCAL_MODEL
    else:
        with st.spinner("Downloading model from Hugging Face Hub..."):
            model_path = hf_hub_download(repo_id=HF_REPO_ID, filename=MODEL_FILE)

    model = build_model(freeze_backbone=False)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()
    return model, device


# ── UI ────────────────────────────────────────────────────────────────────────
st.title("🔩 Steel Surface Defect Classifier")
st.markdown("**PyTorch · ResNet-18 · Transfer Learning · Grad-CAM**")
st.markdown("---")

# Sidebar
with st.sidebar:
    st.header("About This Project")
    st.markdown("""
    This app classifies steel surface defects using a fine-tuned **ResNet-18** 
    model trained on the **NEU Metal Surface Defect** dataset.
    
    **Model:** ResNet-18 (pretrained on ImageNet)  
    **Dataset:** NEU Metal Surface Defects  
    **Classes:** 6 defect types  
    **Val Accuracy:** 100%  
    **Framework:** PyTorch  
    """)

    st.header("Defect Classes")
    for cls, desc in CLASS_DESCRIPTIONS.items():
        st.markdown(f"**{cls}**  \n{desc}")

    st.markdown("---")
    st.markdown("Built by [Satvik Pandey](https://satvikspandey.netlify.app)")

# Main area
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Upload Image")
    uploaded_file = st.file_uploader(
        "Upload a steel surface image (.jpg, .png, .bmp)",
        type=["jpg", "jpeg", "png", "bmp"]
    )

    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded Image", use_container_width=True)

if uploaded_file:
    with st.spinner("Running inference..."):
        model, device = load_model()

        # Preprocess image for model input
        input_tensor = preprocess_image(image).to(device)

        # Run Grad-CAM
        gradcam     = GradCAM(model)
        cam, predicted_idx, confidence = gradcam.generate(input_tensor)

        # Get top-3 predictions
        with torch.no_grad():
            output = model(input_tensor)
            probs  = torch.nn.functional.softmax(output, dim=1)[0].cpu().numpy()

        top3_idx   = np.argsort(probs)[::-1][:3]
        top3_probs = probs[top3_idx]
        top3_names = [CLASS_NAMES[i] for i in top3_idx]

        # Generate Grad-CAM overlay
        img_array = np.array(image.resize((224, 224)))
        overlay   = apply_heatmap(img_array, cam)

    with col2:
        st.subheader("Results")

        # Prediction badge
        predicted_class = CLASS_NAMES[predicted_idx]
        st.markdown(f"### Predicted Defect: `{predicted_class}`")
        st.markdown(f"**Confidence:** {confidence * 100:.2f}%")
        st.markdown(f"*{CLASS_DESCRIPTIONS[predicted_class]}*")
        st.markdown("---")

        # Top-3 bar chart
        st.subheader("Top-3 Predictions")
        fig, ax = plt.subplots(figsize=(6, 3))
        bars = ax.barh(top3_names[::-1], top3_probs[::-1] * 100, color=["#1f77b4", "#aec7e8", "#d0e4f7"])
        ax.set_xlabel("Confidence (%)")
        ax.set_xlim(0, 100)
        for bar, prob in zip(bars, top3_probs[::-1]):
            ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
                    f"{prob * 100:.1f}%", va="center", fontsize=10)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        st.markdown("---")

        # Grad-CAM
        st.subheader("Grad-CAM Heatmap")
        st.markdown("*Highlights the regions the model focused on to make its prediction.*")
        st.image(overlay, caption="Grad-CAM Overlay", use_container_width=True)

else:
    with col2:
        st.subheader("Results")
        st.info("Upload a steel surface image on the left to see the prediction and Grad-CAM heatmap.")
        model, device = load_model()
        st.success("Model loaded and ready.")