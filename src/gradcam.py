import torch
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image
from torchvision import transforms

from src.dataset import IMAGENET_MEAN, IMAGENET_STD


class GradCAM:
    """
    Grad-CAM implementation for ResNet-18.

    How it works:
    1. Register a hook on the last convolutional layer (layer4)
    2. Run a forward pass — the hook captures the feature maps
    3. Run a backward pass for the predicted class — the hook captures the gradients
    4. Average the gradients spatially to get importance weights per channel
    5. Weighted sum of feature maps → activation map
    6. ReLU to keep only positive activations
    7. Resize to input image size and overlay as heatmap
    """

    def __init__(self, model):
        self.model      = model
        self.gradients  = None
        self.activations = None

        # Register hooks on the last conv layer of ResNet-18 (layer4)
        # forward hook  → captures feature maps during forward pass
        # backward hook → captures gradients during backward pass
        target_layer = model.layer4[-1]

        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        # Called automatically during forward pass
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        # Called automatically during backward pass
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor, class_idx=None):
        """
        Generates a Grad-CAM heatmap for the given input tensor.

        Args:
            input_tensor : preprocessed image tensor of shape (1, 3, 224, 224)
            class_idx    : class to explain. If None, uses the predicted class.

        Returns:
            cam          : heatmap as numpy array, shape (224, 224), values 0-1
            predicted_idx: the predicted class index
            confidence   : confidence score for the predicted class
        """
        self.model.eval()

        # Forward pass
        output = self.model(input_tensor)
        probs  = F.softmax(output, dim=1)

        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        confidence = probs[0, class_idx].item()

        # Backward pass for the target class only
        self.model.zero_grad()
        output[0, class_idx].backward()

        # Global average pooling of gradients → importance weight per channel
        # Shape: (num_channels,)
        weights = self.gradients.mean(dim=(2, 3))[0]

        # Weighted combination of forward activation maps
        # Shape: (H, W)
        cam = torch.zeros(self.activations.shape[2:], dtype=torch.float32)
        for i, w in enumerate(weights):
            cam += w * self.activations[0, i]

        # ReLU — only keep positive contributions
        cam = F.relu(cam)

        # Normalize to 0-1
        cam -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()

        cam = cam.numpy()

        # Resize to 224x224 to match input image
        cam = cv2.resize(cam, (224, 224))

        return cam, class_idx, confidence


def apply_heatmap(original_image_rgb: np.ndarray, cam: np.ndarray) -> np.ndarray:
    """
    Overlays a Grad-CAM heatmap on the original image.

    Args:
        original_image_rgb : original image as numpy array (H, W, 3), RGB, uint8
        cam                : Grad-CAM map as numpy array (H, W), values 0-1

    Returns:
        overlay : blended image as numpy array (H, W, 3), RGB, uint8
    """
    # Convert CAM to a colour heatmap (jet colormap)
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    # Resize original image to 224x224 if needed
    original_resized = cv2.resize(original_image_rgb, (224, 224))

    # Blend heatmap with original image
    overlay = cv2.addWeighted(original_resized, 0.5, heatmap, 0.5, 0)

    return overlay


def preprocess_image(image: Image.Image) -> torch.Tensor:
    """
    Applies the same validation transforms used during training.
    Returns a tensor of shape (1, 3, 224, 224) ready for the model.
    """
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])
    return transform(image).unsqueeze(0)  # add batch dimension