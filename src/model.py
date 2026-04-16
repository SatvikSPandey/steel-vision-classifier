import torch
import torch.nn as nn
from torchvision import models


NUM_CLASSES = 6  # crazing, inclusion, patches, pitted_surface, rolled-in_scale, scratches


def build_model(num_classes: int = NUM_CLASSES, freeze_backbone: bool = True):
    """
    Loads a pretrained ResNet-18 and modifies it for our 6-class defect classification task.

    Steps:
    1. Load ResNet-18 with ImageNet pretrained weights
    2. Freeze all layers so their weights don't change during training
    3. Replace the final FC layer with a new one for our 6 classes
    4. The new FC layer is unfrozen by default — only it gets trained initially

    Args:
        num_classes     : number of output classes (6 for our dataset)
        freeze_backbone : if True, freeze all layers except the final FC layer

    Returns:
        model : modified ResNet-18 ready for fine-tuning
    """

    # Load ResNet-18 with pretrained ImageNet weights
    # weights=ResNet18_Weights.DEFAULT downloads the best available pretrained weights
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

    if freeze_backbone:
        # Freeze every parameter in the model
        # This means backpropagation will not update these weights
        for param in model.parameters():
            param.requires_grad = False

    # ResNet-18's final layer is model.fc
    # Originally: Linear(in_features=512, out_features=1000)
    # We replace it with: Linear(in_features=512, out_features=6)
    # Since we just created this layer, requires_grad=True by default
    in_features = model.fc.in_features  # this is 512 for ResNet-18
    model.fc = nn.Linear(in_features, num_classes)

    return model


def unfreeze_all(model):
    """
    Unfreezes all layers in the model.
    Called after initial training of the FC layer —
    allows full fine-tuning of the entire network with a lower learning rate.
    """
    for param in model.parameters():
        param.requires_grad = True
    return model


def count_trainable_params(model):
    """
    Utility to count how many parameters are currently trainable.
    Useful for verifying freeze/unfreeze worked correctly.
    """
    total    = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


if __name__ == "__main__":
    # Quick sanity check — run this file directly to verify the model builds correctly
    model = build_model()
    total, trainable = count_trainable_params(model)
    print(f"Model      : ResNet-18 (pretrained)")
    print(f"Total params    : {total:,}")
    print(f"Trainable params: {trainable:,}")
    print(f"Final layer : {model.fc}")