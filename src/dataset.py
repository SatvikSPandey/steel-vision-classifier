import os
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image


# These are the exact mean and std values from ImageNet
# We use them because ResNet-18 was pretrained on ImageNet
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# The 6 defect classes in alphabetical order
# This order must stay consistent everywhere in the project
CLASS_NAMES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches"
]


def get_transforms(mode: str):
    """
    Returns the appropriate torchvision transform pipeline.
    mode = 'train' → includes augmentation (flips, rotation)
    mode = 'val'   → only resize and normalize, no augmentation
    We never augment validation data because we want a clean,
    consistent measurement of how well the model performs.
    """
    if mode == "train":
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        ])
    else:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        ])


class SteelDefectDataset(Dataset):
    """
    Custom PyTorch Dataset for the NEU Metal Surface Defect images.

    Expects this folder structure:
        root_dir/
            crazing/       ← folder name = class name
            inclusion/
            patches/
            pitted_surface/
            rolled-in_scale/
            scratches/

    Each image's label is derived from its parent folder name.
    """

    def __init__(self, root_dir: str, mode: str = "train"):
        """
        root_dir : path to the images folder (train or validation)
        mode     : 'train' or 'val' — controls which transforms are applied
        """
        self.root_dir  = root_dir
        self.mode      = mode
        self.transform = get_transforms(mode)

        # Build a list of (image_path, class_index) tuples
        # class_index is the position of the class in CLASS_NAMES
        self.samples = []

        for class_idx, class_name in enumerate(CLASS_NAMES):
            class_folder = os.path.join(root_dir, class_name)

            if not os.path.isdir(class_folder):
                raise FileNotFoundError(
                    f"Expected folder not found: {class_folder}"
                )

            for filename in os.listdir(class_folder):
                if filename.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                    img_path = os.path.join(class_folder, filename)
                    self.samples.append((img_path, class_idx))

    def __len__(self):
        # Total number of images across all classes
        return len(self.samples)

    def __getitem__(self, index):
        """
        Loads one image by index.
        Returns:
            image : a normalized tensor of shape (3, 224, 224)
            label : integer class index (0–5)
        """
        img_path, label = self.samples[index]

        # Open image and convert to RGB
        # Convert to RGB handles greyscale images that have only 1 channel
        image = Image.open(img_path).convert("RGB")

        # Apply transforms (resize, normalize, augmentation if train)
        image = self.transform(image)

        return image, label