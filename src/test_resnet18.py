"""
CNN inference script for bottle defect detection.
Tests a single image using the trained ResNet18 model.

Script d'inférence CNN pour la détection de défauts sur bouteilles.
"""

import sys
import os
import time
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image


# =============================
# CONFIGURATION
# =============================

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "bottle_resnet18.pth")
IMG_SIZE = 224
DEFECT_THRESHOLD = 0.40

# Important : même ordre que ImageFolder
# Mapping affiché pendant l'entraînement : {'defect': 0, 'good': 1}
CLASS_NAMES = ["defect", "good"]


def get_transform():
    """Return the image transform for inference."""
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


def load_model(model_path=MODEL_PATH, device=None):
    """Load the trained ResNet18 model.
    
    Args:
        model_path: Path to the .pth weights file.
        device: torch device. Auto-detected if None.
    
    Returns:
        Tuple of (model, device).
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = models.resnet18(weights=None)
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, len(CLASS_NAMES))
    
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model = model.to(device)
    model.eval()
    
    return model, device


def predict_single_image(image_path, model, device, transform=None, class_names=None):
    """Predict the class of a single image.
    
    Args:
        image_path: Path to the image file (str or PIL.Image).
        model: Loaded PyTorch model.
        device: torch device.
        transform: Image transform. Uses default if None.
        class_names: List of class names. Uses default if None.
    
    Returns:
        Dict with keys:
        - label: predicted class name
        - confidence: confidence percentage
        - prob_defect: probability of defect class
        - prob_good: probability of good class
        - inference_time_ms: inference time in milliseconds
    """
    if transform is None:
        transform = get_transform()
    if class_names is None:
        class_names = CLASS_NAMES
    
    # Load image
    if isinstance(image_path, str):
        image = Image.open(image_path).convert("RGB")
    else:
        image = image_path.convert("RGB")
    
    input_tensor = transform(image).unsqueeze(0).to(device)
    
    # Inference with timing
    start_time = time.time()
    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)
    inference_time_ms = (time.time() - start_time) * 1000
    
    prob_defect = probabilities[0][0].item()
    prob_good = probabilities[0][1].item()
    
    # Seuil plus sensible aux défauts
    if prob_defect >= DEFECT_THRESHOLD:
        pred_label = "defect"
        confidence = prob_defect * 100
    else:
        pred_label = "good"
        confidence = prob_good * 100
    
    return {
        "label": pred_label,
        "confidence": confidence,
        "prob_defect": prob_defect,
        "prob_good": prob_good,
        "inference_time_ms": inference_time_ms,
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Utilisation : python test_resnet18.py chemin_image")
        sys.exit(1)
    
    image_path = sys.argv[1]
    
    if not os.path.exists(image_path):
        print(f"Erreur : fichier introuvable : {image_path}")
        sys.exit(1)
    
    print("Device utilisé :", end=" ")
    model, device = load_model()
    print(device)
    
    result = predict_single_image(image_path, model, device)
    
    print("\nRésultat de prédiction")
    print("----------------------")
    print(f"Image : {image_path}")
    print(f"Probabilité DEFECT : {result['prob_defect'] * 100:.2f}%")
    print(f"Probabilité GOOD   : {result['prob_good'] * 100:.2f}%")
    print(f"Prédiction : {result['label'].upper()}")
    print(f"Confiance : {result['confidence']:.2f}%")
    print(f"Temps d'inférence : {result['inference_time_ms']:.1f}ms")
    print(f"Seuil DEFECT utilisé : {DEFECT_THRESHOLD}")
