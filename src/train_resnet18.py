"""
CNN training script for bottle defect detection using ResNet18 transfer learning.

Script d'entraînement CNN pour la détection de défauts sur bouteilles
en utilisant le transfer learning avec ResNet18.
"""

import os
import copy
import random
import json
import time
import numpy as np

import matplotlib
matplotlib.use('Agg')  # non-interactive backend
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_curve, auc, precision_recall_curve
)
import seaborn as sns
import pandas as pd


# =============================
# CONFIGURATION
# =============================

SEED = 42
DATASET_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
RESULTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "bottle_resnet18.pth")

IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 20
LEARNING_RATE = 0.0001
EARLY_STOP_PATIENCE = 5


def seed_everything(seed=SEED):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_transforms():
    """Return training and validation/test transforms."""
    train_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomRotation(15),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.2),
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    return train_transform, val_transform


def create_data_loaders(dataset_path, train_transform, val_transform):
    """Create train/val/test data loaders with 70/15/15 stratified split."""
    base_dataset = datasets.ImageFolder(dataset_path)
    class_names = base_dataset.classes
    targets = base_dataset.targets
    
    print("Classes détectées :", class_names)
    print("Mapping classes :", base_dataset.class_to_idx)
    
    indices = np.arange(len(targets))
    
    # First split: 70% train, 30% temp
    train_indices, temp_indices = train_test_split(
        indices, test_size=0.30, random_state=SEED, stratify=targets
    )
    
    # Second split: 50/50 of temp -> 15% val, 15% test
    temp_targets = [targets[i] for i in temp_indices]
    val_indices, test_indices = train_test_split(
        temp_indices, test_size=0.50, random_state=SEED, stratify=temp_targets
    )
    
    # Create datasets with appropriate transforms
    train_dataset_full = datasets.ImageFolder(dataset_path, transform=train_transform)
    val_dataset_full = datasets.ImageFolder(dataset_path, transform=val_transform)
    
    train_dataset = Subset(train_dataset_full, train_indices)
    val_dataset = Subset(val_dataset_full, val_indices)
    test_dataset = Subset(val_dataset_full, test_indices)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    print(f"Nombre images train : {len(train_dataset)}")
    print(f"Nombre images validation : {len(val_dataset)}")
    print(f"Nombre images test : {len(test_dataset)}")
    
    return train_loader, val_loader, test_loader, class_names, targets, train_indices


def create_model(num_classes, device):
    """Create and configure the ResNet18 model for transfer learning."""
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    
    # Geler toutes les couches
    for param in model.parameters():
        param.requires_grad = False
    
    # Remplacer la dernière couche pour notre classification
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, num_classes)
    
    # Fine-tuning léger : on dégèle seulement layer4
    for param in model.layer4.parameters():
        param.requires_grad = True
    
    model = model.to(device)
    return model


def train_model(model, train_loader, val_loader, train_dataset, val_dataset,
                class_names, targets, train_indices, device):
    """Train the model with early stopping and LR scheduling."""
    # Class weights
    train_targets = [targets[i] for i in train_indices]
    class_counts = np.bincount(train_targets, minlength=len(class_names))
    class_weights = len(train_targets) / (len(class_names) * class_counts)
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float).to(device)
    
    print("Nombre d'images par classe :", class_counts)
    print("Poids des classes :", class_weights)
    
    # Loss + Optimizer + Scheduler
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LEARNING_RATE
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3, verbose=True
    )
    
    # Training loop
    train_losses = []
    val_losses = []
    train_accuracies = []
    val_accuracies = []
    
    best_model_wts = copy.deepcopy(model.state_dict())
    best_val_acc = 0.0
    patience_counter = 0
    
    start_time = time.time()
    
    for epoch in range(EPOCHS):
        print(f"\nEpoch {epoch + 1}/{EPOCHS}")
        print("-" * 30)
        
        # --- TRAIN ---
        model.train()
        running_loss = 0.0
        running_corrects = 0
        
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            _, preds = torch.max(outputs, 1)
            running_loss += loss.item() * images.size(0)
            running_corrects += torch.sum(preds == labels.data)
        
        epoch_train_loss = running_loss / len(train_dataset)
        epoch_train_acc = running_corrects.double().item() / len(train_dataset)
        train_losses.append(epoch_train_loss)
        train_accuracies.append(epoch_train_acc)
        
        # --- VALIDATION ---
        model.eval()
        val_running_loss = 0.0
        val_running_corrects = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                _, preds = torch.max(outputs, 1)
                val_running_loss += loss.item() * images.size(0)
                val_running_corrects += torch.sum(preds == labels.data)
        
        epoch_val_loss = val_running_loss / len(val_dataset)
        epoch_val_acc = val_running_corrects.double().item() / len(val_dataset)
        val_losses.append(epoch_val_loss)
        val_accuracies.append(epoch_val_acc)
        
        print(f"Train Loss: {epoch_train_loss:.4f} | Train Acc: {epoch_train_acc:.4f}")
        print(f"Val Loss:   {epoch_val_loss:.4f} | Val Acc:   {epoch_val_acc:.4f}")
        
        # LR scheduler
        scheduler.step(epoch_val_loss)
        
        # Early stopping check
        if epoch_val_acc > best_val_acc:
            best_val_acc = epoch_val_acc
            best_model_wts = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOP_PATIENCE:
                print(f"\nEarly stopping at epoch {epoch + 1} (patience={EARLY_STOP_PATIENCE})")
                break
    
    training_time = time.time() - start_time
    print(f"\nTraining terminé en {training_time:.1f}s")
    print(f"Meilleure validation accuracy : {best_val_acc:.4f}")
    
    # Restore best weights
    model.load_state_dict(best_model_wts)
    
    return model, {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "train_accuracies": train_accuracies,
        "val_accuracies": val_accuracies,
        "best_val_acc": best_val_acc,
        "epochs_trained": len(train_losses),
        "training_time_s": training_time,
    }


def evaluate_model(model, test_loader, class_names, device):
    """Evaluate the model on the test set and return predictions + probabilities."""
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    all_probs = np.array(all_probs)
    
    print("\nClassification Report :")
    report = classification_report(all_labels, all_preds, target_names=class_names)
    print(report)
    
    cm = confusion_matrix(all_labels, all_preds)
    print("Matrice de confusion :")
    print(cm)
    
    return all_labels, all_preds, all_probs, cm


def denormalize(img):
    """Denormalize a tensor image for display."""
    img = img.numpy().transpose((1, 2, 0))
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img = std * img + mean
    img = np.clip(img, 0, 1)
    return img


def plot_training_curves(history, results_path):
    """Plot and save accuracy and loss curves."""
    # Accuracy curve
    plt.figure(figsize=(8, 5))
    plt.plot(history["train_accuracies"], label="Training accuracy")
    plt.plot(history["val_accuracies"], label="Validation accuracy")
    plt.title("ResNet18 - Accuracy")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(results_path, "resnet18_accuracy.png"), dpi=150)
    plt.close()
    
    # Loss curve
    plt.figure(figsize=(8, 5))
    plt.plot(history["train_losses"], label="Training loss")
    plt.plot(history["val_losses"], label="Validation loss")
    plt.title("ResNet18 - Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(results_path, "resnet18_loss.png"), dpi=150)
    plt.close()


def plot_confusion_matrix(cm, class_names, results_path):
    """Plot and save confusion matrix using seaborn heatmap."""
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=class_names, yticklabels=class_names,
        square=True, linewidths=0.5
    )
    plt.title("Matrice de confusion - ResNet18")
    plt.xlabel("Prédiction")
    plt.ylabel("Vraie classe")
    plt.tight_layout()
    plt.savefig(os.path.join(results_path, "resnet18_confusion_matrix.png"), dpi=150)
    plt.close()


def plot_roc_curve(labels, probs, class_names, results_path):
    """Plot and save ROC curve with AUC."""
    # Use probability of positive class (defect=0)
    fpr, tpr, _ = roc_curve(labels, probs[:, 0], pos_label=0)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, color='#2196F3', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve - ResNet18')
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(results_path, "resnet18_roc_curve.png"), dpi=150)
    plt.close()
    
    return roc_auc


def plot_pr_curve(labels, probs, results_path):
    """Plot and save Precision-Recall curve."""
    precision, recall, _ = precision_recall_curve(labels, probs[:, 0], pos_label=0)
    
    plt.figure(figsize=(7, 5))
    plt.plot(recall, precision, color='#4CAF50', lw=2)
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve - ResNet18')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(results_path, "resnet18_pr_curve.png"), dpi=150)
    plt.close()


def plot_prediction_examples(model, val_loader, class_names, device, results_path):
    """Plot and save example predictions from the validation set."""
    images, labels = next(iter(val_loader))
    images_gpu = images.to(device)
    
    with torch.no_grad():
        outputs = model(images_gpu)
        _, preds = torch.max(outputs, 1)
    
    plt.figure(figsize=(12, 8))
    for i in range(min(8, len(images))):
        plt.subplot(2, 4, i + 1)
        img_display = denormalize(images[i])
        true_name = class_names[labels[i].item()]
        pred_name = class_names[preds[i].cpu().item()]
        color = 'green' if true_name == pred_name else 'red'
        plt.imshow(img_display)
        plt.title(f"Vrai: {true_name}\nPrédit: {pred_name}", color=color, fontsize=9)
        plt.axis("off")
    
    plt.tight_layout()
    plt.savefig(os.path.join(results_path, "resnet18_predictions_examples.png"), dpi=150)
    plt.close()


def save_metrics(history, labels, preds, cm, class_names, roc_auc, results_path):
    """Save all training and evaluation metrics to JSON."""
    report = classification_report(labels, preds, target_names=class_names, output_dict=True)
    
    metrics = {
        "best_val_accuracy": history["best_val_acc"],
        "epochs_trained": history["epochs_trained"],
        "training_time_s": history["training_time_s"],
        "roc_auc": roc_auc,
        "train_losses": history["train_losses"],
        "val_losses": history["val_losses"],
        "train_accuracies": history["train_accuracies"],
        "val_accuracies": history["val_accuracies"],
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
    }
    
    with open(os.path.join(results_path, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    
    print(f"Métriques sauvegardées dans {results_path}/metrics.json")


def main():
    """Main training pipeline."""
    seed_everything(SEED)
    
    os.makedirs(RESULTS_PATH, exist_ok=True)
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device utilisé :", device)
    if torch.cuda.is_available():
        print("GPU :", torch.cuda.get_device_name(0))
    
    # Data
    train_transform, val_transform = get_transforms()
    train_loader, val_loader, test_loader, class_names, targets, train_indices = \
        create_data_loaders(DATASET_PATH, train_transform, val_transform)
    
    # Model
    model = create_model(len(class_names), device)
    
    # Train
    model, history = train_model(
        model, train_loader, val_loader,
        train_loader.dataset, val_loader.dataset,
        class_names, targets, train_indices, device
    )
    
    # Save model
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"Modèle sauvegardé dans : {MODEL_PATH}")
    
    # Evaluate on test set
    labels, preds, probs, cm = evaluate_model(model, test_loader, class_names, device)
    
    # Plots
    plot_training_curves(history, RESULTS_PATH)
    plot_confusion_matrix(cm, class_names, RESULTS_PATH)
    roc_auc = plot_roc_curve(labels, probs, class_names, RESULTS_PATH)
    plot_pr_curve(labels, probs, RESULTS_PATH)
    plot_prediction_examples(model, test_loader, class_names, device, RESULTS_PATH)
    
    # Save metrics
    save_metrics(history, labels, preds, cm, class_names, roc_auc, RESULTS_PATH)
    
    print("\n✅ Entraînement terminé avec succès !")


if __name__ == "__main__":
    main()
