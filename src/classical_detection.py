"""
Classical bottle defect detection module.
Uses reference image comparison with enhanced feature extraction.

Méthode classique de détection de défauts sur bouteilles.
Comparaison avec une image de référence + extraction de caractéristiques.
"""

import cv2
import os
import numpy as np
from skimage.metrics import structural_similarity as ssim


IMG_SIZE = 256


def load_gray_image(path, img_size=IMG_SIZE):
    """Load an image, resize, and convert to grayscale.
    
    Args:
        path: Path to the image file.
        img_size: Target size for resizing (square).
    
    Returns:
        Tuple of (img_rgb, gray) where img_rgb is the BGR image resized
        and gray is the grayscale version.
        Returns None if the image cannot be loaded.
    """
    img = cv2.imread(path)
    
    if img is None:
        return None
    
    img = cv2.resize(img, (img_size, img_size))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    return img, gray


def create_reference_image(good_folder, img_size=IMG_SIZE):
    """Create a reference image by computing the median of all good samples.
    
    Args:
        good_folder: Path to the folder containing good bottle images.
        img_size: Target size for resizing (square).
    
    Returns:
        reference: np.uint8 array — median grayscale image of all good samples.
    """
    good_images = []
    
    for file in sorted(os.listdir(good_folder)):
        if file.lower().endswith((".png", ".jpg", ".jpeg")):
            path = os.path.join(good_folder, file)
            result = load_gray_image(path, img_size)
            
            if result is None:
                continue
            
            _, gray = result
            good_images.append(gray)
    
    good_images = np.array(good_images)
    reference = np.median(good_images, axis=0).astype(np.uint8)
    
    return reference


def preprocess(gray):
    """Apply histogram equalization for lighting normalization.
    
    Args:
        gray: Grayscale image (np.uint8).
    
    Returns:
        Histogram-equalized grayscale image.
    """
    return cv2.equalizeHist(gray)


def compute_difference(gray, reference):
    """Compute pixel-wise absolute difference + SSIM score.
    
    Applies histogram equalization to both images before comparison,
    then computes absolute difference and SSIM. Uses Otsu thresholding
    to create a binary anomaly mask.
    
    Args:
        gray: Grayscale test image (np.uint8).
        reference: Grayscale reference image (np.uint8).
    
    Returns:
        Tuple of (diff, mask, ssim_score, ssim_map) where:
        - diff: absolute difference image
        - mask: binary anomaly mask after morphological cleanup
        - ssim_score: SSIM similarity score (0-1, higher = more similar)
        - ssim_map: per-pixel SSIM map
    """
    # Histogram equalization for lighting normalization
    gray_eq = preprocess(gray)
    ref_eq = preprocess(reference)
    
    # Absolute difference
    diff = cv2.absdiff(gray_eq, ref_eq)
    diff_blur = cv2.GaussianBlur(diff, (5, 5), 0)
    
    # SSIM
    ssim_score, ssim_map = ssim(ref_eq, gray_eq, full=True)
    ssim_map = (ssim_map * 255).astype(np.uint8)
    
    # Adaptive threshold (Otsu)
    _, mask = cv2.threshold(diff_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Morphological cleanup
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    
    return diff, mask, ssim_score, ssim_map


def extract_features(mask, diff):
    """Extract contour-based features from the anomaly mask.
    
    Args:
        mask: Binary anomaly mask (np.uint8).
        diff: Absolute difference image.
    
    Returns:
        Dict with keys:
        - anomaly_pixel_count: number of white pixels in the mask
        - num_contours: number of detected contours
        - max_contour_area: area of the largest contour (0 if none)
        - mean_diff_intensity: mean intensity of the difference image
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    anomaly_pixel_count = int(np.sum(mask > 0))
    num_contours = len(contours)
    max_contour_area = int(max((cv2.contourArea(c) for c in contours), default=0))
    mean_diff_intensity = float(np.mean(diff))
    
    return {
        "anomaly_pixel_count": anomaly_pixel_count,
        "num_contours": num_contours,
        "max_contour_area": max_contour_area,
        "mean_diff_intensity": mean_diff_intensity,
    }


def detect_anomaly(img_path, reference, threshold=400, img_size=IMG_SIZE):
    """Full detection pipeline: load -> diff -> features -> classify.
    
    Args:
        img_path: Path to the test image.
        reference: Grayscale reference image (np.uint8).
        threshold: Anomaly pixel count threshold for defect classification.
        img_size: Target size for resizing.
    
    Returns:
        Dict with keys:
        - img: original BGR image (resized)
        - img_rgb: RGB version of the image
        - gray: grayscale version
        - diff: absolute difference image
        - mask: binary anomaly mask
        - ssim_score: SSIM similarity score
        - ssim_map: per-pixel SSIM map
        - features: dict of extracted features
        - label: 'DEFECT' or 'GOOD'
        - anomaly_score: number of anomalous pixels
        Returns None if the image cannot be loaded.
    """
    result = load_gray_image(img_path, img_size)
    
    if result is None:
        return None
    
    img, gray = result
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Compute difference and SSIM
    diff, mask, ssim_score, ssim_map = compute_difference(gray, reference)
    
    # Extract features
    features = extract_features(mask, diff)
    
    # Classify
    anomaly_score = features["anomaly_pixel_count"]
    label = "DEFECT" if anomaly_score > threshold else "GOOD"
    
    return {
        "img": img,
        "img_rgb": img_rgb,
        "gray": gray,
        "diff": diff,
        "mask": mask,
        "ssim_score": ssim_score,
        "ssim_map": ssim_map,
        "features": features,
        "label": label,
        "anomaly_score": anomaly_score,
    }
