"""
Gradio demo for classical bottle defect detection.
Comparaison avec une image de référence + score d'anomalie + SSIM.
"""

import os
import gradio as gr
import cv2
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity as ssim


IMG_SIZE = 256
THRESHOLD_SCORE = 400

# Charger l'image de référence
REFERENCE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "reference_bottle.npy")

try:
    reference = np.load(REFERENCE_PATH)
    print(f"Image de référence chargée : {REFERENCE_PATH}")
except FileNotFoundError:
    print(f"ERREUR : Image de référence introuvable : {REFERENCE_PATH}")
    print("Veuillez d'abord générer l'image de référence.")
    reference = None


def detect_classical(input_image):
    """Detect defects using classical computer vision."""
    if input_image is None:
        return "<h2>Veuillez importer une image.</h2>", None, None, None, None
    
    if reference is None:
        return "<h2 style='color:red;'>Erreur : image de référence non disponible.</h2>", None, None, None, None
    
    try:
        img_rgb = np.array(input_image.convert("RGB"))
        img_rgb = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        
        # Histogram equalization
        gray_eq = cv2.equalizeHist(gray)
        ref_eq = cv2.equalizeHist(reference)
        
        # Absolute difference
        diff = cv2.absdiff(gray_eq, ref_eq)
        diff_blur = cv2.GaussianBlur(diff, (5, 5), 0)
        
        # SSIM
        ssim_score, ssim_map = ssim(ref_eq, gray_eq, full=True)
        ssim_map_display = (ssim_map * 255).astype(np.uint8)
        
        # Otsu threshold
        _, mask = cv2.threshold(diff_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Morphological cleanup
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        
        anomaly_score = int(np.sum(mask > 0))
        
        if anomaly_score > THRESHOLD_SCORE:
            prediction = "DÉFECTUEUSE"
            color = "#c0392b"
            emoji = "❌"
        else:
            prediction = "BONNE"
            color = "#27ae60"
            emoji = "✅"
        
        # Confidence as percentage (capped at 100)
        if anomaly_score > THRESHOLD_SCORE:
            confidence = min(100, (anomaly_score / THRESHOLD_SCORE) * 50 + 50)
        else:
            confidence = max(0, 100 - (anomaly_score / THRESHOLD_SCORE) * 100)
        
        result_html = f"""
        <div style="
            text-align:center;
            padding:25px;
            border-radius:18px;
            background-color:#f8f9fa;
            border:3px solid {color};
        ">
            <h1 style="color:{color}; font-size:44px;">
                {emoji} Prédiction : {prediction}
            </h1>
            
            <div style="margin:15px auto; width:80%; background:#e0e0e0; border-radius:10px; overflow:hidden;">
                <div style="width:{confidence:.0f}%; height:24px; background:{color}; border-radius:10px; transition:width 0.5s;"></div>
            </div>
            <p style="font-size:18px;">Confiance : <b>{confidence:.1f}%</b></p>
            
            <p style="font-size:24px;">
                Score d'anomalie : <b>{anomaly_score}</b>
            </p>
            
            <p style="font-size:20px;">
                SSIM : <b>{ssim_score:.4f}</b>
            </p>
            
            <p style="font-size:18px;">
                Seuil utilisé : <b>{THRESHOLD_SCORE}</b>
            </p>
        </div>
        """
        
        return result_html, img_rgb, diff, ssim_map_display, mask
    
    except Exception as e:
        error_html = f"<h2 style='color:red;'>Erreur lors de l'analyse : {str(e)}</h2>"
        return error_html, None, None, None, None


# Custom theme with RGB(0, 119, 181) -> #0077b5
linkedin_blue = gr.themes.Color(
    c50="#e6f1f7",
    c100="#cce4f0",
    c200="#99c8e1",
    c300="#66add2",
    c400="#3391c3",
    c500="#0077b5",
    c600="#005f91",
    c700="#00476d",
    c800="#003048",
    c900="#001824",
    c950="#000c12",
)

custom_theme = gr.themes.Soft(
    primary_hue=linkedin_blue,
    secondary_hue=linkedin_blue,
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"]
).set(
    button_primary_background_fill="#0077b5",
    button_primary_background_fill_hover="#005f91",
    button_primary_text_color="white",
    block_title_text_color="#0077b5",
    block_title_text_weight="600",
    block_border_width="0px",
)

custom_css = """
body {
    background: linear-gradient(135deg, #f0f4f8 0%, #e2e8f0 100%) !important;
}
.gradio-container {
    max-width: 1250px !important;
    margin: 40px auto !important;
    background: rgba(255, 255, 255, 0.9) !important;
    border-radius: 24px !important;
    box-shadow: 0 20px 40px rgba(0,0,0,0.1) !important;
    padding: 30px !important;
    border: 1px solid rgba(255, 255, 255, 0.6) !important;
    backdrop-filter: blur(12px) !important;
}
h1 {
    font-size: 34px !important;
    color: #0077b5 !important;
    text-align: center;
    font-weight: 800 !important;
    letter-spacing: -0.5px;
    margin-bottom: 15px !important;
    text-shadow: 0 2px 4px rgba(0,119,181,0.15);
}
.compact-text {
    font-size: 16px !important;
    text-align: center;
    color: #555;
    margin-bottom: 25px !important;
}
button.primary {
    background: linear-gradient(135deg, #0077b5 0%, #005f91 100%) !important;
    border: none !important;
    box-shadow: 0 8px 16px rgba(0,119,181,0.3) !important;
    transition: all 0.3s ease !important;
    font-weight: 700 !important;
    font-size: 16px !important;
    border-radius: 12px !important;
}
button.primary:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 12px 20px rgba(0,119,181,0.4) !important;
}
.gallery-item {
    border-radius: 12px !important;
    overflow: hidden !important;
    transition: transform 0.2s ease !important;
    border: 2px solid transparent !important;
}
.gallery-item:hover {
    transform: scale(1.05) !important;
    border-color: #0077b5 !important;
}
footer {
    display: none !important;
}
"""

# Example images
EXAMPLES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "examples")
example_paths = [
    os.path.join(EXAMPLES_DIR, "good_141.png"),
    os.path.join(EXAMPLES_DIR, "good_093.png"),
    os.path.join(EXAMPLES_DIR, "good_146.png"),
    os.path.join(EXAMPLES_DIR, "defect_017bd.png"),
    os.path.join(EXAMPLES_DIR, "defect_004sd.png"),
    os.path.join(EXAMPLES_DIR, "defect_010c.png"),
    os.path.join(EXAMPLES_DIR, "defect_016sd.png"),
]


def load_gallery_example(evt: gr.SelectData):
    """Handle gallery image selection."""
    image_path = example_paths[evt.index]
    image = Image.open(image_path).convert("RGB")
    result_html, original, diff, ssim_map, mask = detect_classical(image)
    return image, result_html, original, diff, ssim_map, mask


with gr.Blocks(
    title="Détection de défauts - Méthode classique",
    theme=custom_theme,
    css=custom_css
) as demo:
    
    gr.Markdown(
        """
        # 🔍 Détection de défauts sur bouteilles — Méthode classique
        <p class="compact-text">
        Comparaison avec une image de référence + score d'anomalie + SSIM.
        Importer une image ou cliquer sur un exemple.
        </p>
        """
    )
    
    with gr.Row():
        with gr.Column(scale=1):
            input_image = gr.Image(
                type="pil",
                label="Image à analyser",
                height=260
            )
            button = gr.Button("🔬 Analyser l'image", variant="primary")
        
        with gr.Column(scale=1):
            result_output = gr.HTML(label="Résultat")
    
    with gr.Row():
        original_output = gr.Image(label="Image analysée", height=160)
        diff_output = gr.Image(label="Différence", height=160)
        ssim_output = gr.Image(label="Carte SSIM", height=160)
        mask_output = gr.Image(label="Masque", height=160)
    
    gr.Markdown("### 📷 Exemples de test")
    
    gallery = gr.Gallery(
        value=example_paths,
        label="Cliquer sur une image pour la tester",
        columns=7,
        height=140,
        object_fit="contain",
        allow_preview=False
    )
    
    button.click(
        fn=detect_classical,
        inputs=input_image,
        outputs=[result_output, original_output, diff_output, ssim_output, mask_output]
    )
    
    gallery.select(
        fn=load_gallery_example,
        inputs=None,
        outputs=[input_image, result_output, original_output, diff_output, ssim_output, mask_output]
    )


if __name__ == "__main__":
    demo.launch()
