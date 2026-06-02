"""
Gradio demo for CNN (ResNet18) bottle defect detection.
Approche Deep Learning par Transfer Learning.
"""

import os
import time
import torch
import torch.nn as nn
from torchvision import models, transforms
import gradio as gr
from PIL import Image


# =============================
# CONFIGURATION
# =============================

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "bottle_resnet18.pth")
IMG_SIZE = 224
DEFECT_THRESHOLD = 0.40

CLASS_NAMES = ["defect", "good"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Charger le modèle
try:
    model = models.resnet18(weights=None)
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, len(CLASS_NAMES))
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    model = model.to(device)
    model.eval()
    print(f"Modèle chargé : {MODEL_PATH}")
except Exception as e:
    print(f"ERREUR lors du chargement du modèle : {e}")
    model = None


transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def predict_cnn(input_image):
    """Predict bottle defect using CNN."""
    if input_image is None:
        return "<h2>Veuillez importer une image.</h2>", None
    
    if model is None:
        return "<h2 style='color:red;'>Erreur : modèle non disponible.</h2>", None
    
    try:
        image = input_image.convert("RGB")
        x = transform(image).unsqueeze(0).to(device)
        
        start_time = time.time()
        with torch.no_grad():
            outputs = model(x)
            probabilities = torch.softmax(outputs, dim=1)
        inference_time_ms = (time.time() - start_time) * 1000
        
        prob_defect = probabilities[0][0].item()
        prob_good = probabilities[0][1].item()
        
        if prob_defect >= DEFECT_THRESHOLD:
            prediction = "DÉFECTUEUSE"
            color = "#c0392b"
            emoji = "❌"
            confidence = prob_defect * 100
        else:
            prediction = "BONNE"
            color = "#27ae60"
            emoji = "✅"
            confidence = prob_good * 100
        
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
            <p style="font-size:18px;">Confiance : <b>{confidence:.2f}%</b></p>
            
            <p style="font-size:20px;">
                Probabilité DÉFECTUEUSE : <b>{prob_defect * 100:.2f}%</b>
            </p>
            
            <p style="font-size:20px;">
                Probabilité BONNE : <b>{prob_good * 100:.2f}%</b>
            </p>
            
            <p style="font-size:16px; color:#666;">
                ⏱️ Temps d'inférence : <b>{inference_time_ms:.1f}ms</b>
            </p>
            
            <p style="font-size:16px;">
                Seuil utilisé : <b>{DEFECT_THRESHOLD}</b>
            </p>
        </div>
        """
        
        return result_html, image
    
    except Exception as e:
        error_html = f"<h2 style='color:red;'>Erreur lors de la prédiction : {str(e)}</h2>"
        return error_html, None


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
    max-width: 1200px !important;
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
.result-box h1 {
    font-size: 34px !important;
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
    result_html, output_img = predict_cnn(image)
    return image, result_html, output_img


with gr.Blocks(
    title="Détection de défauts - ResNet18",
    theme=custom_theme,
    css=custom_css
) as demo:
    
    gr.Markdown(
        """
        # 🧠 Détection de défauts sur bouteilles — ResNet18
        <p class="compact-text">
        Approche Deep Learning par Transfer Learning.
        Importer une image ou cliquer sur un exemple.
        </p>
        """
    )
    
    with gr.Row():
        with gr.Column(scale=1):
            input_image = gr.Image(
                type="pil",
                label="Image à analyser",
                height=280
            )
            predict_button = gr.Button("🧠 Analyser l'image", variant="primary")
        
        with gr.Column(scale=1):
            result_output = gr.HTML(label="Résultat")
            output_image = gr.Image(
                label="Image analysée",
                height=220
            )
    
    gr.Markdown("### 📷 Exemples de test")
    
    gallery = gr.Gallery(
        value=example_paths,
        label="Cliquer sur une image pour la tester",
        columns=7,
        height=150,
        object_fit="contain",
        allow_preview=False
    )
    
    predict_button.click(
        fn=predict_cnn,
        inputs=input_image,
        outputs=[result_output, output_image]
    )
    
    gallery.select(
        fn=load_gallery_example,
        inputs=None,
        outputs=[input_image, result_output, output_image]
    )


if __name__ == "__main__":
    demo.launch()
