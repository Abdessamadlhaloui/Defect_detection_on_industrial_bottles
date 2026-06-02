import torch

torch.backends.cudnn.enabled = False

import torch.nn as nn
from torchvision import models, transforms
import gradio as gr
from PIL import Image
import zipfile
import os


ZIP_PATH = "model/bottle_resnet18.zip"
MODEL_PATH = "model/bottle_resnet18.pth"
IMG_SIZE = 224

class_names = ["defect", "good"]

DEFECT_THRESHOLD = 0.042

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Décompression automatique du modèle
if not os.path.exists(MODEL_PATH):
    with zipfile.ZipFile(ZIP_PATH, 'r') as zip_ref:
        zip_ref.extractall("model")
model = models.resnet18(weights=None)

num_features = model.fc.in_features
model.fc = nn.Linear(num_features, len(class_names))

model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model = model.to(device)
model.eval()


transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def predict_cnn(input_image):
    if input_image is None:
        return "<h2>Veuillez importer une image.</h2>", None

    image = input_image.convert("RGB")

    x = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(x)
        probabilities = torch.softmax(outputs, dim=1)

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

        <p style="font-size:24px;">
            Confiance : <b>{confidence:.2f}%</b>
        </p>

        <p style="font-size:20px;">
            Probabilité DÉFECTUEUSE : <b>{prob_defect * 100:.2f}%</b>
        </p>

        <p style="font-size:20px;">
            Probabilité BONNE : <b>{prob_good * 100:.2f}%</b>
        </p>

        <p style="font-size:18px;">
            Seuil utilisé : <b>{DEFECT_THRESHOLD}</b>
        </p>
    </div>
    """

    return result_html, image


custom_css = """
.gradio-container {
    max-width: 1200px !important;
    margin: auto !important;
}

h1 {
    font-size: 26px !important;
    margin-bottom: 5px !important;
}

.compact-text {
    font-size: 14px !important;
    margin-bottom: 5px !important;
}

.result-box h1 {
    font-size: 34px !important;
}

footer {
    display: none !important;
}
"""

example_paths = [
    "examples/good_141.png",
    "examples/good_093.png",
    "examples/good_146.png",
    "examples/defect_017bd.png",
    "examples/defect_004sd.png",
    "examples/defect_010c.png",
    "examples/defect_016sd.png",
]


def load_gallery_example(evt: gr.SelectData):
    image_path = example_paths[evt.index]
    image = Image.open(image_path).convert("RGB")
    result_html, output_img = predict_cnn(image)
    return image, result_html, output_img


with gr.Blocks(
    title="Détection de défauts - ResNet18",
    css=custom_css
) as demo:

    gr.Markdown(
        """
        # Détection de défauts sur bouteilles - ResNet18
        <p class="compact-text">
        Approche Deep Learning par Transfer Learning. Importer une image ou cliquer sur un exemple.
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

            predict_button = gr.Button("Analyser l'image", variant="primary")

        with gr.Column(scale=1):
            result_output = gr.HTML(label="Résultat")

            output_image = gr.Image(
                label="Image analysée",
                height=220
            )

    gr.Markdown("### Exemples de test")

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

demo.launch()
    


demo.launch()