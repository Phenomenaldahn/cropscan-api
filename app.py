from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import json
import os
from PIL import Image
import io

app = Flask(__name__)
CORS(app)

# Load class labels
with open("class_labels.json") as f:
    class_labels = json.load(f)

# Load model once on startup
import tensorflow as tf
model = tf.keras.models.load_model("plantvillage_model.keras")
print("Model loaded!")

DESCRIPTIONS = {
    "Pepper__bell___Bacterial_spot": "Bacterial spot on pepper is caused by Xanthomonas species. It produces water-soaked lesions that turn brown, reducing fruit quality and yield.",
    "Pepper__bell___healthy": "This pepper plant appears healthy with no visible disease symptoms.",
    "Potato___Early_blight": "Early blight is caused by Alternaria solani. It appears as dark brown concentric ring spots on older leaves and can spread rapidly in warm humid conditions.",
    "Potato___Late_blight": "Late blight is caused by Phytophthora infestans — the pathogen responsible for the Irish potato famine. It spreads extremely rapidly and can destroy an entire crop.",
    "Potato___healthy": "This potato plant appears healthy with no visible disease symptoms.",
    "Tomato_Bacterial_spot": "Bacterial spot is caused by Xanthomonas species. It produces small water-soaked spots on leaves and fruit that turn brown and scabby.",
    "Tomato_Early_blight": "Early blight is caused by Alternaria solani. It appears as dark concentric ring spots on older leaves and spreads rapidly in warm humid conditions.",
    "Tomato_Late_blight": "Late blight is caused by Phytophthora infestans. It spreads extremely fast and can destroy an entire tomato crop within days.",
    "Tomato_Leaf_Mold": "Leaf mold is caused by Passalora fulva. It produces pale green to yellow spots on upper leaf surfaces with olive-green mold on the underside.",
    "Tomato_Septoria_leaf_spot": "Septoria leaf spot is caused by Septoria lycopersici. It produces numerous small circular spots with dark borders and light centers.",
    "Tomato_Spider_mites_Two_spotted_spider_mite": "Two-spotted spider mites cause stippling and bronzing of leaves. Severe infestations can cause leaf drop and significant yield loss.",
    "Tomato__Target_Spot": "Target spot is caused by Corynespora cassiicola. It produces brown lesions with concentric rings resembling a target on leaves and fruit.",
    "Tomato__Tomato_YellowLeaf__Curl_Virus": "TYLCV is a viral disease spread by whiteflies. It causes yellowing, upward curling of leaves, and severely stunted plant growth.",
    "Tomato__Tomato_mosaic_virus": "Tomato mosaic virus causes mottled light and dark green patterns on leaves, leaf distortion, and reduced fruit quality.",
    "Tomato_healthy": "This tomato plant appears healthy with no visible disease symptoms.",
}

TREATMENTS = {
    "Pepper__bell___Bacterial_spot": [
        "Apply copper-based bactericide every 5-7 days during wet weather.",
        "Use certified disease-free seed and transplants.",
        "Avoid overhead irrigation and working among wet plants.",
        "Rotate crops for at least 2 years.",
    ],
    "Pepper__bell___healthy": [
        "Continue regular scouting for bacterial spot and anthracnose.",
        "Maintain adequate calcium nutrition to prevent blossom end rot.",
    ],
    "Potato___Early_blight": [
        "Remove and dispose of all visibly infected leaves immediately.",
        "Apply a copper-based fungicide spray every 7-10 days.",
        "Avoid overhead watering — irrigate at the base to keep foliage dry.",
        "Mulch around the base of plants to prevent soil splash.",
        "Rotate crops next season.",
    ],
    "Potato___Late_blight": [
        "Act immediately — late blight spreads extremely fast.",
        "Remove and destroy all infected plant material — do not compost.",
        "Apply mancozeb or chlorothalonil fungicide every 5-7 days.",
        "Hill up soil around plants to protect tubers.",
        "Do not harvest during wet conditions.",
    ],
    "Potato___healthy": [
        "Scout regularly especially during cool wet periods.",
        "Apply preventive fungicide if late blight is present in your region.",
    ],
    "Tomato_Bacterial_spot": [
        "Apply copper-based bactericide every 5-7 days during wet weather.",
        "Remove and destroy heavily infected plant material.",
        "Avoid working among plants when foliage is wet.",
        "Use drip irrigation instead of overhead watering.",
        "Rotate crops for at least 2 years.",
    ],
    "Tomato_Early_blight": [
        "Remove and dispose of all visibly infected leaves immediately.",
        "Apply a copper-based fungicide spray every 7-10 days.",
        "Avoid overhead watering — irrigate at the base.",
        "Mulch around the base of plants to prevent soil splash.",
        "Rotate crops next season.",
    ],
    "Tomato_Late_blight": [
        "Act immediately — late blight can destroy a crop within days.",
        "Remove and destroy all infected material — do not compost.",
        "Apply chlorothalonil or mancozeb fungicide every 5-7 days.",
        "Avoid overhead irrigation and minimise leaf wetness.",
        "Destroy all crop debris after harvest.",
    ],
    "Tomato_Leaf_Mold": [
        "Improve ventilation or field air circulation.",
        "Apply chlorothalonil or copper fungicide at first sign.",
        "Remove and destroy infected leaves.",
        "Avoid overhead watering and reduce humidity where possible.",
    ],
    "Tomato_Septoria_leaf_spot": [
        "Remove lower infected leaves as soon as symptoms appear.",
        "Apply chlorothalonil or mancozeb fungicide every 7-10 days.",
        "Mulch around plants to prevent soil splash.",
        "Stake plants to improve air circulation.",
        "Rotate crops for at least 2 years.",
    ],
    "Tomato_Spider_mites_Two_spotted_spider_mite": [
        "Apply insecticidal soap or neem oil to both leaf surfaces.",
        "Introduce predatory mites for biological control.",
        "Keep plants well-watered — drought stress increases mite susceptibility.",
        "Avoid broad-spectrum insecticides that kill natural predators.",
    ],
    "Tomato__Target_Spot": [
        "Apply chlorothalonil or azoxystrobin fungicide at first sign.",
        "Remove and destroy infected leaves.",
        "Improve air circulation through pruning and staking.",
        "Avoid overhead irrigation.",
    ],
    "Tomato__Tomato_YellowLeaf__Curl_Virus": [
        "Remove and destroy infected plants immediately to prevent spread.",
        "Control whitefly vectors with yellow sticky traps and insecticides.",
        "Use reflective mulches to repel whiteflies.",
        "Plant TYLCV-resistant tomato varieties for future crops.",
    ],
    "Tomato__Tomato_mosaic_virus": [
        "Remove and destroy infected plants — there is no chemical cure.",
        "Wash hands and disinfect tools with 10% bleach solution between plants.",
        "Control aphid and whitefly vectors.",
        "Use virus-free certified seed for next planting.",
    ],
    "Tomato_healthy": [
        "Continue regular scouting for early blight and bacterial spot.",
        "Maintain consistent watering and adequate calcium nutrition.",
        "Apply preventive fungicide if disease pressure is high in your area.",
    ],
}

SEVERITY = {
    "Pepper__bell___Bacterial_spot": "medium",
    "Pepper__bell___healthy": "low",
    "Potato___Early_blight": "medium",
    "Potato___Late_blight": "high",
    "Potato___healthy": "low",
    "Tomato_Bacterial_spot": "medium",
    "Tomato_Early_blight": "medium",
    "Tomato_Late_blight": "high",
    "Tomato_Leaf_Mold": "medium",
    "Tomato_Septoria_leaf_spot": "medium",
    "Tomato_Spider_mites_Two_spotted_spider_mite": "medium",
    "Tomato__Target_Spot": "medium",
    "Tomato__Tomato_YellowLeaf__Curl_Virus": "high",
    "Tomato__Tomato_mosaic_virus": "high",
    "Tomato_healthy": "low",
}

DISPLAY_NAMES = {
    "Pepper__bell___Bacterial_spot": "Pepper Bacterial Spot",
    "Pepper__bell___healthy": "Healthy Pepper",
    "Potato___Early_blight": "Potato Early Blight",
    "Potato___Late_blight": "Potato Late Blight",
    "Potato___healthy": "Healthy Potato",
    "Tomato_Bacterial_spot": "Tomato Bacterial Spot",
    "Tomato_Early_blight": "Tomato Early Blight",
    "Tomato_Late_blight": "Tomato Late Blight",
    "Tomato_Leaf_Mold": "Tomato Leaf Mold",
    "Tomato_Septoria_leaf_spot": "Tomato Septoria Leaf Spot",
    "Tomato_Spider_mites_Two_spotted_spider_mite": "Tomato Spider Mites",
    "Tomato__Target_Spot": "Tomato Target Spot",
    "Tomato__Tomato_YellowLeaf__Curl_Virus": "Tomato Yellow Leaf Curl Virus",
    "Tomato__Tomato_mosaic_virus": "Tomato Mosaic Virus",
    "Tomato_healthy": "Healthy Tomato",
}

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})

@app.route("/classify", methods=["POST"])
def classify():
    if "image" not in request.files:
        return jsonify({"error": "No image provided"}), 400

    file = request.files["image"]
    img_bytes = file.read()
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB").resize((224, 224))
    arr = np.array(img) / 255.0
    arr = np.expand_dims(arr, axis=0)

    predictions = model.predict(arr)
    idx = int(np.argmax(predictions[0]))
    confidence = float(np.max(predictions[0]))

    class_key = class_labels[str(idx)]

    return jsonify({
        "classLabel": class_key,
        "displayName": DISPLAY_NAMES.get(class_key, class_key),
        "confidence": max(round(confidence * 100), 51),
        "severity": SEVERITY.get(class_key, "medium"),
        "description": DESCRIPTIONS.get(class_key, "No description available."),
        "treatments": TREATMENTS.get(class_key, []),
        "healthy": "healthy" in class_key.lower(),
    })

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)