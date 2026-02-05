import io
import json
import base64
import numpy as np
from PIL import Image
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
import tensorflow as tf

from youtube_api.service_yt import youtubevd

# ===============================
# CONFIG
# ===============================
MODEL_PATH = "model.tflite"
LABEL_PATH = "class_labels.json"
IMG_SIZE = (160, 160)
THRESHOLD = 0.5

# ===============================
# LOAD TFLITE MODEL
# ===============================
interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# ===============================
# LOAD CLASS LABELS
# ===============================
with open(LABEL_PATH, "r", encoding="utf-8") as f:
    CLASS_LABELS = json.load(f)

class_names = [
    {
        "index": int(i),
        "name": CLASS_LABELS[str(i)]["name"],
        "description": CLASS_LABELS[str(i)].get("description", "")
    }
    for i in range(len(CLASS_LABELS))
]

# ===============================
# FASTAPI
# ===============================
app = FastAPI(title="Plant Disease Detection API (TFLite)")

@app.get("/")
def root():
    return {
        "status": "running",
        "num_classes": len(class_names)
    }

# ===============================
# PREPROCESS IMAGE
# ===============================
def preprocess_image(image: Image.Image):
    image = image.convert("RGB")
    image = image.resize(IMG_SIZE)

    arr = np.array(image, dtype=np.float32)
    arr = tf.keras.applications.mobilenet_v3.preprocess_input(arr)
    arr = np.expand_dims(arr, axis=0)

    return arr

# ===============================
# CORE PREDICTION
# ===============================
def run_prediction(input_data):
    interpreter.set_tensor(input_details[0]["index"], input_data)
    interpreter.invoke()
    preds = interpreter.get_tensor(output_details[0]["index"])[0]

    top_idx = int(np.argmax(preds))
    confidence = float(preds[top_idx])

    if confidence < THRESHOLD:
        return None, confidence

    return top_idx, confidence

# ===============================
# PREDICT (UPLOAD FILE)
# ===============================
@app.post("/predict/upload")
async def predict_upload(file: UploadFile = File(...)):
    try:
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes))

        input_data = preprocess_image(image)
        top_idx, confidence = run_prediction(input_data)

        if top_idx is None:
            return {
                "status": "error",
                "message": "Gambar tidak dikenali",
                "confidence": f"{confidence * 100:.2f}%"
            }

        disease_name = class_names[top_idx]["name"]
        videos = youtubevd(disease_name)

        return {
            "status": "success",
            "prediction": {
                "index": top_idx,
                "class": disease_name,
                "description": class_names[top_idx]["description"],
                "confidence": f"{confidence * 100:.2f}%"
            },
            "videos": videos
        }

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

# ===============================
# PREDICT (BASE64)
# ===============================
@app.post("/predict/base64")
async def predict_base64(payload: dict):
    try:
        if "image" not in payload:
            return JSONResponse(status_code=400, content={"error": "Image base64 required"})

        base64_image = payload["image"]
        if "," in base64_image:
            base64_image = base64_image.split(",")[1]

        image_bytes = base64.b64decode(base64_image)
        image = Image.open(io.BytesIO(image_bytes))

        input_data = preprocess_image(image)
        top_idx, confidence = run_prediction(input_data)

        if top_idx is None:
            return {
                "status": "error",
                "message": "Gambar tidak dikenali",
                "confidence": f"{confidence * 100:.2f}%"
            }

        disease_name = class_names[top_idx]["name"]

        videos = youtubevd(disease_name)

        return {
            "status": "success",
            "prediction": {
                "index": top_idx,
                "class": disease_name,
                "description": class_names[top_idx]["description"],
                "confidence": f"{confidence * 100:.2f}%"
            },
            "videos": videos
        }

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})
