from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import io
import numpy as np

from tensorflow.keras.models import load_model
from tensorflow.keras.applications.vgg16 import preprocess_input

from class_names import class_names
from database import save_prediction


app = FastAPI()

# Allow access from anywhere (buat streamlit / frontend)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

# Load model VGG16 hasil training
model = load_model("tomato_vgg16_best.h5", compile=False)

def pretty_label(lbl: str) -> str:
    return lbl.replace("Tomato___", "").replace("_", " ")


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Baca file image dari request
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")

    # Preprocessing HARUS sama dengan training
    img = image.resize((224, 224))
    img_array = np.array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    # Prediksi
    pred = model.predict(img_array)[0]
    pred_idx = int(np.argmax(pred))
    pred_class = class_names[pred_idx]
    confidence = float(np.max(pred) * 100)

    # Simpan ke DB
    save_prediction(pred_class, confidence)

    return {
        "disease_raw": pred_class,
        "disease": pretty_label(pred_class),
        "confidence": round(confidence, 2)
    }
