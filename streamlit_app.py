import streamlit as st
from PIL import Image
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.vgg16 import preprocess_input

from class_names import class_names
from database import save_prediction, get_history


# =====================
# CONFIG STREAMLIT
# =====================
st.set_page_config(
    page_title="TomatSehat",
    layout="centered"
)

st.title("🍅 TomatSehat - Deteksi Penyakit Daun Tomat")
st.markdown("Upload foto daun tomat → model akan memprediksi jenis penyakitnya.")


# =====================
# LOAD MODEL (CACHE)
# =====================
@st.cache_resource
def load_tomato_model():
    return load_model("tomato_vgg16_best.h5", compile=False)

model = load_tomato_model()


# =====================
# HELPER: FORMAT LABEL
# =====================
def pretty_label(lbl: str) -> str:
    """
    Ubah label Kaggle jadi lebih enak dibaca.
    contoh: Tomato___Bacterial_spot -> Bacterial spot
    """
    return lbl.replace("Tomato___", "").replace("_", " ")


# =====================
# UPLOAD IMAGE
# =====================
uploaded_file = st.file_uploader(
    "Pilih foto daun (jpg/png/jpeg)",
    type=["jpg", "png", "jpeg"]
)

THRESHOLD = 60.0  # confidence minimal biar dianggap valid

if uploaded_file is not None:
    # Load image
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Foto daun tomat", width=320)

    # =====================
    # PREPROCESSING (VGG16)
    # =====================
    img = image.resize((224, 224))
    img_array = np.array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    # =====================
    # PREDICT
    # =====================
    pred = model.predict(img_array)[0]
    pred_idx = int(np.argmax(pred))
    pred_class = class_names[pred_idx]
    conf = float(np.max(pred) * 100)

    st.markdown("---")

    # =====================
    # SHOW RESULT + THRESHOLD
    # =====================
    if conf < THRESHOLD:
        st.warning(
            f"⚠️ Confidence rendah ({conf:.2f}%). "
            f"Coba upload foto yang lebih jelas / dekat."
        )
        st.info(f"Prediksi sementara: **{pretty_label(pred_class)}**")
    else:
        st.success(f"✅ Hasil: **{pretty_label(pred_class)}**")
        st.metric("Confidence", f"{conf:.2f}%")

        # Save to DB
        save_prediction(pred_class, conf)
        st.success("Tersimpan ke database!")


# =====================
# HISTORY PREDIKSI
# =====================
st.markdown("---")
st.header("📌 History Prediksi")

history = get_history()

if history:
    for row in history:
        try:
            label = row[0]
            conf_value = row[1]
            timestamp = row[2]

            # Kadang conf kebaca bytes saat ambil dari sqlite
            if isinstance(conf_value, bytes):
                conf_value = conf_value.decode("utf-8")

            conf_float = float(conf_value)

            st.write(f"{timestamp} → {pretty_label(label)} ({conf_float:.1f}%)")

        except Exception:
            st.write(f"{row[2]} → {row[0]} (Invalid data)")
else:
    st.write("Belum ada prediksi.")
