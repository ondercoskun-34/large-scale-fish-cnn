import streamlit as st
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np
import cv2

model = load_model('large_scale_fish_cnn.keras', compile=False)  # CNN modelini yükler

def process_image(img):
    img = np.array(img.convert("RGB"))  # RGB formatına dönüştürür
    img = cv2.resize(img, (128, 128))  # Görüntüyü boyutlandırır
    img = img / 255.0  # Normalizasyon yapar
    img = np.expand_dims(img, axis=0)  # Batch boyutu ekler
    return img

st.title("Large Scale Fish Classification - CNN")
st.write("Upload a fish image to predict its species.")

file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if file is None:  # Görüntü yüklenmediyse
    st.stop()  # Uygulamayı bekletir

img = Image.open(file)  # Görüntüyü açar
st.image(img, caption="Uploaded Image", use_container_width=True)

image = process_image(img)  # Görüntüyü hazırlar
prediction = model.predict(image)  # Tahmin yapar
predicted_class = np.argmax(prediction)  # Sınıf indeksini belirler

class_names = [
    'Black Sea Sprat',
    'Gilt-Head Bream',
    'Hourse Mackerel',
    'Red Mullet',
    'Red Sea Bream',
    'Sea Bass',
    'Shrimp',
    'Striped Red Mullet',
    'Trout'
]

st.write(f"Prediction: {class_names[predicted_class]}")  # Tahmin edilen sınıf
st.write(f"Confidence: {np.max(prediction)*100:.2f}%")  # Güven oranı