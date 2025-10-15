import streamlit as st
from tensorflow.keras.models import load_model
import numpy as np
from PIL import Image, ImageOps

# Page config
st.set_page_config(layout='wide')

# Load trained model
model = load_model('model.h5')

# Fashion MNIST class labels
class_names = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot"
]

st.title('Fashion MNIST Image Classifier')

# Image uploader
uploaded_file = st.file_uploader("Upload an image...", type=['png', 'jpg', 'jpeg'])

if uploaded_file is not None:
    # Open image and convert to grayscale
    image = Image.open(uploaded_file).convert('L').resize((28,28))

    # Invert colors: Fashion MNIST is white-on-black
    image = ImageOps.invert(image)

    # Apply simple thresholding to remove background noise
    image = image.point(lambda p: 255 if p > 128 else 0)

    # Show processed image
    st.image(image, caption='Processed Image (28x28)', use_column_width=False)

    # Prepare for prediction
    img_array = np.array(image).reshape(1,28,28,1) / 255.0

    # Predict
    prediction = model.predict(img_array)
    class_idx = np.argmax(prediction)
    confidence = prediction[0][class_idx]

    # Display results
    st.write(f'**Predicted Label:** {class_names[class_idx]}')
    st.write(f'**Confidence:** {confidence:.2f}')
