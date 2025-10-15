# Fashion MNIST Classifier

## Project Overview
This is a convolutional neural network (CNN) built using TensorFlow to classify Fashion MNIST dataset images into 10 categories (T-shirt, trouser, etc.) with ~92% accuracy.

---

## Model Architecture

### Convolution Blocks:
- 4 Conv2D layers with BatchNormalization + ReLU + MaxPooling
- Dense layers with LeakyReLU and Dropout

#### Architecture Diagram:
![model_architecture](model_architecture.png)

---

## qTraining Results
- Accuracy: 92%
- Loss vs Epoch Plot:
![training_plot](accuracy_loss_plot.png)

---

## Usage
- Trained on Fashion MNIST
- Built as a Jupyter Notebook (`fashion_mnist.ipynb`)

---

## Streamlit Demo UI
You can run a simple web app using Streamlit to classify images.

```bash
streamlit run app.py
