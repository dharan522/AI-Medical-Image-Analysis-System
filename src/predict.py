import cv2
import numpy as np
import tensorflow as tf

def predict_image(img_path):
    model = tf.keras.models.load_model("models/model.keras")

    img = cv2.imread(img_path)
    img = cv2.resize(img, (224,224))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    pred = model.predict(img)
    print("Prediction:", pred)
