import tensorflow as tf
from src.data_loader import load_data

def evaluate_model():
    model = tf.keras.models.load_model("models/model.keras")
    _, test = load_data("data/train", "data/test")

    loss, acc = model.evaluate(test)
    print(f"Accuracy: {acc}")
