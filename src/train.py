import os
from src.data_loader import load_data
from src.model import build_model
import matplotlib.pyplot as plt

def train_model():
    train, test = load_data("data/train", "data/test")

    model = build_model()

    history = model.fit(train, epochs=5, validation_data=test)

    # ✅ Create directories if not exist
    os.makedirs("models", exist_ok=True)
    os.makedirs("outputs/graphs", exist_ok=True)

    # ✅ Save model (NEW FORMAT)
    model.save("models/model.keras")

    # ✅ Plot accuracy
    plt.figure()
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Val Accuracy')
    plt.legend()
    plt.title('Model Accuracy')

    plt.savefig("outputs/graphs/accuracy.png")
    plt.close()

    print("✅ Training complete. Model & graph saved.")