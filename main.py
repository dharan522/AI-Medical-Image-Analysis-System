from src.train import train_model
from src.evaluate import evaluate_model
from src.predict import predict_image

if __name__ == "__main__":
    train_model()
    evaluate_model()
    # Replace with your test image path
    predict_image("data/test/sample.jpg")
