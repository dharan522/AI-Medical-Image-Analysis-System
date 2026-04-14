from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models

def build_model():
    base_model = MobileNetV2(input_shape=(224,224,3),
                             include_top=False,
                             weights='imagenet')

    base_model.trainable = False

    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation='relu'),
        layers.Dense(2, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    return model
