import tensorflow as tf

def load_data(train_dir, test_dir):
    train = tf.keras.preprocessing.image_dataset_from_directory(
        train_dir,
        image_size=(224, 224),
        batch_size=32
    )

    test = tf.keras.preprocessing.image_dataset_from_directory(
        test_dir,
        image_size=(224, 224),
        batch_size=32
    )

    return train, test
