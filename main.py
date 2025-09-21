import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# Generate synthetic X-ray data and labels
def generate_synthetic_data(num_samples=100, image_size=64):
    images = np.random.rand(num_samples, image_size, image_size, 1)
    labels = np.random.randint(0, 4, num_samples)  # 0: No fracture, 1: Mild, 2: Moderate, 3: Severe
    return images, labels

# Build the Multi-Scale CNN model
def build_model(image_size=64):
    input_tensor = keras.Input(shape=(image_size, image_size, 1))

    # Scale 1: Small receptive field
    conv1_1 = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(input_tensor)
    pool1_1 = layers.MaxPooling2D((2, 2))(conv1_1)

    # Scale 2: Medium receptive field
    conv2_1 = layers.Conv2D(64, (5, 5), activation='relu', padding='same')(input_tensor)
    pool2_1 = layers.MaxPooling2D((2, 2))(conv2_1)

    # Scale 3: Large receptive field
    conv3_1 = layers.Conv2D(128, (7, 7), activation='relu', padding='same')(input_tensor)
    pool3_1 = layers.MaxPooling2D((2, 2))(conv3_1)

    # Merge the scales
    merged = layers.concatenate([pool1_1, pool2_1, pool3_1])

    # Flatten and classify
    flatten = layers.Flatten()(merged)
    dense1 = layers.Dense(128, activation='relu')(flatten)
    dropout = layers.Dropout(0.5)(dense1)
    output_tensor = layers.Dense(4, activation='softmax')(dropout)  # 4 classes: No, Mild, Moderate, Severe

    model = keras.Model(inputs=input_tensor, outputs=output_tensor)
    return model

# Main function
if __name__ == '__main__':
    # Generate synthetic data
    images, labels = generate_synthetic_data()

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(images, labels, test_size=0.2, random_state=42)

    # Build the model
    model = build_model()

    # Compile the model
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

    # Print model summary
    model.summary()

    # Train the model
    history = model.fit(X_train, y_train, epochs=10, batch_size=32, validation_split=0.1)

    # Evaluate the model
    loss, accuracy = model.evaluate(X_test, y_test)
    print(f"Test Loss: {loss:.4f}")
    print(f"Test Accuracy: {accuracy:.4f}")

    # Plot training history
    plt.plot(history.history['accuracy'], label='accuracy')
    plt.plot(history.history['val_accuracy'], label = 'val_accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.ylim([0, 1])
    plt.legend(loc='lower right')
    plt.show()