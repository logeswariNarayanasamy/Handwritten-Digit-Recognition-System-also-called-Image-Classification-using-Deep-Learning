import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# ── Step 1: Load Dataset ──────────────────────────
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# Normalize pixel values (0-255 → 0-1)
x_train, x_test = x_train / 255.0, x_test / 255.0
print("✅ Dataset loaded!")
print("Training samples:", x_train.shape)
print("Testing samples:", x_test.shape)

# ── Step 2: Visualize Some Images ────────────────
plt.figure(figsize=(10, 5))
for i in range(9):
    plt.subplot(3, 3, i+1)
    plt.imshow(x_train[i], cmap='gray')
    plt.title(f"Label: {y_train[i]}")
    plt.axis('off')
plt.suptitle("Sample MNIST Images")
plt.show()

# ── Step 3: Build the Model ───────────────────────
model = tf.keras.Sequential([
    tf.keras.layers.Flatten(input_shape=(28, 28)),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(10, activation='softmax')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

model.summary()

# ── Step 4: Train the Model ───────────────────────
print("\n✅ Training started...")
history = model.fit(x_train, y_train, epochs=5, validation_split=0.1)

# ── Step 5: Evaluate the Model ────────────────────
test_loss, test_acc = model.evaluate(x_test, y_test)
print(f"\n✅ Test Accuracy: {test_acc * 100:.2f}%")

# ── Step 6: Plot Accuracy ─────────────────────────
plt.figure(figsize=(8, 4))
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Model Accuracy over Epochs')
plt.legend()
plt.show()

# ── Step 7: Make Predictions ──────────────────────
predictions = model.predict(x_test)
predicted_label = np.argmax(predictions[0])
print(f"\n✅ Predicted: {predicted_label}, Actual: {y_test[0]}")
