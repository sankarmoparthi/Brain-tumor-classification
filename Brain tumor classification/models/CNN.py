import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
import matplotlib.pyplot as plt

# ==============================
# STEP 1: Dataset Paths
# ==============================

train_path = "Training"
test_path = "Testing"

print("Training Classes:", os.listdir(train_path))
print("Testing Classes:", os.listdir(test_path))

# ==============================
# STEP 2: Parameters
# ==============================

image_size = (150, 150)
batch_size = 32
epochs = 10    

# ==============================
# STEP 3: Data Preprocessing
# ==============================

train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

train_generator = train_datagen.flow_from_directory(
    train_path,
    target_size=image_size,
    batch_size=batch_size,
    class_mode='categorical',
    subset='training'
)

val_generator = train_datagen.flow_from_directory(
    train_path,
    target_size=image_size,
    batch_size=batch_size,
    class_mode='categorical',
    subset='validation'
)

test_datagen = ImageDataGenerator(rescale=1./255)

test_generator = test_datagen.flow_from_directory(
    test_path,
    target_size=image_size,
    batch_size=batch_size,
    class_mode='categorical',
    shuffle=False
)

print("Class Mapping:", train_generator.class_indices)

# ==============================
# STEP 4: CNN Model
# ==============================

model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(150,150,3)),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(4, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ==============================
# STEP 5: Train Model
# ==============================

history = model.fit(
    train_generator,
    epochs=epochs,
    validation_data=val_generator
)

# ==============================
# STEP 6: Evaluate Model
# ==============================

loss, accuracy = model.evaluate(test_generator)
print("Test Accuracy:", accuracy)

# ==============================
# STEP 7: Plot Graph
# ==============================

plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.title("Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend(["Train", "Validation"])
plt.show()

# ==============================
# STEP 8: SAVE MODEL (IMPORTANT)
# ==============================

model.save("brain_tumor_model.h5")

# ==============================
# STEP 9: PREDICTION (INPUT → OUTPUT)
# ==============================

from tensorflow.keras.preprocessing import image

# 👉 CHANGE THIS IMAGE PATH
img_path = "Testing/glioma/Te-gl_5.jpg"

img = image.load_img(img_path, target_size=(150,150))
img_array = image.img_to_array(img) / 255.0
img_array = np.expand_dims(img_array, axis=0)

prediction = model.predict(img_array)

classes = list(train_generator.class_indices.keys())
predicted_class = classes[np.argmax(prediction)]

print("\n===== PREDICTION RESULT =====")
print("Input Image:", img_path)
print("Predicted Class:", predicted_class)