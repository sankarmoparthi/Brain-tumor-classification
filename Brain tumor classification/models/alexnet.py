# ==============================
# AlexNet (Modified) - Brain Tumor Detection
# ==============================

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing import image

# ==============================
# Paths
# ==============================

train_path = "Training"
test_path = "Testing"

# ==============================
# Parameters
# ==============================

image_size = (150,150)
batch_size = 16
epochs = 7   # fast demo

# ==============================
# Data Preprocessing
# ==============================

train_datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

train_gen = train_datagen.flow_from_directory(
    train_path,
    target_size=image_size,
    batch_size=batch_size,
    class_mode='categorical',
    subset='training'
)

val_gen = train_datagen.flow_from_directory(
    train_path,
    target_size=image_size,
    batch_size=batch_size,
    class_mode='categorical',
    subset='validation'
)

test_datagen = ImageDataGenerator(rescale=1./255)

test_gen = test_datagen.flow_from_directory(
    test_path,
    target_size=image_size,
    batch_size=batch_size,
    class_mode='categorical'
)

# ==============================
# MODIFIED ALEXNET MODEL
# ==============================

model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(150,150,3)),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Flatten(),
    Dense(256, activation='relu'),
    Dropout(0.5),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(4, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# ==============================
# Train
# ==============================

model.fit(train_gen, epochs=epochs, validation_data=val_gen)

# ==============================
# Evaluate
# ==============================

loss, acc = model.evaluate(test_gen)
print("AlexNet Accuracy:", acc)

# ==============================
# Prediction (AUTO IMAGE)
# ==============================

folder = "Testing/glioma"
img_name = os.listdir(folder)[0]   # auto pick image
img_path = os.path.join(folder, img_name)

img = image.load_img(img_path, target_size=(150,150))
img_array = image.img_to_array(img) / 255.0
img_array = np.expand_dims(img_array, axis=0)

prediction = model.predict(img_array)

classes = list(train_gen.class_indices.keys())

print("\n===== ALEXNET RESULT =====")
print("Input:", img_path)
print("Predicted:", classes[np.argmax(prediction)])