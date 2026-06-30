import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import DenseNet121
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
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
# Data
# ==============================

train_datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

train_gen = train_datagen.flow_from_directory(
    train_path, target_size=image_size,
    batch_size=batch_size, class_mode='categorical', subset='training')

val_gen = train_datagen.flow_from_directory(
    train_path, target_size=image_size,
    batch_size=batch_size, class_mode='categorical', subset='validation')

test_datagen = ImageDataGenerator(rescale=1./255)

test_gen = test_datagen.flow_from_directory(
    test_path, target_size=image_size,
    batch_size=batch_size, class_mode='categorical')

# ==============================
# DenseNet Model
# ==============================

base_model = DenseNet121(weights='imagenet', include_top=False, input_shape=(150,150,3))

x = base_model.output
x = GlobalAveragePooling2D()(x)
output = Dense(4, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=output)

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# ==============================
# Train
# ==============================

model.fit(train_gen, epochs=epochs, validation_data=val_gen)

# ==============================
# Evaluate
# ==============================

loss, acc = model.evaluate(test_gen)
print("DenseNet Accuracy:", acc)

# ==============================
# Prediction (AUTO IMAGE)
# ==============================

folder = "Testing/glioma"
img_name = os.listdir(folder)[0]
img_path = os.path.join(folder, img_name)

img = image.load_img(img_path, target_size=(150,150))
img_array = image.img_to_array(img)/255.0
img_array = np.expand_dims(img_array, axis=0)

prediction = model.predict(img_array)

classes = list(train_gen.class_indices.keys())

print("\n===== DENSENET RESULT =====")
print("Input:", img_path)
print("Predicted:", classes[np.argmax(prediction)])