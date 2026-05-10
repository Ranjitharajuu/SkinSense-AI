import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array#type:ignore
import numpy as np

# =========================
# SETTINGS
# =========================
TARGET_COUNT = 350

dataset_path = "dataset/train"

# =========================
# AUGMENTATION
# =========================
datagen = ImageDataGenerator(
    rotation_range=30,
    zoom_range=0.2,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

# =========================
# PROCESS EACH CLASS
# =========================
for class_name in os.listdir(dataset_path):

    class_path = os.path.join(dataset_path, class_name)

    if not os.path.isdir(class_path):
        continue

    images = os.listdir(class_path)

    current_count = len(images)

    print(f"\n{class_name} -> {current_count} images")

    if current_count >= TARGET_COUNT:
        print("Already balanced")
        continue

    needed = TARGET_COUNT - current_count

    print(f"Generating {needed} images...")

    i = 0

    while i < needed:

        img_name = images[i % current_count]

        img_path = os.path.join(class_path, img_name)

        img = load_img(img_path)

        x = img_to_array(img)

        x = np.expand_dims(x, axis=0)

        for batch in datagen.flow(
            x,
            batch_size=1,
            save_to_dir=class_path,
            save_prefix="aug",
            save_format="jpg"
        ):

            i += 1

            if i >= needed:
                break

print("\nDataset Balancing Completed!")