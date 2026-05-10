import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator #type:ignore
from tensorflow.keras.applications import EfficientNetB0  #type:ignore
from tensorflow.keras.applications.efficientnet import preprocess_input  #type:ignore
from tensorflow.keras.models import Sequential  #type:ignore
from tensorflow.keras.layers import (  #type:ignore
    Dense,
    GlobalAveragePooling2D,
    Dropout,
    BatchNormalization
)
from tensorflow.keras.optimizers import Adam  #type:ignore 
from tensorflow.keras.callbacks import (   #type:ignore
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint
)

from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import confusion_matrix, classification_report

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# ==========================================
# SETTINGS
# ==========================================
IMG_SIZE = 224
BATCH_SIZE = 8
EPOCHS = 25

# ==========================================
# DATASET PATHS
# ==========================================
train_path = "dataset/train"
test_path = "dataset/test"

# ==========================================
# DATA AUGMENTATION
# ==========================================
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,

    rotation_range=25,
    zoom_range=0.2,

    width_shift_range=0.2,
    height_shift_range=0.2,

    horizontal_flip=True,

    brightness_range=[0.8, 1.2],

    fill_mode='nearest'
)

test_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input
)

# ==========================================
# LOAD DATASET
# ==========================================
train_data = train_datagen.flow_from_directory(
    train_path,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

test_data = test_datagen.flow_from_directory(
    test_path,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

# ==========================================
# CLASS NAMES
# ==========================================
class_names = list(train_data.class_indices.keys())

print("\nClass Names:")
print(class_names)

# ==========================================
# CLASS WEIGHTS
# ==========================================
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(train_data.classes),
    y=train_data.classes
)

class_weights = dict(enumerate(class_weights))

print("\nClass Weights:")
print(class_weights)

# ==========================================
# LOAD PRETRAINED MODEL
# ==========================================
base_model = EfficientNetB0(
    weights='imagenet',
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

# ==========================================
# FINE TUNING
# ==========================================
base_model.trainable = True

# Freeze most layers for faster training
for layer in base_model.layers[:-15]:
    layer.trainable = False

# ==========================================
# BUILD MODEL
# ==========================================
model = Sequential([

    base_model,

    GlobalAveragePooling2D(),

    BatchNormalization(),

    Dense(512, activation='relu'),
    Dropout(0.5),

    Dense(256, activation='relu'),
    Dropout(0.3),

    Dense(
        train_data.num_classes,
        activation='softmax'
    )
])

# ==========================================
# COMPILE MODEL
# ==========================================
model.compile(
    optimizer=Adam(learning_rate=0.00005),

    loss=tf.keras.losses.CategoricalCrossentropy(
        label_smoothing=0.1
    ),

    metrics=['accuracy']
)

# ==========================================
# CALLBACKS
# ==========================================
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.2,
    patience=2,
    min_lr=0.000001,
    verbose=1
)

checkpoint = ModelCheckpoint(
    "best_model.keras",
    monitor='val_accuracy',
    save_best_only=True,
    verbose=1
)

# ==========================================
# TRAIN MODEL
# ==========================================
history = model.fit(
    train_data,

    validation_data=test_data,

    epochs=EPOCHS,

    class_weight=class_weights,

    callbacks=[
        early_stop,
        reduce_lr,
        checkpoint
    ]
)

# ==========================================
# SAVE MODEL
# ==========================================
model.save("skin_disease_model.keras")

print("\nModel Saved Successfully!")

# ==========================================
# ACCURACY GRAPH
# ==========================================
plt.figure(figsize=(8,6))

plt.plot(
    history.history['accuracy'],
    label='Train Accuracy'
)

plt.plot(
    history.history['val_accuracy'],
    label='Validation Accuracy'
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Accuracy Graph")
plt.legend()

plt.savefig("accuracy_graph.png")

# ==========================================
# LOSS GRAPH
# ==========================================
plt.figure(figsize=(8,6))

plt.plot(
    history.history['loss'],
    label='Train Loss'
)

plt.plot(
    history.history['val_loss'],
    label='Validation Loss'
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Loss Graph")
plt.legend()

plt.savefig("loss_graph.png")

# ==========================================
# PREDICTIONS
# ==========================================
predictions = model.predict(test_data)

predicted_classes = np.argmax(
    predictions,
    axis=1
)

true_classes = test_data.classes

# ==========================================
# CONFUSION MATRIX
# ==========================================
cm = confusion_matrix(
    true_classes,
    predicted_classes
)

plt.figure(figsize=(12,10))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=class_names,
    yticklabels=class_names
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")

plt.savefig("confusion_matrix.png")

# ==========================================
# CLASSIFICATION REPORT
# ==========================================
report = classification_report(
    true_classes,
    predicted_classes,
    target_names=class_names
)

print("\nClassification Report:\n")
print(report)

with open(
    "classification_report.txt",
    "w"
) as f:
    f.write(report)

print("\nClassification Report Saved!")

# ==========================================
# FINAL ACCURACY
# ==========================================
train_acc = history.history['accuracy'][-1] * 100
val_acc = history.history['val_accuracy'][-1] * 100

print(f"\nFinal Training Accuracy: {train_acc:.2f}%")
print(f"Final Validation Accuracy: {val_acc:.2f}%")