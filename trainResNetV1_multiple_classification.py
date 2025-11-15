import os
import pathlib
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, average_precision_score
#import json
#import matplotlib.pyplot as plt
import time
#import pyautogui

# Define the path to the dataset
base_path = 'C:/Users/USER/Desktop/Research with Kabir' #

# Define paths for each class
lettuce_path = os.path.join(base_path, 'train - lettuce')
tomato_path = os.path.join(base_path, 'train - tomato')

# Ensure the class directories exist
if not os.path.exists(lettuce_path):
    raise FileNotFoundError(f"Lettuce path '{lettuce_path}' does not exist.")
if not os.path.exists(tomato_path):
    raise FileNotFoundError(f"Tomato path '{tomato_path}' does not exist.")

# Load image file paths and labels
def load_data():
    images = []
    labels = []
    class_names = [] 
    class_mapping = {}
    class_index = 0

    # Process lettuce folder
    if os.path.exists(lettuce_path):
        for subfolder in os.listdir(lettuce_path):  # Loop through all subfolders
            subfolder_path = os.path.join(lettuce_path, subfolder) # Build the full path for each subfolder
            if os.path.isdir(subfolder_path): # checks if path is a folder, not a file
                # Create class name: prefix with "lettuce_" to distinguish
                class_name = f"{subfolder}"  # e.g., "lettuce_healthy", "lettuce_fusarium"
                
                if class_name not in class_mapping:
                    class_mapping[class_name] = class_index
                    class_names.append(class_name)
                    class_index += 1
                
                # Load all images from this subfolder
                for filename in os.listdir(subfolder_path):
                    if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                        images.append(os.path.join(subfolder_path, filename))
                        labels.append(class_mapping[class_name])
    # Process tomato folder
    if os.path.exists(tomato_path):
        for subfolder in os.listdir(tomato_path):  # Loop through all subfolders
            subfolder_path = os.path.join(tomato_path, subfolder) # Build the full path for each subfolder
            if os.path.isdir(subfolder_path): # checks if path is a folder, not a file
                # Create class name: prefix with "tomato_" to distinguish
                class_name = f"{subfolder}"  # e.g., "tomato_healthy", "tomato_Bacterial_spot"
                
                if class_name not in class_mapping:
                    class_mapping[class_name] = class_index
                    class_names.append(class_name)
                    class_index += 1
                
                # Load all images from this subfolder
                for filename in os.listdir(subfolder_path):
                    if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                        images.append(os.path.join(subfolder_path, filename))
                        labels.append(class_mapping[class_name])
    
    return images, labels, class_names  


# Load and split data
all_images, all_labels, class_names = load_data()
num_classes = len(class_names)
print(f"Found {num_classes} classes: {class_names}")

train_images, test_images, train_labels, test_labels = train_test_split(
    all_images, all_labels, test_size=0.2, random_state=42, shuffle=True
)  # total data 675, training 540, and testing 135: total healthy image 452, and fusarium 233, training healthy: 374, training fusarium 166, testing healthy 78 fusarium 57

# Convert labels to strings for DataFrame
train_labels_str = [class_names[label] for label in train_labels]
test_labels_str = [class_names[label] for label in test_labels]

# Create DataFrames for train and test data
train_df = pd.DataFrame({'filename': train_images, 'class': train_labels_str})
test_df = pd.DataFrame({'filename': test_images, 'class': test_labels_str})

# Create ImageDataGenerator instances for training and testing
datagen_train = ImageDataGenerator(
    rescale=1. / 255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)
datagen_test = ImageDataGenerator(rescale=1. / 255)

# Create data generators for training and testing
train_generator = datagen_train.flow_from_dataframe(
    dataframe=train_df,
    x_col='filename',
    y_col='class',
    target_size=(100, 100),
    batch_size=32,
    # save_to_dir='C:/Source_Code/Fusarium_wilt_V1/Result_Major_revision_Aug/comparisons/augmented_images',  # Directory to save images
    save_prefix='aug',
    save_format='png',
    class_mode='categorical'
)
test_generator = datagen_test.flow_from_dataframe(
    dataframe=test_df,
    x_col='filename',
    y_col='class',
    target_size=(100, 100),
    batch_size=32,
    class_mode='categorical'
)

"""
The training dataset consisted of 540 images. During training, random on-the-fly augmentations were applied to these images using transformations such as rotation, 
translation, shearing, zooming, and horizontal flipping. This ensured that the model encountered a unique augmented version of the dataset in each epoch, 
effectively increasing the diversity of the training data without increasing the dataset size.

for 2 epochs:
For data augmentation, we applied several transformations, including rotation, shifting, shearing, zooming, and horizontal flipping, to artificially expand the 
training dataset. During each epoch, the original 540 images were augmented, and 32 augmented images from the first batch were saved. In total, 572 images were saved 
per epoch (32 from the first batch and 540 from the augmented dataset), resulting in 1,144 images saved over 2 epochs.
NUmber of image will be: 572 x number of epochs : original number of training image 540
"""

def build_resnet22(num_classes):
    inputs = tf.keras.Input(shape=(100, 100, 3))
    x = tf.keras.layers.Conv2D(64, (7, 7), padding='same', use_bias=False)(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.MaxPooling2D((3, 3), strides=(2, 2), padding='same')(x)

    def residual_block(x, filters, kernel_size=3, strides=1):
        res = x
        x = tf.keras.layers.Conv2D(filters, kernel_size, padding='same', use_bias=False, strides=strides)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.ReLU()(x)
        x = tf.keras.layers.Conv2D(filters, kernel_size, padding='same', use_bias=False)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        if strides != 1:
            res = tf.keras.layers.Conv2D(filters, (1, 1), padding='same', strides=strides, use_bias=False)(res)
            res = tf.keras.layers.BatchNormalization()(res)
        x = tf.keras.layers.Add()([x, res])
        x = tf.keras.layers.ReLU()(x)
        return x

    # First stage: 3 residual blocks with 64 filters
    x = residual_block(x, 64, kernel_size=3, strides=1)
    x = residual_block(x, 64, kernel_size=3, strides=1)
    x = residual_block(x, 64, kernel_size=3, strides=1)

    # Second stage: 3 residual blocks with 128 filters
    x = residual_block(x, 128, kernel_size=3, strides=2)
    x = residual_block(x, 128, kernel_size=3, strides=1)
    x = residual_block(x, 128, kernel_size=3, strides=1)

    # Third stage: 3 residual blocks with 256 filters
    x = residual_block(x, 256, kernel_size=3, strides=2)
    x = residual_block(x, 256, kernel_size=3, strides=1)
    x = residual_block(x, 256, kernel_size=3, strides=1)

    # Fourth stage: 3 residual blocks with 512 filters
    x = residual_block(x, 512, kernel_size=3, strides=2)
    x = residual_block(x, 512, kernel_size=3, strides=1)
    x = residual_block(x, 512, kernel_size=3, strides=1)

    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(num_classes, activation='softmax')(x)  # Output layer for multi-class classification

    model = tf.keras.Model(inputs=inputs, outputs=x)

    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy', tf.keras.metrics.Precision(), tf.keras.metrics.Recall()])
    return model


# Custom callback to compute and store additional metrics
class MetricsCallback(tf.keras.callbacks.Callback):
    def __init__(self, validation_data):
        super().__init__()
        self.validation_data = validation_data
        self.history = {
            'loss': [],
            'val_loss': [],
            'train_accuracy': [],
            'val_accuracy': [],
            'train_precision': [],
            'val_precision': [],
            'train_recall': [],
            'val_recall': [],
            'train_f1': [],
            'val_f1': []
        }

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}

        # Store loss and val_loss
        self.history['loss'].append(logs.get('loss'))
        self.history['val_loss'].append(logs.get('val_loss'))

        # Get predictions and true labels
        train_data = self.validation_data[0]
        train_labels = self.validation_data[1]
        val_data = self.validation_data[2]
        val_labels = self.validation_data[3]


        train_preds_probs = self.model.predict(train_data, verbose=0)
        train_preds = np.argmax(train_preds_probs, axis=1)  # Get index of highest probability
        train_labels = np.argmax(train_labels, axis=1)  # Convert one-hot to indices


        # Compute metrics for training data
        train_accuracy = accuracy_score(train_labels, train_preds)
        train_precision = precision_score(train_labels, train_preds, average='weighted', zero_division=0)
        train_recall = recall_score(train_labels, train_preds, average='weighted', zero_division=0)
        train_f1 = f1_score(train_labels, train_preds, average='weighted', zero_division=0)

        # Store training metrics
        self.history['train_accuracy'].append(train_accuracy)
        self.history['train_precision'].append(train_precision)
        self.history['train_recall'].append(train_recall)
        self.history['train_f1'].append(train_f1)

        # ---- VAL METRICS ----
        val_preds_probs = self.model.predict(val_data, verbose=0)
        val_preds = np.argmax(val_preds_probs, axis=1)
        val_labels = np.argmax(val_labels, axis=1)

        val_accuracy = accuracy_score(val_labels, val_preds)
        val_precision = precision_score(val_labels, val_preds, average='weighted', zero_division=0)
        val_recall = recall_score(val_labels, val_preds, average='weighted', zero_division=0)
        val_f1 = f1_score(val_labels, val_preds, average='weighted', zero_division=0)

        # Store validation metrics
        self.history['val_accuracy'].append(val_accuracy)
        self.history['val_precision'].append(val_precision)
        self.history['val_recall'].append(val_recall)
        self.history['val_f1'].append(val_f1)

        print(f"Epoch {epoch + 1}: train_accuracy: {train_accuracy:.4f}, val_accuracy: {val_accuracy:.4f}, "
              f"train_precision: {train_precision:.4f}, val_precision: {val_precision:.4f}, "
              f"train_recall: {train_recall:.4f}, val_recall: {val_recall:.4f}, "
              f"train_f1: {train_f1:.4f}, val_f1: {val_f1:.4f}")




epochs=10
resnet_model = build_resnet22(num_classes)
model_name = 'resnet22'
print("Current Model",model_name)


# Prepare data for the callback
train_data, train_labels = next(train_generator)
val_data, val_labels = next(test_generator)
print("Training Shape:",train_data.shape)
print("Validation Shape:",val_data.shape)

# Define the ModelCheckpoint callback to save the best weights based on validation accuracy
checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
     'best_'+model_name+'_weights.h5',  # Path to save the best weights
    monitor='val_accuracy',
    save_best_only=True,
    mode='max',
    verbose=1
)


# Initialize the custom callback
metrics_callback = MetricsCallback(validation_data=(train_data, train_labels, val_data, val_labels))

# Measure inference time
start_time = time.time()
# Train the ResNet18 model
history = resnet_model.fit(
    train_generator,
    validation_data=test_generator,
    epochs=epochs,  # Adjust the number of epochs as needed
    callbacks=[checkpoint_callback, metrics_callback]  # Add the custom metrics callback here
)
end_time = time.time()
total_time = end_time - start_time
formatted_time_training = "{:.2e}".format(total_time)
print("Total time_training:", formatted_time_training)

# Load the best weights from the saved model
resnet_model.load_weights('best_'+model_name+'_weights.h5')

# Save the entire model to a file
resnet_model.save(model_name + '_model31925.h5') # test

# Load the model from the file
loaded_model = tf.keras.models.load_model(model_name+'_model31925.h5') # using this model, that integrated resnet18_model71624

# Evaluate the ResNet18 model
test_loss, test_accuracy, test_precision, test_recall = loaded_model.evaluate(test_generator)




################################## Option 2
# Reset the generator
test_generator.reset()
# Initialize storage for all images and labels
all_images = []
all_labels = []

# Iterate through all batches
for i in range(len(test_generator)):
    images, labels = next(test_generator)
    all_images.append(images)
    all_labels.append(labels)

# Concatenate all images and labels into arrays
all_images = np.concatenate(all_images, axis=0)
all_labels = np.concatenate(all_labels, axis=0)
test_labels=all_labels
print(f"Total test images: {all_images.shape[0]}")

# Measure inference time
start_time = time.time()

test_predictions_scores = loaded_model.predict(all_images)
test_predictions = np.argmax(test_predictions_scores, axis=1)  # Get predicted class index
test_labels_indices = np.argmax(test_labels, axis=1)  # Convert one-hot to indices
#########################################
end_time = time.time()
total_time = end_time - start_time
formatted_time_testing = "{:.2e}".format(total_time)
print("Total time_testing:", formatted_time_testing)

accuracy = accuracy_score(test_labels_indices, test_predictions)
precision = precision_score(test_labels_indices, test_predictions, average='weighted', zero_division=0)
recall = recall_score(test_labels_indices, test_predictions, average='weighted', zero_division=0)
f1 = f1_score(test_labels_indices, test_predictions, average='weighted', zero_division=0)
map_macro = average_precision_score(test_labels, test_predictions_scores, average='macro')
map_weighted = average_precision_score(test_labels, test_predictions_scores, average='weighted')


print(f"Test Accuracy: {accuracy * 100:.2f}%")
print(f"Test Precision: {precision:.2f}")
print(f"Test Recall: {recall:.2f}")
print(f"Test F1 Score: {f1:.2f}")
print(f"mAP (macro): {map_macro:.4f}")
print(f"mAP (weighted): {map_weighted:.4f}")
# print("Predictions:",test_predictions)
# print("Actual:", test_labels)
