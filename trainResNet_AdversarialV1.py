import os
import pathlib
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, average_precision_score
import json
import matplotlib.pyplot as plt
import time
import pyautogui

# Define the path to the dataset
path = 'C:/Source_Code/Sample_Dataset/Datasets_300_size_potential_fusariumV1_100/datasets/train' #

# Define paths for each class
healthy_path = os.path.join(path, 'healthy')
fusarium_path = os.path.join(path, 'fusarium')

# Ensure the class directories exist
if not os.path.exists(healthy_path):
    raise FileNotFoundError(f"Healthy path '{healthy_path}' does not exist. Please create the 'healthy' directory.")
if not os.path.exists(fusarium_path):
    raise FileNotFoundError(f"Fusarium path '{fusarium_path}' does not exist. Please create the 'fusarium' directory.")

# Load image file paths and labels
def load_data():
    images = []
    labels = []
    for label, folder in enumerate(['fusarium', 'healthy']):
        folder_path = os.path.join(path, folder)
        for filename in os.listdir(folder_path):
            if filename.endswith('.png'):  # Assuming all images are in PNG format
                images.append(os.path.join(folder_path, filename))
                labels.append(label)  # Use 0 for fusarium and 1 for healthy
    return images, labels


# Load and split data
all_images, all_labels = load_data()
train_images, test_images, train_labels, test_labels = train_test_split(
    all_images, all_labels, test_size=0.2, random_state=42, shuffle=True
)  # total data 675, training 540, and testing 135: total healthy image 452, and fusarium 233, training healthy: 374, training fusarium 166, testing healthy 78 fusarium 57

# Convert labels to strings for DataFrame
train_labels_str = ['healthy' if label == 1 else 'fusarium' for label in train_labels]
test_labels_str = ['healthy' if label == 1 else 'fusarium' for label in test_labels]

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
    class_mode='binary'
)
test_generator = datagen_test.flow_from_dataframe(
    dataframe=test_df,
    x_col='filename',
    y_col='class',
    target_size=(100, 100),
    batch_size=32,
    class_mode='binary'
)





# epochs=10
# resnet_model = build_resnet22()
model_name = 'resnet22'

# # Load the model from the file
# loaded_model = tf.keras.models.load_model('C:/Source_Code/Sample_Dataset/Datasets_300_size_potential_fusariumV1_100/datasets/train' + '/resnet18_model71624.h5')
# loaded_model = tf.keras.models.load_model('C:/Source_Code/Sample_Dataset/Datasets_300_size_potential_fusariumV1_100/datasets/train' + '/resnet18_model.h5')
path= 'C:/Source_Code/Fusarium_wilt_V1/Result_Major_revision_Aug/comparisons/'+model_name +"/"
loaded_model = tf.keras.models.load_model(path +model_name+'_model31925.h5')
#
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
test_predictions = (test_predictions_scores > 0.5).astype('int32').flatten()
#########################################
end_time = time.time()
total_time = end_time - start_time
formatted_time_testing = "{:.2e}".format(total_time)
print("Total time_training:", formatted_time_testing)

ap = average_precision_score(test_labels, test_predictions_scores)  # ≈ mAP for binary class
accuracy = accuracy_score(test_labels, test_predictions)
precision = precision_score(test_labels, test_predictions)
recall = recall_score(test_labels, test_predictions)
f1 = f1_score(test_labels, test_predictions)
print("Estimated mAP / Average Precision:", ap)
print(f"Test Accuracy: {accuracy * 100:.2f}%")
print(f"Test Precision: {precision:.2f}")
print(f"Test Recall: {recall:.2f}")
print(f"Test F1 Score: {f1:.2f}")
# print("Predictions:",test_predictions)
# print("Actual:", test_labels)

# -------------------------
# FGSM & PGD attack functions
# -------------------------
def fgsm_attack(model, images, labels, epsilon=0.01):
    """
    Single-step FGSM attack
    images: numpy array, scaled 0-1
    labels: numpy array of 0/1
    """
    images_tf = tf.convert_to_tensor(images, dtype=tf.float32)
    labels_tf = tf.convert_to_tensor(labels, dtype=tf.float32)
    labels_tf = tf.reshape(labels_tf, (-1, 1))

    with tf.GradientTape() as tape:
        tape.watch(images_tf)
        preds = model(images_tf)
        loss = tf.keras.losses.binary_crossentropy(labels_tf, preds)

    grad = tape.gradient(loss, images_tf)
    signed_grad = tf.sign(grad)
    adv = images_tf + epsilon * signed_grad
    adv = tf.clip_by_value(adv, 0.0, 1.0)
    return adv.numpy()

def pgd_attack(model, images, labels, epsilon=0.03, alpha=0.005, steps=10):
    """
    Iterative PGD attack (L-infinity)
    images: numpy array, scaled 0-1
    labels: numpy array of 0/1
    """
    orig = tf.convert_to_tensor(images, dtype=tf.float32)
    adv = tf.identity(orig)
    labels_tf = tf.reshape(tf.convert_to_tensor(labels, dtype=tf.float32), (-1, 1))

    for _ in range(steps):
        with tf.GradientTape() as tape:
            tape.watch(adv)
            preds = model(adv)
            loss = tf.keras.losses.binary_crossentropy(labels_tf, preds)
        grad = tape.gradient(loss, adv)
        adv = adv + alpha * tf.sign(grad)
        # Project back onto epsilon-ball
        adv = tf.clip_by_value(adv, orig - epsilon, orig + epsilon)
        adv = tf.clip_by_value(adv, 0.0, 1.0)
    return adv.numpy()

# -------------------------
# Apply attacks and evaluate
# -------------------------
# Select subset for speed (adjust as needed)
n_sample = min(128, all_images.shape[0])
sample_images = all_images[:n_sample]
sample_labels = all_labels[:n_sample]

# FGSM
fgsm_eps = 0.01
fgsm_images = fgsm_attack(loaded_model, sample_images, sample_labels, epsilon=fgsm_eps)
fgsm_preds = (loaded_model.predict(fgsm_images) > 0.5).astype('int32').flatten()
fgsm_acc = accuracy_score(sample_labels, fgsm_preds)

# PGD
# pgd_eps = 0.03
# pgd_alpha = 0.005
# pgd_steps = 10
# pgd_images = pgd_attack(loaded_model, sample_images, sample_labels, epsilon=pgd_eps, alpha=pgd_alpha, steps=pgd_steps)
# pgd_preds = (loaded_model.predict(pgd_images) > 0.5).astype('int32').flatten()
# pgd_acc = accuracy_score(sample_labels, pgd_preds)

# print("\n--- Adversarial Attack Results ---")
# print(f"Clean accuracy (on same subset): {accuracy_score(sample_labels, (loaded_model.predict(sample_images) > 0.5).astype('int32').flatten())*100:.2f}%")
# print(f"FGSM Accuracy (ε={fgsm_eps}): {fgsm_acc*100:.2f}%")
# print(f"PGD Accuracy (ε={pgd_eps}, α={pgd_alpha}, steps={pgd_steps}): {pgd_acc*100:.2f}%")
