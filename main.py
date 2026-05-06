import cv2
import os
import tensorflow as tf
from tensorflow import keras
from PIL import Image
import numpy as np

from sklearn.model_selection import train_test_split
from keras.utils import normalize
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, Activation

image_directory = 'datasets/'

no_tumor_images = os.listdir(image_directory + 'no/')
yes_tumor_images = os.listdir(image_directory + 'yes/')

# Initialize lists to store images and labels
dataset = []
labels = []
INPUT_SIZE = 64

# Process images without tumors
for i, image_name in enumerate(no_tumor_images):
    if (image_name.split('.')[1] == 'jpg'):
        # Read and resize image
        image = cv2.imread(image_directory + 'no/' + image_name)
        image = Image.fromarray(image, 'RGB')
        image = image.resize((INPUT_SIZE, INPUT_SIZE))
        dataset.append(np.array(image))  # Add image to dataset
        labels.append(0)  # Add label (0 for no tumor)

# Process images with tumors
for i, image_name in enumerate(yes_tumor_images):
    if (image_name.split('.')[1] == 'jpg'):
        # Read and resize image
        image = cv2.imread(image_directory + 'yes/' + image_name)
        image = Image.fromarray(image, 'RGB')
        image = image.resize((INPUT_SIZE, INPUT_SIZE))
        dataset.append(np.array(image))  # Add image to dataset
        labels.append(1)  # Add label (1 for tumor)

# print(len(dataset))
# print(len(labels))

dataset = np.array(dataset)
labels = np.array(labels)

# Split dataset into training and testing sets
x_train, x_test, y_train, y_test = train_test_split(
    dataset, labels, test_size=0.2, random_state=0)

# Reshape = (n,image_width,image_height,n_channels)

# print(x_train.shape)
# print(y_train.shape)

# print(x_test.shape)
# print(y_test.shape)

# Normalize pixel values to be between 0 and 1
x_train = normalize(x_train, axis=1)
x_test = normalize(x_test, axis=1)

# Model building
model = Sequential()

# Convolutional layers
model.add(Conv2D(32, (3, 3), input_shape=(INPUT_SIZE, INPUT_SIZE, 3)))
model.add(Activation('relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))

model.add(Conv2D(32, (3, 3), kernel_initializer='he_uniform'))
model.add(Activation('relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))

model.add(Conv2D(64, (3, 3), kernel_initializer='he_uniform'))
model.add(Activation('relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))

# Flatten layer
model.add(Flatten())

# Dense layers
model.add(Dense(64))
model.add(Activation('relu'))
model.add(Dropout(0.5))
model.add(Dense(1))
model.add(Activation('sigmoid'))

# Note - 1
# Binary CrossEntropy = 1, sigmoid
# Cross Entropy = 2, softmax


# Compile the model
model.compile(loss='binary_crossentropy',
              optimizer='adam', metrics=['accuracy'])


# Train the model
model.fit(x_train, y_train,
          batch_size=16,
          epochs=10,
          verbose=1,
          validation_data=(x_test, y_test),
          shuffle=False)

model.save('model.h5')
