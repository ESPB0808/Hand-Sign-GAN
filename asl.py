import tensorflow as tf
import tensorflow.keras as keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, Dense, Flatten, Reshape, LeakyReLU, Dropout, UpSampling2D, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import BinaryCrossentropy
from tensorflow.keras.models import Model

import matplotlib.pyplot as plt
import numpy as np
import os

# import urllib.request
# import zipfile
# from IPython import display
# from PIL import Image

BATCH_SIZE = 32

def map_images(file):
  img = tf.io.decode_png(tf.io.read_file(file))
  img = tf.dtypes.cast(img, tf.float32)
  img = img / 255.0

  return img

filename_dataset = tf.data.Dataset.list_files("data/signs-training/*.png")
image_dataset = filename_dataset.map(map_images).batch(BATCH_SIZE)

random_normal_dimensions = 32

generator = keras.models.Sequential([
    tf.keras.layers.Dense(7 * 7 * 128, input_shape=[random_normal_dimensions], activation='relu'),

    tf.keras.layers.Reshape((7, 7, 128)),

    tf.keras.layers.BatchNormalization(),

    tf.keras.layers.Conv2DTranspose(64, kernel_size=5, strides=2, padding='same', activation='selu'),

    tf.keras.layers.BatchNormalization(),

    tf.keras.layers.Conv2DTranspose(1, kernel_size=5, strides=2, padding='same', activation='tanh')
])

discriminator = keras.models.Sequential([
    tf.keras.layers.Conv2D(64, kernel_size=5, strides=2, padding='same',
                           activation=tf.keras.layers.LeakyReLU(alpha=0.2),
                           input_shape=(28, 28, 1)),

    tf.keras.layers.Dropout(0.4),

    tf.keras.layers.Conv2D(128, kernel_size=5, strides=2, padding='same',
                           activation=tf.keras.layers.LeakyReLU(alpha=0.2)),

    tf.keras.layers.Dropout(0.4),

    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(1, activation='sigmoid')
])

discriminator.compile(optimizer=tf.keras.optimizers.RMSprop(),
                      loss=tf.keras.losses.BinaryCrossentropy())
discriminator.trainable = False

gan = keras.models.Sequential([generator, discriminator])
gan.compile(optimizer=tf.keras.optimizers.RMSprop(),
            loss=tf.keras.losses.BinaryCrossentropy())

def train_gan(gan, dataset, random_normal_dimensions, n_epochs=50):
    # get the two sub networks from the GAN model
    generator, discriminator = gan.layers

    for epoch in range(n_epochs):
        print("Epoch {}/{}".format(epoch + 1, n_epochs))
        for real_images in dataset:

            # infer batch size from the current batch of real images
            real_batch_size = real_images.shape[0]

            # Train the discriminator - PHASE 1
            # Create the noise
            noise = tf.random.normal(shape=(real_batch_size, random_normal_dimensions))

            # Use the noise to generate fake images
            fake_images = generator(noise)

            # Create a list by concatenating the fake images with the real ones
            mixed_images = tf.concat([fake_images, real_images], axis=0)

            # Create the labels for the discriminator
            # 0 for the fake images
            # 1 for the real images
            discriminator_labels = tf.constant([[0.]] * real_batch_size + [[1.]] * real_batch_size)

            # Ensure that the discriminator is trainable
            discriminator.trainable = True

            # Use train_on_batch to train the discriminator with the mixed images and the discriminator labels
            discriminator.train_on_batch(mixed_images, discriminator_labels)

            # Train the generator - PHASE 2
            # create a batch of noise input to feed to the GAN
            noise = tf.random.normal(shape=[real_batch_size, random_normal_dimensions])

            # label all generated images to be "real"
            generator_labels = tf.constant([[1.]] * real_batch_size)

            # Freeze the discriminator
            discriminator.trainable = False

            # Train the GAN on the noise with the labels all set to be true
            gan.train_on_batch(noise, generator_labels)

    return fake_images

EPOCHS = 1000

fake_images = train_gan(gan, image_dataset, random_normal_dimensions, EPOCHS)

generator.save('model1/generator.h5')
discriminator.save('model1/discriminator.h5')
gan.save("model1/gan-model.h5")