'''
    source: Nicholas Renotte (https://www.youtube.com/@NicholasRenotte)
    github: https://github.com/nicknochnack/GANBasics/blob/main/FashionGAN-Tutorial.ipynb
    dataset: https://storage.googleapis.com/tensorflow-1-public/tensorflow-3-temp/signs-training.zip
'''

import tensorflow as tf
import tensorflow.keras as keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, Dense, Flatten, Reshape, LeakyReLU, Dropout, UpSampling2D, Input, BatchNormalization, Conv2DTranspose
from tensorflow.keras.optimizers import Adam, RMSprop
from tensorflow.keras.losses import BinaryCrossentropy
from tensorflow.keras.models import Model

import numpy as np
import os

BATCH_SIZE = 128

def map_images(file):
  img = tf.io.decode_png(tf.io.read_file(file))
  img = tf.dtypes.cast(img, tf.float32)
  img = img / 255.0

  return img

filename_dataset = tf.data.Dataset.list_files("data/signs-training/*.png")
image_dataset = filename_dataset.map(map_images).batch(BATCH_SIZE)

def build_generator():
    model = Sequential()
    model.add(Dense(7*7*128, input_dim=128))

    model.add(Reshape((7, 7, 128))),

    model.add(BatchNormalization()),

    model.add(Conv2DTranspose(64, kernel_size=5, strides=2, padding='same', activation='selu')),

    model.add(BatchNormalization()),

    model.add(Conv2DTranspose(1, kernel_size=5, strides=2, padding='same', activation='tanh'))

    return model

def build_discriminator():
    model = Sequential()

    model.add(Conv2D(64, kernel_size=5, strides=2, padding='same',
                           activation=tf.keras.layers.LeakyReLU(alpha=0.2),
                           input_shape=(28, 28, 1))),

    model.add(Dropout(0.4)),

    model.add(Conv2D(128, kernel_size=5, strides=2, padding='same',
                           activation=tf.keras.layers.LeakyReLU(alpha=0.2))),

    model.add(Dropout(0.4)),

    model.add(Flatten()),

    model.add(Dense(1, activation='sigmoid'))

    return model

generator = build_generator()
discriminator = build_discriminator()

g_opt = Adam(learning_rate=0.0001)
d_opt = Adam(learning_rate=0.00001)
g_loss = BinaryCrossentropy()
d_loss = BinaryCrossentropy()

class handSignGAN(Model):
    def __init__(self, generator, discriminator, *args, **kwargs):
        # Pass through args and kwargs to base class
        super().__init__(*args, **kwargs)

        # Create attributes for gen and disc
        self.generator = generator
        self.discriminator = discriminator

    def compile(self, g_opt, d_opt, g_loss, d_loss, *args, **kwargs):
        # Compile with base class
        super().compile(*args, **kwargs)

        # Create attributes for losses and optimizers
        self.g_opt = g_opt
        self.d_opt = d_opt
        self.g_loss = g_loss
        self.d_loss = d_loss

    def train_step(self, batch):
        # Get the data
        real_images = batch
        fake_images = self.generator(tf.random.normal((128, 128, 1)), training=False)

        # Train the discriminator
        with tf.GradientTape() as d_tape:
            # Pass the real and fake images to the discriminator model
            yhat_real = self.discriminator(real_images, training=True)
            yhat_fake = self.discriminator(fake_images, training=True)
            yhat_realfake = tf.concat([yhat_real, yhat_fake], axis=0)

            # Create labels for real and fakes images
            y_realfake = tf.concat([tf.zeros_like(yhat_real), tf.ones_like(yhat_fake)], axis=0)

            # Add some noise to the TRUE outputs
            noise_real = 0.15*tf.random.uniform(tf.shape(yhat_real))
            noise_fake = -0.15*tf.random.uniform(tf.shape(yhat_fake))
            y_realfake += tf.concat([noise_real, noise_fake], axis=0)

            # Calculate loss - BINARYCROSS
            total_d_loss = self.d_loss(y_realfake, yhat_realfake)

        # Apply backpropagation - nn learn
        dgrad = d_tape.gradient(total_d_loss, self.discriminator.trainable_variables)
        self.d_opt.apply_gradients(zip(dgrad, self.discriminator.trainable_variables))

        # Train the generator
        with tf.GradientTape() as g_tape:
            # Generate some new images
            gen_images = self.generator(tf.random.normal((128,128,1)), training=True)

            # Create the predicted labels
            predicted_labels = self.discriminator(gen_images, training=False)

            # Calculate loss - trick to training to fake out the discriminator
            total_g_loss = self.g_loss(tf.zeros_like(predicted_labels), predicted_labels)

        # Apply backprop
        ggrad = g_tape.gradient(total_g_loss, self.generator.trainable_variables)
        self.g_opt.apply_gradients(zip(ggrad, self.generator.trainable_variables))

        return {"d_loss":total_d_loss, "g_loss":total_g_loss}
    
handSign = handSignGAN(generator, discriminator)

handSign.compile(g_opt, d_opt, g_loss, d_loss)

hist = handSign.fit(image_dataset, epochs=1500)

generator.save('model/generator.h5')
discriminator.save('model/discriminator.h5')
