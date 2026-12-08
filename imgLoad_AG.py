import os
import numpy as np
import tensorflow as tf
from keras import layers

def load_age_gender_data(data_dir, img_size=(48, 48)):
     images = []
     age_labels = []
     gender_labels = []

     for filename in os.listdir(data_dir):
          if filename.endswith('.jpg'):
               parts = filename.split('_')
               age = int(parts[0])
               gender = int(parts[1])

               img_path = os.path.join(data_dir, filename)
               img = tf.keras.utils.load_img(img_path, color_mode='grayscale', target_size=img_size)
               img_array = tf.keras.utils.img_to_array(img) / 255.0

               images.append(img_array)
               age_labels.append(age)
               gender_labels.append(gender)

     return np.array(images), np.array(age_labels), np.array(gender_labels)

data_path = "data/processed/age_gender"
X, y_age, y_gender = load_age_gender_data(data_path)

print(f"Loaded {len(X)} images")
