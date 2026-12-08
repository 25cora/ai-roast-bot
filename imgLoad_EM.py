import tensorflow as tf
import keras
from keras import layers
import matplotlib.pyplot as plt

# 1. Configuration
img_height = 48
img_width = 48
batch_size = 32
data_dir = "data/raw/fer2013/train"
test_dir = "data/raw/fer2013/test"

# 2. Load Training & Validation Data (80/20)
train_ds = tf.keras.utils.image_dataset_from_directory(
     data_dir,
     validation_split=0.2,
     subset="training",
     seed=123,
     color_mode='grayscale',
     image_size=(img_height, img_width),
     batch_size=batch_size
)

val_ds = tf.keras.utils.image_dataset_from_directory(
     data_dir,
     validation_split=0.2,
     subset="validation",
     seed=123,
     color_mode='grayscale',
     image_size=(img_height, img_width),
     batch_size=batch_size
)

# 3. Load Test Data
test_ds = tf.keras.utils.image_dataset_from_directory(
     test_dir,
     seed=123,
     color_mode='grayscale',
     image_size=(img_height, img_width),
     batch_size=batch_size
)

class_names = train_ds.class_names
print("Classes found:", class_names)

# 4. Normalize the Data
normalization_layer = layers.Rescaling(1./255)
train_ds = train_ds.map(lambda x, y: (normalization_layer(x), y))
val_ds = val_ds.map(lambda x, y: (normalization_layer(x), y))
test_ds = test_ds.map(lambda x, y: (normalization_layer(x), y))

# 5. Optimization
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)