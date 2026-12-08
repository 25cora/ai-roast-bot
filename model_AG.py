import keras
from keras import layers, Model, Sequential

def build_age_gender_model():
     inputs = layers.Input(shape=(48, 48, 1))

     augmentor = Sequential([
          layers.RandomFlip("horizontal"),
          layers.RandomRotation(0.1),
     ])

     x = augmentor(inputs)

     # Shared Feature Extractor
     x = layers.Conv2D(32, (3, 3), activation='relu')(x)
     x = layers.MaxPooling2D((2, 2))(x)
     x = layers.BatchNormalization()(x)

     x = layers.Conv2D(64, (3, 3), activation='relu')(x)
     x = layers.MaxPooling2D((2, 2))(x)
     x = layers.BatchNormalization()(x)

     shared_features = x

     # Age Branch
     age_x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(shared_features)
     age_x = layers.Flatten()(age_x)
     age_x = layers.Dense(32, activation='relu')(age_x)
     age_x = layers.Dropout(0.3)(age_x)
     age_output = layers.Dense(1, name='age_output')(age_x)

     # Gender Branch
     gender_x = layers.Flatten()(shared_features)
     gender_x = layers.Dense(32, activation='relu')(gender_x)
     gender_x = layers.Dropout(0.3)(gender_x)
     gender_output = layers.Dense(1, activation='sigmoid', name='gender_output')(gender_x)

     model = Model(inputs=inputs, outputs=[age_output, gender_output])

     model.compile(
          optimizer='adam',
          loss={'age_output': 'huber', 'gender_output': 'binary_crossentropy'},
          metrics={'age_output': 'mae', 'gender_output': 'accuracy'}
     )
     return model