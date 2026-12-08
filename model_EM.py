import keras
from keras import layers, Sequential

def build_emotion_model():

     augmentor = Sequential([
          layers.RandomFlip("horizontal"),
          layers.RandomRotation(0.1),
          layers.RandomZoom(0.1)
     ])

     model = keras.models.Sequential([
          # Block 1
          layers.Input(shape=(48, 48, 1)),
          augmentor,

          layers.Conv2D(32, (3, 3), activation='relu', padding = 'same'),
          layers.BatchNormalization(),
          layers.MaxPooling2D((2, 2)),
          layers.Dropout(0.2),

          # Block 2
          layers.Conv2D(64, (3, 3), activation='relu', padding = 'same'),
          layers.BatchNormalization(),
          layers.MaxPooling2D((2, 2)),
          layers.Dropout(0.2),

          # Block 3
          layers.Conv2D(128, (3, 3), activation='relu', padding= 'same'),
          layers.BatchNormalization(),
          layers.MaxPooling2D((2, 2)),
          layers.Dropout(0.3),

          # Classification Head
          layers.Flatten(),
          layers.Dense(128, activation='relu'),
          layers.BatchNormalization(),
          layers.Dropout(0.5),
          layers.Dense(7, activation='softmax') # 7 emotions
     ])

     model.compile(optimizer='adam',
                   loss='sparse_categorical_crossentropy',
                   metrics=['accuracy'])
     return model

my_model = build_emotion_model()
my_model.summary()