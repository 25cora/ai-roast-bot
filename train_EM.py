from imgLoad_EM import train_ds, val_ds
from model_EM import build_emotion_model
import keras
import matplotlib.pyplot as plt

early_stop = keras.callbacks.EarlyStopping(
     monitor='val_loss',
     patience=5,
     restore_best_weights=True
)

def plot_history(history):
     acc = history.history['accuracy']
     val_acc = history.history['val_accuracy']
     loss = history.history['loss']
     val_loss = history.history['val_loss']
     epochs_range = range(len(acc))

     plt.figure(figsize=(12, 5))

     # Plot Accuracy           
     plt.subplot(1, 2, 1)
     plt.plot(epochs_range, acc, label='Training Accuracy')
     plt.plot(epochs_range, val_acc, label='Validation Accuracy')
     plt.title('Training and Validation Accuracy')
     plt.legend(loc='lower right')

     # Plot Loss
     plt.subplot(1, 2, 2)
     plt.plot(epochs_range, loss, label='Training Loss')
     plt.plot(epochs_range, val_loss, label='Validation Loss')
     plt.title('Emotion Model Loss')
     plt.legend(loc='upper right')

     plt.show()

# 1. Initialize model
model = build_emotion_model()

# 2. Train the model
history = model.fit(
     train_ds,
     validation_data=val_ds,
     epochs=50,
     callbacks=[early_stop]
)

plot_history(history)

# 3. Save the model
model.save('emotion_model.keras')
print("Model saved as 'emotion_model.keras'")