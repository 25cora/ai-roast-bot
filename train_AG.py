from imgLoad_AG import X, y_age, y_gender
from model_AG import build_age_gender_model
import matplotlib.pyplot as plt
from keras.callbacks import EarlyStopping

def plot_ag_history(history):
     epochs_range = range(len(history.history['loss']))

     plt.figure(figsize=(15, 5))

     # 1 Gender Accuracy
     plt.subplot(1, 3, 1)
     plt.plot(epochs_range, history.history['gender_output_accuracy'], label='Train')
     plt.plot(epochs_range, history.history['val_gender_output_accuracy'], label='Val')
     plt.title('Gender Accuracy')
     plt.legend()

     # 2. Age MAE (Mean Absolute Error)
     plt.subplot(1, 3, 2)
     plt.plot(epochs_range, history.history['age_output_mae'], label='Train')
     plt.plot(epochs_range, history.history['val_age_output_mae'], label='Val')
     plt.title('Age Error (Years)')
     plt.legend()

     # 3. Total Loss
     plt.subplot(1, 3, 3)
     plt.plot(epochs_range, history.history['loss'], label='Total Loss')
     plt.plot(epochs_range, history.history['val_loss'], label='Val Total Loss')
     plt.title('Combined Training Loss')
     plt.legend()

     plt.tight_layout()
     plt.show()

early_stop = EarlyStopping(
     monitor='val_loss',
     patience=5,
     restore_best_weights=True
)

model = build_age_gender_model()

y_age = y_age / 100.0

history = model.fit(
     X,
     {'age_output': y_age, 'gender_output': y_gender},
     epochs=50,
     batch_size=32,
     validation_split=0.2,
     callbacks=[early_stop]
)

plot_ag_history(history)

model.save('age_gender_model.keras')
print("Multitask model saved.")


