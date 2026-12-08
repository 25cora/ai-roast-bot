import os
import cv2
import numpy as np
from scipy.io import loadmat
from datetime import datetime

# 1. Config
DATASETS = [
     {"name": "imdb", "dir": "data/raw/imdb_crop", "mat": "imdb.mat"},
     {"name": "wiki", "dir": "data/raw/wiki_crop", "mat": "wiki.mat"}
]
OUTPUT_DIR = "data/processed/age_gender"
DS_LIMIT = 20000

if not os.path.exists(OUTPUT_DIR):
     os.makedirs(OUTPUT_DIR)

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def calculate_age(photo_taken, dob):
     try: 
          birth_year = datetime.fromordinal(max(int(dob) - 366, 1)).year
          return photo_taken - birth_year
     except:
          return None
     
# 2. Main Loop
for ds in DATASETS:
     mat_path = os.path.join(ds["dir"], ds["mat"])
     if not os.path.exists(mat_path):
          print(f"Skipping {ds['name']} - file not found")
          continue

     print(f"--- Processing {ds['name'].upper()} ---")
     data = loadmat(mat_path)
     root = data[ds["name"]][0, 0]

     full_path = root['full_path'][0]
     gender = root['gender'][0]
     dob = root['dob'][0]
     photo_taken = root['photo_taken'][0]
     face_score = root['face_score'][0]

     processed_count = 0

     for i in range(len(full_path)):
          if processed_count >= DS_LIMIT: break

          if face_score[i] < 1.0 or np.isnan(gender[i]):
               continue

          age = calculate_age(photo_taken[i], dob[i])
          if age is None or age < 0 or age > 100:
               continue

          img_path = os.path.join(ds["dir"], full_path[i][0])
          img = cv2.imread(img_path)
          if img is None:
               continue

          gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
          faces = face_cascade.detectMultiScale(gray, 1.3, 5)

          for (x, y, w, h) in faces:
               face_crop = gray[y:y+h, x:x+w]
               final_img = cv2.resize(face_crop, (48, 48))

               filename = f"{int(age)}_{int(gender[i])}_{ds['name']}_{processed_count}.jpg"
               cv2.imwrite(os.path.join(OUTPUT_DIR, filename), final_img)

               processed_count += 1
               if processed_count % 500 == 0:
                    print(f"Saved {processed_count} from {ds['name']}...")
               break

print(f"All done. Total processed images in {OUTPUT_DIR}")