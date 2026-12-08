# Data, weights and credits

| Item | Source and handling |
| --- | --- |
| IMDB-WIKI | The age and binary-label preprocessing code reads the IMDB and WIKI cropped archives. ETH Zürich makes the dataset available for academic research only and says image rights remain with their original owners. The images, metadata and processed crops stay local. [Publisher and terms](https://data.vision.ee.ethz.ch/cvl/rrothe/imdb-wiki/#license) |
| FER2013 | The expression loader expects the seven-class image-folder format. The exact local download and its terms are unverified. Consult the terms of the distribution you obtain and the original source. Dataset images stay local. [Original Kaggle challenge](https://www.kaggle.com/competitions/challenges-in-representation-learning-facial-expression-recognition-challenge/rules) · [Example folder-format distribution](https://www.kaggle.com/datasets/msambare/fer2013) |
| Keras checkpoints | Both files contain the expected course model architectures and identify Keras 3.14.1 in their metadata. Their redistribution rights are unverified. Keep the weights local unless you can confirm permission. |
| Llama 3 | Ollama installs the third-party model separately. Use is subject to Meta’s terms. [Ollama model](https://ollama.com/library/llama3) · [Meta Llama 3 Community License](https://github.com/meta-llama/llama3/blob/main/LICENSE) · [Acceptable Use Policy](https://github.com/meta-llama/llama3/blob/main/USE_POLICY.md) |
| Course assets | The cropped expression training plot comes from the university project. Original presentations and remaining plots stay in the course directory. Confirm attribution and permission for any shared coursework before publication. |
| Repository code | The original folder contains no top-level license. A license for the repository code remains to be chosen by the author or rights holders. |

## Expected data layout

~~~text
data/
  raw/
    imdb_crop/imdb.mat
    wiki_crop/wiki.mat
    fer2013/
      train/{angry,disgust,fear,happy,neutral,sad,surprise}/
      test/{angry,disgust,fear,happy,neutral,sad,surprise}/
  processed/
    age_gender/   # Created by process_AG.py
~~~

Keep the original image subdirectories beside each IMDB-WIKI metadata file. The emotion loader infers its class order from the FER2013 folder names. The local webcam edition uses that same alphabetical order.

## Identifiers for the archived local checkpoints

| File | SHA-256 |
| --- | --- |
| emotion_model.keras | 36da952bb2bce5da07f7155a83382994bd383310b3ce5e6902c8949f6c1e3cc5 |
| age_gender_model.keras | 5ffa521885d397e7d1d3b33913ff0ef7d682127292bee191ee952ec435791d39 |
