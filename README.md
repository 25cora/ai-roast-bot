# AI Roast Bot

A university AI prototype that turns webcam frames into a live computer-vision overlay and an optional spoken joke. OpenCV finds faces, two Keras CNNs produce interpretable outputs, and Ollama runs Llama 3 locally to generate a short line.

[Project showcase](docs/index.html) · [Data, weights and credits](PROVENANCE.md)

## Try the sample

Run this from the repository root with Python. The sample uses fictional labels and a scripted line.

~~~powershell
python cvEyes.py --sample
~~~

~~~text
Scripted sample with fictional labels
Surprise | age estimate 24 | class M
Example roast: "That face says you just learned the syllabus has a sequel."
~~~

## How it works

| Stage | Implementation |
| --- | --- |
| Detect and preprocess | OpenCV’s bundled frontal-face Haar cascade finds regions of interest. Each crop becomes a normalized 48 × 48 grayscale tensor. |
| Classify expressions | A three-block Keras CNN with 32, 64 and 128 filters returns scores for seven FER2013 categories. Training uses augmentation, batch normalization, dropout and early stopping. |
| Estimate age and classify the dataset label | A second CNN shares two convolutional blocks across a linear age-regression head and a sigmoid head for the dataset’s binary label. It uses Huber and binary cross-entropy losses respectively. |
| Generate a response | The course version passed all three outputs to Ollama and queued speech on a background thread. In this edition, press **R** to send the largest detected face’s expression label to local Llama 3. Optional pyttsx3 reads the result aloud. |

### What the runs showed

![Archived expression training curves showing rising accuracy and falling loss, with a noisy validation curve](docs/assets/expression-training.png)

In the archived expression run, validation accuracy peaks around **59%** by visual inspection. That figure is from one validation curve. The test directory is loaded by the course code, which records no test-set score. The age and binary-label run also showed erratic validation behavior. Its historical age plot mislabeled normalized MAE as years. Multiply the plotted values by 100 for the corresponding error in years.

Lighting, pose, data coverage and label quality affect these experimental predictions. A face crop cannot establish someone’s feelings or gender identity. The binary labels reflect the original dataset schema. The program does not save webcam frames. The optional generator receives an expression label through the loopback interface.

## Run the webcam demo locally

Use 64-bit CPython 3.13 on Windows and run the commands below from the repository root in PowerShell. The constraints file pins the resolved Windows dependencies. A short virtual-environment path avoids TensorFlow’s installation errors on Windows machines with standard path limits.

~~~powershell
$venv = Join-Path $env:TEMP 'ai-roast-bot-venv'
py -3.13 -m venv $venv
$python = Join-Path $venv 'Scripts\python.exe'
& $python -m pip install -c constraints-windows.txt -r requirements.txt
~~~

Both original Keras checkpoints stay outside this repository. On the machine with the course project, point to their existing folder. On another machine, use authorized copies or checkpoints produced by the training scripts.

~~~powershell
& $python cvEyes.py --model-dir "C:\Uni\AI" --check-models
& $python cvEyes.py --model-dir "C:\Uni\AI" --camera 0
~~~

The model check runs both checkpoints on a blank synthetic crop. The labels it prints are arbitrary. For the webcam demo, allow desktop camera access, use the app with consenting participants, and press **Q** to exit. If index 0 is unavailable, try **--camera 1**, which was the original project’s camera index.

### Optional generation and speech

Install and start [Ollama for Windows](https://ollama.com/download/windows). Pull [Llama 3 8B](https://ollama.com/library/llama3) and run the webcam with generation enabled.

~~~powershell
ollama pull llama3:8b
& $python -m pip install -c constraints-windows.txt -r requirements-roast.txt
& $python cvEyes.py --model-dir "C:\Uni\AI" --roast
~~~

With the OpenCV window focused and a face visible, press **R**. The frame pauses while the line is generated. Add **--speak** to read it aloud through Windows’ installed speech engine.

## Recreate the training runs

Use data you have permission to access. The expected folder layout and source terms are in [PROVENANCE.md](PROVENANCE.md). Run these commands from the **portfolio repository root** so outputs go into the portfolio working copy.

~~~powershell
& $python -m pip install -c constraints-windows.txt -r requirements-training.txt
& $python process_AG.py
& $python train_AG.py
& $python train_EM.py
& $python cvEyes.py --check-models
~~~

Age and binary-label preprocessing uses up to 20,000 accepted crops per IMDB-WIKI source. For each training run, close the Matplotlib window to let the script save its checkpoint. The training scripts overwrite same-named checkpoints in the current directory. These commands recreate the training workflow. Initialization, hardware, sample selection and the age/gender script’s ordering-dependent validation split can change the results.

## GitHub Pages

Open [docs/index.html](docs/index.html) to preview the static case study. The page uses a scripted example with local assets. After the repository has been authorized for publication, select **Settings → Pages → Deploy from a branch → main → /docs**. [GitHub Pages publishing guide](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site)
