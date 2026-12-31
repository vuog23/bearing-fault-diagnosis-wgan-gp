# Rolling bearing fault diagnosis with WGAN-GP and compact CNNs

This graduation thesis investigates how synthetic training images can help classify bearing faults when some operating conditions have fewer examples than others. The pipeline converts vibration signals from the Case Western Reserve University (CWRU) bearing dataset into time-frequency images, augments underrepresented classes with WGAN-GP, and compares four compact CNNs on two image representations.

**TinyNet_d with CWT scalograms achieved the highest reported accuracy (96.4%).** On STFT spectrograms, GhostNetV3 led with 93.2% accuracy. GhostNetV3 was the only model whose accuracy increased when switching from scalograms to spectrograms.

[Results](#classification-results) · [Run the monitor](#run-the-monitor) · [Training workflow](#training-workflow)

## From vibration to fault class

The system classifies each 2,048-sample window as **normal (0)**, **outer race fault (1)**, **inner race fault (2)**, or **ball fault (3)**. At 12 kHz, one window covers approximately 171 ms.

Each window is standardized and converted to a 128 × 128 grayscale image. Both transforms use log-scaled magnitude and min–max normalization.

| Input | Transform | Parameters |
| --- | --- | --- |
| Scalogram | Continuous wavelet transform (CWT) | Morlet wavelet, scales 1–128 |
| Spectrogram | Short-time Fourier transform (STFT) | Hann window, 256 samples, 128-sample overlap |

The STFT overlap applies inside each image. The monitor advances by 2,048 samples between predictions, so consecutive classification windows do not overlap.

## Training workflow

![WGAN-GP training workflow from bearing vibration signals to augmented training data](image/diagram.png)

The generator maps a 256-dimensional noise vector to a synthetic time-frequency image. The critic scores real and generated images. Training uses five critic updates per generator update and a gradient penalty weight of 10. Generated minority-class images are combined with real training images before CNN training.

![Generator, critic, upsampling and residual downsampling blocks](image/architecture.png)

### Generated image quality

The figures track Fréchet Inception Distance (FID) and Kernel Inception Distance (KID) during training. The first two plots show the distances between real and generated image features. The third shows the standard deviation of the KID estimates.

**CWT scalograms**

![Scalogram WGAN-GP training curves for FID, mean KID and KID standard deviation](image/scalogram_wgangp_result.png)

**STFT spectrograms**

![Spectrogram WGAN-GP training curves for FID, mean KID and KID standard deviation](image/spectrogram_wgangp_result.png)

## Classification results

The following tables reproduce Tables 7 and 8 from the thesis. Bold values mark the best result in each column for that input. All scores are reported on a 0–1 scale. The monitor lists TinyNet_d as TinyNetD.

### Table 7. CWT scalograms

| Model | Accuracy | Precision | Recall | F1 | AUC | Cohen’s κ | MCC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EdgeNeXt-XXS | 0.873 | 0.918 | 0.873 | 0.871 | 0.978 | 0.810 | 0.825 |
| GhostNetV3 | 0.919 | 0.957 | 0.920 | 0.930 | 0.984 | 0.879 | 0.887 |
| MobileNetV4 | 0.954 | 0.965 | 0.958 | 0.960 | 0.998 | 0.931 | 0.933 |
| **TinyNet_d** | **0.964** | **0.969** | **0.962** | **0.964** | **0.999** | **0.947** | **0.948** |

### Table 8. STFT spectrograms

| Model | Accuracy | Precision | Recall | F1 | AUC | Cohen’s κ | MCC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EdgeNeXt-XXS | 0.798 | 0.820 | 0.819 | 0.819 | 0.950 | 0.704 | 0.705 |
| **GhostNetV3** | **0.932** | **0.949** | **0.934** | **0.941** | **0.991** | **0.900** | **0.901** |
| MobileNetV4 | 0.872 | 0.896 | 0.878 | 0.878 | 0.970 | 0.809 | 0.816 |
| TinyNet_d | 0.863 | 0.893 | 0.861 | 0.861 | 0.957 | 0.795 | 0.807 |

TinyNet_d showed the largest accuracy difference between inputs, gaining **10.1 percentage points** with scalograms. GhostNetV3 gained **1.3 percentage points** with spectrograms. The tables compare model and transform combinations. Measuring the contribution of augmentation separately requires results from a matching run trained on real data alone.

## Run the monitor

![Vibration monitor showing the raw waveform, STFT spectrogram, prediction and ground-truth tracks, session summary and fault transitions](image/monitor-demo.png)

*Synthetic demo of 48 windows with simulated predictions and timings. Two misclassified windows give 46/48 correct (95.8%). The classification tables above report the thesis results.*

The FastAPI app streams predictions from a local MATLAB recording using ONNX Runtime. Run the following commands in PowerShell from the repository root with Python 3.12 and uv installed.

~~~powershell
uv venv --python 3.12
uv pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn monitor.app.main:app --reload --port 8000
~~~

If the project environment is already set up, run just the last command. Open [the dashboard](http://127.0.0.1:8000).

### Required files

- **Recording.** Enter the full path to a local .mat file on the server. The drive-end signal key must contain `DE_time`. Optional sample-level labels use a key containing `ground_truth` or `groud_truth`. The loader downsamples recordings whose path contains `Normal` by a factor of four, so check the path when using custom recordings.
- **Classifier.** Place the INT8 model for the selected transform and network under `models/ONNX/CNN/<TRANSFORM>/<MODEL>/best_model_int8.onnx`. For example, TinyNetD with CWT uses `models/ONNX/CNN/SCALOGRAM/TinyNetD/best_model_int8.onnx`. See the [model path mapping](monitor/app/router.py) for all eight combinations.

Select a transform and model, set the confidence threshold, and click **Start monitor**. The default threshold is 80%. When confidence falls below the threshold, the monitor assigns the window to Normal. This affects the fault counts, event log and session accuracy.

### Reading a session

| Panel | What it shows |
| --- | --- |
| Raw signal | The latest 2,048 vibration samples plotted against time within the window. |
| Time-frequency domain | A browser-computed CWT scalogram or STFT spectrogram from the same samples. The vertical axis spans 0–6,000 Hz. Purple indicates low magnitude and yellow marks the window peak. |
| Window classification | Recent predictions and an optional ground-truth track. Each reference label comes from the majority class in that window. |
| Session summary | Normal and fault counts, average preprocessing and inference times, live accuracy and misclassified window count. |
| Impulse detection | The initial prediction and each subsequent class change, with window start time, class, confidence, preprocessing time and inference time. |

Accuracy is the fraction of labeled windows whose final prediction matches the reference class. Repeated predictions count toward the summary even when the event log skips them. Accuracy and misclassifications display a dash when no labels are available.

## Repository guide

| Location | Contents |
| --- | --- |
| [monitor/](monitor/) | FastAPI routes, browser dashboard and live signal visualization |
| [notebooks/](notebooks/) | Exploratory analysis, data preparation, augmentation, classifier training and ONNX export |
| [src/](src/) | Signal processing, model definitions, training and evaluation code |
| [image/](image/) | Architecture diagrams and WGAN-GP training figures |
| [requirements.txt](requirements.txt) | Monitor dependencies |

The training notebooks also require PyTorch and their experiment-specific dependencies. Recordings and exported model weights are stored locally and excluded from version control.
