# 🔍 DEEPTRACE
### AI-Powered Deepfake Detection & Media Forensics

DEEPTRACE is a deep learning-based media forensics project designed to identify potentially manipulated audio and video content using artificial intelligence.

It provides an interactive web application built with Streamlit, allowing users to upload media files and receive AI-based REAL or FAKE predictions.

---
## 🖥️ Application Preview

![DEEPTRACE Dashboard](screenshots/dashboard.png)
## 🚀 Features

### 🎧 Audio Deepfake Detection
- Detects potentially synthetic or manipulated audio.
- Uses a CNN-LSTM deep learning architecture.
- Processes audio using Librosa and Mel Spectrograms.

### 🎬 Video Deepfake Detection
- Analyzes video frames to identify potential visual manipulation.
- Uses a ResNet18 convolutional neural network.
- Extracts frames using OpenCV and FFmpeg.

### 🧠 Multimodal Deepfake Detection
- Combines audio and visual information.
- Experiments with attention-based feature fusion.
- Provides an experimental audio-video screening capability.

### 🌐 Interactive Web Application
- Built using Streamlit.
- Simple media upload interface.
- Displays REAL/FAKE predictions.
- Shows real and fake probability scores.

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| PyTorch | Deep learning framework |
| CNN-LSTM | Audio classification |
| ResNet18 | Video classification |
| OpenCV | Video processing |
| Librosa | Audio processing |
| FFmpeg | Media extraction |
| NumPy | Numerical processing |
| Streamlit | Web application |

---

## 🏗️ Project Structure

```text
DEEPTRACE/
│
├── detection/
│   ├── detect_audio.py
│   ├── detect_video.py
│   └── detect_av.py
│
├── evaluation/
│   ├── confusion_matrix.py
│   ├── evaluate_audio.py
│   ├── evaluate_video.py
│   └── metrics.py
│
├── models/
│   ├── audio_cnn_lstm.py
│   ├── video_cnn.py
│   ├── multimodal_model.py
│   └── multimodal_attention.py
│
├── preprocessing/
│   ├── audio_preprocessing.py
│   ├── video_preprocessing.py
│   └── av_preprocessing.py
│
├── training/
│   ├── train_audio.py
│   ├── train_video.py
│   ├── train_av.py
│   └── train_attention.py
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/DEEPTRACE.git
```

### 2. Navigate to the project directory

```bash
cd DEEPTRACE
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Install and configure FFmpeg

FFmpeg is required for media processing. Install it and make sure it is available in your system PATH.

### 7. Add trained model checkpoints

The trained model checkpoint files are not included in this GitHub repository.

Place the required model files in the `saved_models/` directory using the filenames expected by the detection scripts.

### 8. Run the application

```bash
streamlit run app.py
```

Open the local Streamlit address displayed in your terminal.

---

## 📊 Model Evaluation

The project uses accuracy, precision, recall, F1-score and confusion matrices to evaluate model performance.

| Model | Architecture | Reported Evaluation Accuracy |
|---|---|---:|
| Audio Detection | CNN-LSTM | 99.93% |
| Video Detection | ResNet18 | 82% |
| Multimodal Attention | Attention Fusion | 54% |

**Evaluation notes:**
- Audio accuracy was measured on the ASVspoof 2019 development dataset.
- Video accuracy was measured on a small balanced development sample of 100 videos using a selected threshold.
- Multimodal accuracy was measured on a small balanced development sample.
- These results are experimental and should not be interpreted as independent real-world performance guarantees.

---

## 🎯 Project Objectives

- Develop an AI-powered deepfake detection system.
- Analyze audio and video using deep learning.
- Experiment with multimodal feature fusion.
- Build an interactive media forensics web application.
- Evaluate models using standard classification metrics.

---

## ⚠️ Limitations

DEEPTRACE is an experimental deepfake screening system.

Its predictions are probabilistic and may contain false positives and false negatives. A REAL prediction does not prove that media is authentic, and a FAKE prediction does not prove that it has been manipulated.

---

##  Developer

**ELDHO K W**

Deep Learning | Artificial Intelligence | Python | Media Forensics

