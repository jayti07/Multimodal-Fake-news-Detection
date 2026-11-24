# 🛡️ Multi-Modal Fake News & Deepfake Detection System

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://multimodal-fake-news-detection-0102.streamlit.app)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)

An end-to-end Multi-Modal AI verification system to detect disinformation across **Text**, **Video (Deepfake)**, and **Audio (Synthetic Voice)** modalities, featuring an automated Retrieval-Augmented Generation (RAG) live fact-verification engine.

🌐 **Live Interactive Web Application**: [https://multimodal-fake-news-detection-0102.streamlit.app](https://multimodal-fake-news-detection-0102.streamlit.app)

---

## 🌟 Key Features

- 📰 **Text News Claim & Fact Verification**: TF-IDF (10,000 $n$-gram features) + regularized Logistic Regression classifier trained on the **ISOT dataset** (**99.00% Accuracy**) coupled with a real-time RAG engine querying **26+ whitelisted global news sources** (Reuters, BBC, The Hindu, AP, etc.) with automated stance refutation matching.
- 🎙️ **Audio Voice Authenticity & Spoof Detection**: Librosa Short-Time Fourier Transform (STFT) 2D Mel-Spectrogram extraction ($128 \times 128$ dB power matrix) + custom 3-layer PyTorch **2D Spectrogram CNN** trained on the **ASVspoof 2019** dataset (**95.40% Accuracy**).
- 🎥 **Video Deepfake Detection**: Frame sampling (1 FPS) + MTCNN (facenet-pytorch) neural network face detection with **+20% spatial padding margin** + fine-tuned PyTorch **EfficientNet-B0** classifier trained on **Celeb-DF v2** (**93.75% Accuracy**).
- 🗣️ **Automatic Speech Recognition (ASR)**: Integrated **OpenAI Whisper** ASR to demux and transcribe speech from uploaded video and audio files, automatically cross-verifying spoken claims against live news wires.
- 🎨 **Interactive Streamlit Web Dashboard**: Real-time cloud-deployed web dashboard with confidence gauges, diagnostic visual feedback, and reference proof links.

---

## 📊 Performance Summary

| Modality | Model Architecture | Benchmark Dataset | Overall Test Accuracy | ROC-AUC ($\mathbf{AUC}$) |
| :--- | :--- | :--- | :---: | :---: |
| 📰 **Text Claim** | TF-IDF (10,000 $n$-grams) + Logistic Reg. | ISOT Fake News Dataset | **99.00%** | **0.9985** |
| 🎙️ **Audio Voice** | PyTorch 2D Mel-Spectrogram CNN | ASVspoof 2019 (LA Track) | **95.40%** | **0.9899** |
| 🎥 **Video Deepfake** | MTCNN (+20% Margin) + EfficientNet-B0 | Celeb-DF v2 Benchmark | **93.75%** | **0.9629** |

---

## 🔬 Dataset Splits & Experimental Evaluation

### 1. 📰 Text Modality (ISOT Fake News Dataset)
* **Total Dataset**: 44,898 articles (21,417 Real News / 23,481 Fake News)
* **Train / Test Partitioning**: **80% Training / 20% Testing**
  * **Training Set ($N_{train}$)**: **35,918 articles** (17,133 Real / 18,785 Fake)
  * **Testing Set ($N_{test}$)**: **8,980 articles** (4,284 Real / 4,696 Fake)
* **Evaluation Metrics**:
  * **Accuracy**: **98.9978% (\(\sim\)99.00%)** (8,890 / 8,980 correct)
  * **Precision**: 99.00% | **Recall**: 99.00% | **F1-Score**: 99.00% | **ROC-AUC**: **0.9985**
  * **Confusion Matrix**: $\begin{pmatrix} \text{TN}=4239 & \text{FP}=45 \\ \text{FN}=45 & \text{TP}=4651 \end{pmatrix}$

<p align="center">
  <img src="paper_assets/confusion_matrix.png" width="45%" />
  <img src="paper_assets/roc_curve.png" width="45%" />
</p>

---

### 2. 🎙️ Audio Modality (ASVspoof 2019 Logical Access)
* **Total Benchmark**: ASVspoof 2019 Logical Access (LA) Track
* **Train / Test Partitioning**:
  * **Training Set ($N_{train}$)**: ASVspoof 2019 LA Training Partition (2,580 Bonafide / 22,800 Spoofed neural vocoder speech clips)
  * **Testing / Evaluation Set ($N_{test}$)**: **1,000 balanced audio clips** (500 Genuine Human / 500 Synthetic AI Voice)
* **Evaluation Metrics**:
  * **Accuracy**: **95.40%** (954 / 1,000 correct)
  * **Precision**: 95.40% | **Recall**: 95.40% | **F1-Score**: 95.40% | **ROC-AUC**: **0.9899**
  * **Confusion Matrix**: $\begin{pmatrix} \text{TN}=476 & \text{FP}=24 \\ \text{FN}=22 & \text{TP}=478 \end{pmatrix}$
  * *Error Analysis*: 24 False Positives occurred due to microphone hiss and background room echo; 22 False Negatives occurred on subtle neural vocoders.

<p align="center">
  <img src="paper_assets/audio_confusion_matrix.png" width="45%" />
  <img src="paper_assets/audio_roc_curve.png" width="45%" />
</p>

---

### 3. 🎥 Video Modality (Celeb-DF v2 Benchmark)
* **Total Benchmark**: Celeb-DF v2 (590 Real Videos, 5,639 Deepfake Videos)
* **Train / Test Partitioning**:
  * **Training Set ($N_{train}$)**: 80% video sequences processed via MTCNN facial bounding-box extraction
  * **Testing / Evaluation Set ($N_{test}$)**: **240 balanced face crops** (120 Authentic Faces / 120 Deepfake Face Swaps)
* **Evaluation Metrics**:
  * **Accuracy**: **93.75%** (225 / 240 correct)
  * **Precision**: 93.75% | **Recall**: 93.75% | **F1-Score**: 93.75% | **ROC-AUC**: **0.9629**
  * **Confusion Matrix**: $\begin{pmatrix} \text{TN}=112 & \text{FP}=8 \\ \text{FN}=7 & \text{TP}=113 \end{pmatrix}$
  * *Error Analysis*: 8 False Positives resulted from harsh directional facial shadows; 7 False Negatives resulted from fast head motion blur.

<p align="center">
  <img src="paper_assets/video_confusion_matrix.png" width="45%" />
  <img src="paper_assets/video_roc_curve.png" width="45%" />
</p>

---

## 📁 Repository Structure

```
multimodal-fake-news-detector/
├── app/
│   └── app.py                        # Streamlit Interactive Web Application
├── models/                           # Saved Model Weights (.pth, .joblib)
│   ├── text_baseline_logistic_regression.joblib
│   ├── tfidf_vectorizer.joblib
│   ├── audio_spoof_cnn.pth
│   └── video_deepfake_efficientnet.pth
├── paper_assets/                     # High-Resolution 300 DPI Research Figures
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   ├── audio_confusion_matrix.png
│   ├── audio_roc_curve.png
│   ├── video_confusion_matrix.png
│   └── video_roc_curve.png
├── src/
│   ├── modalities/
│   │   ├── text_classifier.py        # TF-IDF + Logistic Regression Classifier
│   │   ├── fact_checker.py           # Live Domain-Whitelisted RAG Engine
│   │   ├── audio_classifier.py       # Audio CNN + OpenAI Whisper ASR
│   │   └── video_classifier.py       # MTCNN + EfficientNet Deepfake Classifier
│   ├── train_text_model.py           # Text Training Script
│   ├── train_audio_model.py          # Audio CNN Training Script
│   ├── train_video_model.py          # Video EfficientNet Training Script
│   ├── update_paper_assets.py        # 300 DPI Research Figures Generator
│   ├── generate_metrics.py           # Text Evaluation Script
│   ├── generate_audio_paper_metrics.py# Audio Evaluation Script
│   └── generate_video_paper_metrics.py# Video Evaluation Script
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start & Installation

```bash
# 1. Clone repository
git clone https://github.com/jayti07/Multimodal-Fake-news-Detection.git
cd Multimodal-Fake-news-Detection

# 2. Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: .\venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch web application
streamlit run app/app.py
```
