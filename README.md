# 🧬 Embryo Stage Classification using CNN-LSTM

Study on temporal deep learning for classifying human embryo developmental stages from time-lapse microscopy sequences.

This project explores a hybrid **CNN + LSTM architecture** trained end-to-end to capture both **spatial features** and **temporal progression** of embryo development.

---

## Objective

Classify sequences of embryo images into **14 developmental stages** by learning:

- Spatial morphology (via CNN)  
- Temporal evolution (via LSTM)  

---

## 📁 Notebook / Implementation

- **`embryo_staging_cnn_lstm.ipynb`**  
  End-to-end training pipeline using TensorFlow with sequence modeling  

---

## 📂 Project: Temporal Embryo Development Classification

---

## 🧪 Embryo Stages

- tPB2, tPNa, tPNf  
- t2, t3, t4, t5, t6, t7, t8, t9+  
- tM, tSB, tB  

These stages represent **sequential biological development**, making this a **temporal + ordered classification problem**.

---

## 🧠 Methods

### CNN-LSTM Architecture

- **CNN Encoder (Custom)** — extracts spatial features from each frame  
- **TimeDistributed Layer** — applies CNN independently across frames  
- **Stacked LSTM** — captures temporal dependencies  

---

### Model Flow
Input: Sequence of 5 frames
│
▼
TimeDistributed CNN
│
▼
Feature sequence (5 × 256)
│
▼
LSTM (256 → 128)
│
▼
Dense Layers
│
▼
Softmax (14 classes)

---

## ⚙️ Training Setup

| Hyperparameter | Value |
|---|---|
| Framework | TensorFlow (tf.keras) |
| GPUs | 2 × NVIDIA T4 |
| Precision | Mixed precision (float16) |
| Batch Size | 128 (64 per GPU) |
| Learning Rate | 3e-4 |
| Optimizer | Adam (clipnorm=1.0) |
| Epochs | 40 |

---
## 🔗 Kaggle Notebook

https://www.kaggle.com/code/naumisharanyatirth/embryo-staging-cnn-lstm

---
## 🗂️ Dataset

Human Embryo Dataset — Kaggle  
https://www.kaggle.com/datasets/naumisharanyatirth/human-embryo-dataset  

### Dataset Properties

| Property | Value |
|---|---|
| Total frames | 277,796 |
| Total sequences | 55,283 |
| Sequence length | 5 |
| Image size | 128 × 128 |
| Classes | 14 |

---

## 🔬 Data Processing Strategy

- Interval annotations → frame-level labels  
- Non-overlapping sequences (`step = sequence length`)  
- Majority voting per sequence  
- No frame leakage  
- Sequence integrity preserved  

---

## ⚙️ Data Pipeline

- `tf.data` pipeline  
- `tf.io.read_file` + `tf.image`  
- `num_parallel_calls=AUTOTUNE`  
- `prefetch(AUTOTUNE)`  
- Recovery from truncated images  

---

## 🧪 Evaluation Metrics

- Accuracy  
- Categorical Cross-Entropy Loss  


## 📊 Training Metrics (Epochs 14–20)

| Epoch | Train Accuracy | Train Loss | Val Accuracy | Val Loss |
|------|---------------|-----------|-------------|----------|
| 14 | 0.4889 | 1.5220 | 0.5091 | 1.4301 |
| 15 | 0.5007 | 1.4838 | 0.5194 | 1.3892 |
| 16 | 0.4394 | 1.5543 | 0.5278 | 1.3699 |
| 17 | 0.5184 | 1.4412 | 0.2902 | 2.1460 |
| 18 | **0.5192** | **1.4311** | **0.5725** | **1.2720** |
| 19 | 0.5455 | 1.3520 | 0.5505 | 1.3228 |
| 20 | 0.5256 | 1.4161 | 0.4104 | 1.7081 |

---

## 🔍 Observations

- **Best validation performance at Epoch 18**
- Sudden drop at Epoch 17 → indicates **training instability**
- Post Epoch 18 → signs of **overfitting / fluctuation**
- Training accuracy improves gradually, but validation is **non-smooth**

---

## 🧠 Key Insight

- Model learns temporal structure but struggles with **consistent generalization**
- Indicates need for:
  - Learning rate scheduling  
  - Better regularization  
  - Possibly attention-based temporal modeling  

---
