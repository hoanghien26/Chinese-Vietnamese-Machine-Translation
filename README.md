<img width="1536" height="1024" alt="image" src="https://github.com/user-attachments/assets/2b3ce6e6-b745-4bf0-8306-694bdedbc89a" /># 🚀 Chinese-Vietnamese Neural Machine Translation

### Transformer v15 | Research-Oriented Low-Resource NMT System

A research-driven Neural Machine Translation (NMT) system for Chinese → Vietnamese translation, developed as a Graduation Thesis in Computer Science at Hanoi University of Industry.

This project investigates the effectiveness of modern Transformer architectural improvements under low-resource conditions, with emphasis on translation quality, computational efficiency, and real-world deployment feasibility.

---

# 🎯 Research Objectives

The project focuses on two primary research directions:

## 1️⃣ Controlled Architecture Evaluation

Perform systematic ablation studies to evaluate how modern architectural improvements affect translation performance compared to:

* Seq2Seq + Bi-LSTM
* Vanilla Transformer

The study investigates:

* Translation quality improvement
* Convergence behavior
* GPU memory consumption
* Inference latency
* Throughput efficiency
* Generalization capability under limited data

---

## 2️⃣ Transformer Optimization Under Resource Constraints

Design and optimize a production-oriented Transformer architecture capable of:

* High translation quality
* Strong overfitting resistance
* Efficient GPU utilization
* Scalable API deployment

while operating under constrained computational environments such as Google Colab T4/L4 GPUs.

---

# 🧠 Problem Motivation

Although modern LLM architectures introduce techniques such as:

* RoPE
* RMSNorm
* SwiGLU
* GQA

their effectiveness on medium-scale Transformer architectures for low-resource Chinese-Vietnamese translation remains insufficiently explored.

Additionally, most state-of-the-art NMT systems require expensive multi-GPU infrastructures, making them difficult to reproduce in academic or resource-limited environments.

This project aims to bridge that gap by evaluating modern Transformer optimizations in practical low-resource settings. 

---

# 🌏 Challenges of Chinese-Vietnamese Translation

Chinese-Vietnamese translation presents several linguistic challenges:

* Long-range dependency handling
* Word order differences in noun phrases
* Subject omission (pro-drop)
* Multi-meaning Chinese expressions
* Chinese idioms and semantic ambiguity
* Non one-to-one Han-Viet vocabulary mapping

These characteristics make low-resource NMT particularly difficult. 

---

# 🏗️ Transformer v15 Architecture

The final architecture integrates multiple modern Transformer improvements:

| Component                   | Purpose                                     |
| --------------------------- | ------------------------------------------- |
| RMSNorm + Pre-Norm          | Stabilize deep Transformer training         |
| RoPE                        | Improve long-range positional understanding |
| SwiGLU FFN                  | Enhance nonlinear representation capability |
| Weight Tying                | Reduce memory usage                         |
| R-Drop                      | Improve regularization                      |
| BPE Dropout                 | Increase tokenization robustness            |
| MRT (Minimum Risk Training) | Optimize sentence-level translation quality |

---

# 🔬 Research Comparison (Ablation Study)

The project performs controlled experiments comparing:

| Architecture        | BLEU (Test) |
| ------------------- | ----------- |
| Seq2Seq + Bi-LSTM   | 22.50       |
| Vanilla Transformer | 28.24       |
| Transformer v15     | 40.19       |

The experiments demonstrate that modern architectural improvements significantly outperform traditional sequential architectures under low-resource settings. 

---

# 📊 Final Experimental Results

| Metric            | Value           |
| ----------------- | --------------- |
| BLEU (Validation) | ~37.79          |
| BLEU (Test)       | 40.19           |
| chrF++            | 51.99           |
| Model Size        | ~48M Parameters |

The system achieves strong translation quality while maintaining practical deployment efficiency. 

---

# ⚡ Engineering Highlights

## 🚀 High-Concurrency FastAPI Backend

The inference pipeline is deployed using FastAPI with asynchronous processing support for scalable AI integration.

## 📉 Resource-Constrained Optimization

The entire training and evaluation pipeline was designed for environments with limited VRAM (~15GB GPU memory).

## 📈 Inference Benchmarking

The project evaluates:

* Latency
* Throughput
* VRAM consumption
* Model size
* Training efficiency

to analyze real-world deployment feasibility.

---

# 🛠 Tech Stack

## Core Technologies

* Python
* PyTorch
* FastAPI
* SentencePiece
* NumPy
* Pandas

## NLP & Deep Learning

* Transformer
* Self-Attention
* Beam Search
* Byte Pair Encoding (BPE)
* RoPE
* RMSNorm
* SwiGLU
* MRT

---

# 📂 Project Structure demo app

```plaintext id="n8l0dk"
├── frontend/             # Web demo interface
├── model/
│   └── model.py          # Transformer architecture implementation
├── inference.py          # Beam Search & decoding logic
├── main.py               # FastAPI backend server
├── run_on_colab.ipynb    # Google Colab setup notebook
└── requirements.txt      # Project dependencies
```
---
#🎁 demo app
<img width="1334" height="588" alt="image" src="https://github.com/user-attachments/assets/b01c476b-879d-4191-aa0c-d94fff89dee9" />
<img width="1360" height="533" alt="image" src="https://github.com/user-attachments/assets/5ea49527-8f2a-4939-83ab-4fbe4853ce23" />
<img width="779" height="564" alt="image" src="https://github.com/user-attachments/assets/5e83bc75-1bce-4104-a7e2-e52b2a9f7023" />
<img width="808" height="555" alt="image" src="https://github.com/user-attachments/assets/9d50d511-3a72-4ddd-b4f0-317f17bd0ec0" />

---

# ⚙️ Installation

## 1️⃣ Install Dependencies

```bash id="f8j9pw"
pip install -r requirements.txt
```

---

## 2️⃣ Configure Checkpoints

Place the following files into the appropriate directory:

```plaintext id="sjd72k"
ckpt_v15.pt
spm_zh.model
spm_vi.model
```

---

# 🚀 Run Application

## Local Backend

```bash id="w91la8"
python main.py
```

Swagger UI:

```plaintext id="c8s1qe"
http://localhost:8000/docs
```

---

## Google Colab

Run:

```plaintext id="7la0dc"
run_on_colab.ipynb
```

---

# 📈 Research Scope & Limitations

The project focuses on:

* Low-resource conversational Chinese-Vietnamese translation
* Sentences below ~30 tokens
* Medium-scale Transformer architectures
* GPU-constrained environments

The system is not designed for:

* Legal document translation
* Financial domain translation
* Large-scale industrial multilingual systems

These constraints are intentionally chosen to ensure fair controlled experimentation. 

---

# 🔮 Future Improvements

Potential future directions include:

* Quantization & inference acceleration
* Distributed multi-GPU training
* GQA integration
* Transformer pruning & distillation
* Larger bilingual datasets
* Streaming inference systems

---

# 👨‍💻 Author

Hoang Xuan Hien
Computer Science Student 

GitHub:
https://github.com/hoanghien26

---

# 📚 Academic Context

Graduation Thesis
Faculty of Information Technology
Hanoi University of Industry
2026
