# 🕵️ Fake Account Detection on Twitter using Heterogeneous Graph Neural Networks

> Detecting Sybil (fake) accounts on social media using graph-based deep learning — based on the **SybilFlyover** research paper.

---

## 📌 Project Overview

Fake accounts (Sybils) on social media platforms spread misinformation, manipulate trends, and commit fraud. This project implements a **complete Sybil detection system** that models Twitter's social network as a **heterogeneous graph** and uses deep learning to classify accounts as genuine or fake.

The system benchmarks **6 different detection models** — from deep graph neural networks to classical random walk approaches — and compares their performance.

---

## 🛠️ Tech Stack

| Category | Tools / Libraries |
|---|---|
| Language | Python |
| Deep Learning | PyTorch, PyTorch Geometric |
| Graph Models | HGT (Heterogeneous Graph Transformer), GCN |
| Classical Models | SybilRank, SmartWalk, SybilSCAR, Random Forest |
| Text Encoding | Sentence Transformers (all-MiniLM-L6-v2) |
| Graph Analysis | NetworkX |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Environment | Google Colab |

---

## 🎯 Key Features

- **Heterogeneous Graph Modeling** — Models Twitter users, tweets, and their relationships (follow/friend) as a multi-type graph
- **SybilFlyover (HGT)** — Implements the Heterogeneous Graph Transformer for node classification
- **6 Model Benchmark** — Compares SybilFlyover, GCN, SybilRank, SmartWalk, SybilSCAR, and Random Forest
- **Tweet-based Feature Extraction** — Encodes tweet text using Sentence Transformers for rich user representations
- **Complete Evaluation** — Precision, Recall, F1-Score, AUC, ROC curves, and Confusion Matrices for all models

---

## 🧠 Models Implemented

| Model | Type | Approach |
|---|---|---|
| **SybilFlyover (HGT)** | Graph Neural Network | Heterogeneous Graph Transformer — learns from multi-type node/edge relationships |
| **GCN** | Graph Neural Network | Graph Convolutional Network on homogeneous graph |
| **SybilRank** | Random Walk | Propagates trust scores from known genuine users |
| **SmartWalk** | Adaptive Random Walk | Degree-aware random walk from benign seed nodes |
| **SybilSCAR** | Label Propagation | Iteratively propagates Sybil labels through the graph |
| **Random Forest** | Feature-based ML | Classifies users based on profile/tweet features only (no graph) |

---

## 📊 Dataset

- **Source:** Twitter Social Honeypot / Cresci Dataset (CSV format)
- **Node Types:** Users, Tweets
- **Edge Types:** Follow relationships, Friend relationships, Tweet authorship
- **Labels:**
  - `Human` (genuine): E13, TFP
  - `Sybil` (fake): INT, FSF, TWT

---

## 🔍 How It Works

```
Twitter Data (Users + Tweets + Relationships)
            ↓
  Build Heterogeneous Graph
  (User nodes → Tweet nodes → Follow/Friend edges)
            ↓
  Encode Features
  (Tweet text → Sentence Transformers)
  (Profile stats → Numeric Encoding)
            ↓
  Train All 6 Models
            ↓
  Evaluate: Precision, Recall, F1, AUC
            ↓
  Output: Comparison Table + ROC Curves + Confusion Matrices
```

---

## 📈 Outputs Generated

- `model_comparison_results.csv` — Performance table for all 6 models
- `roc_curves.png` — ROC curves comparing all models
- `confusion_matrices.png` — Confusion matrix for each model
- `performance_comparison.png` — Bar chart comparing Accuracy, F1, AUC across models

---

## 💡 What I Learned

- How to model real-world social networks as **heterogeneous graphs** with multiple node and edge types
- How **Graph Neural Networks (GCN, HGT)** learn structural patterns that purely feature-based models miss
- How **random walk algorithms** (SybilRank, SmartWalk) propagate trust through a network
- How to benchmark multiple ML models systematically and visualize comparative results
- How to encode unstructured text (tweets) into numerical features using Sentence Transformers

---

## 🚀 How to Run

1. Open the notebook in **Google Colab**

2. Mount your Google Drive
```python
from google.colab import drive
drive.mount('/content/drive')
```

3. Install dependencies
```bash
pip install torch torchvision torchaudio
pip install torch-geometric
pip install sentence-transformers
pip install networkx scikit-learn matplotlib seaborn pandas numpy tqdm
```

4. Place your dataset CSV files in the correct path and run all cells

---

## 📁 Project Structure

```
fake-account-detection/
│
├── twitter_fakeacc_detection.ipynb   # Main notebook (all models + evaluation)
├── README.md                          # Project documentation
└── data/
    ├── users_*.csv                    # User node features
    └── edges_*.csv                    # Follow/friend edge files
```

---

## 📄 Research Reference

> Based on: **"SybilFlyover: Heterogeneous graph-based fake account detection"**
> This project implements and benchmarks the SybilFlyover approach alongside classical Sybil detection baselines.

---

## 👤 Author

**Sam Joshua S**
- 📧 samj59703@gmail.com
- 🔗 [GitHub](https://github.com/samjoshua-s)
- 🎓 B.Tech Computer Science & Business Systems | SASTRA Deemed University

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
