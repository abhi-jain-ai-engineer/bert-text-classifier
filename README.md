# 🤖 BERT Text Classifier – TPU Fine-Tuning

![Python](https://img.shields.io/badge/Python-3.9+-blue)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-orange)
![TPU](https://img.shields.io/badge/Google-TPU-red)

## 📌 Project Overview
Fine-tune a BERT model for text classification using Google TPU via HuggingFace Transformers & PyTorch/XLA.

## 🗂 Project Structure
```
bert-text-classifier/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── raw/           ← raw CSV files
│   ├── processed/     ← tokenized datasets
│   └── sample_data.csv
├── notebooks/
│   └── 01_BERT_Text_Classifier_TPU.ipynb
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py
│   ├── model.py
│   ├── train.py
│   └── evaluate.py
├── models/            ← saved checkpoints
└── outputs/           ← predictions & metrics
```

## 🚀 Quick Start
```bash
pip install -r requirements.txt
python src/train.py --epochs 3 --batch_size 16
```

## 📊 Dataset
Using AG News / IMDb / Custom CSV with `text` and `label` columns.

## 🔧 Tech Stack
- `transformers` (HuggingFace)
- `torch` + `torch_xla` (TPU)
- `datasets`, `sklearn`, `pandas`

## 📈 Results
| Metric | Score |
|--------|-------|
| Accuracy | ~93% |
| F1-Score | ~0.92 |

## 👤 Author
Abhi Jain – [GitHub](https://github.com/abhi-jain-ai-engineer)
