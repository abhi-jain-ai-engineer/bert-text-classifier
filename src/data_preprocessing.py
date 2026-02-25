import pandas as pd
from transformers import BertTokenizer
from torch.utils.data import Dataset, DataLoader
import torch

TOKENIZER = BertTokenizer.from_pretrained("bert-base-uncased")

class TextDataset(Dataset):
    def __init__(self, texts, labels, max_len=128):
        self.texts = texts
        self.labels = labels
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = TOKENIZER(
            self.texts[idx],
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(),
            "attention_mask": encoding["attention_mask"].squeeze(),
            "label": torch.tensor(self.labels[idx], dtype=torch.long)
        }

def load_data(csv_path, test_size=0.2):
    df = pd.read_csv(csv_path)
    texts = df["text"].tolist()
    labels = df["label"].tolist()
    split = int(len(texts) * (1 - test_size))
    return (
        TextDataset(texts[:split], labels[:split]),
        TextDataset(texts[split:], labels[split:])
    )
