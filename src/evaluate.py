import torch
from torch.utils.data import DataLoader
from src.model import BertClassifier
from src.data_preprocessing import load_data
from sklearn.metrics import classification_report
import argparse

def evaluate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, val_ds = load_data(args.data_path)
    val_loader = DataLoader(val_ds, batch_size=16)

    model = BertClassifier(num_classes=args.num_classes).to(device)
    model.load_state_dict(torch.load("models/bert_classifier.pt", map_location=device))
    model.eval()

    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].tolist()
            outputs = model(input_ids, attention_mask)
            preds = torch.argmax(outputs, dim=1).cpu().tolist()
            all_preds.extend(preds)
            all_labels.extend(labels)

    print(classification_report(all_labels, all_preds))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", default="data/sample_data.csv")
    parser.add_argument("--num_classes", type=int, default=2)
    args = parser.parse_args()
    evaluate(args)
