"""
Train ERC classifier on CPED.

Usage (text only):
    python train.py --mode text

Usage (multimodal):
    python train.py --mode multimodal --audio_root /path/to/audio
"""

import os
import argparse
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from sklearn.metrics import classification_report, f1_score

from dataset import CPEDTextDataset, CPEDMultimodalDataset, EMOTION_LABELS
from model import TextERC, MultimodalERC

DATA_DIR = os.path.join(os.path.dirname(__file__), "../data/CPED")


def get_class_weights(dataset):
    """Compute inverse-frequency weights to handle class imbalance."""
    from collections import Counter
    counts = Counter(item["current"]["Emotion"] for item in dataset.items)
    total = sum(counts.values())
    weights = [total / (len(EMOTION_LABELS) * counts[label]) for label in EMOTION_LABELS]
    return torch.tensor(weights, dtype=torch.float)


def evaluate(model, loader, device, mode):
    model.eval()
    all_preds, all_labels = [], []
    total_loss = 0
    with torch.no_grad():
        for batch in loader:
            labels = batch["label"].to(device)
            if mode == "text":
                loss, logits = model(
                    batch["input_ids"].to(device),
                    batch["attention_mask"].to(device),
                    labels=labels,
                )
            else:
                loss, logits = model(
                    batch["input_ids"].to(device),
                    batch["attention_mask"].to(device),
                    batch["waveform"].to(device),
                    labels=labels,
                )
            total_loss += loss.item()
            preds = logits.argmax(dim=-1).cpu().tolist()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().tolist())

    wf1 = f1_score(all_labels, all_preds, average="weighted")
    avg_loss = total_loss / len(loader)
    return avg_loss, wf1, all_preds, all_labels


def train(args):
    device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.text_model)

    DatasetClass = CPEDTextDataset if args.mode == "text" else CPEDMultimodalDataset

    def make_dataset(split):
        csv_path = os.path.join(DATA_DIR, f"{split}_split.csv")
        if args.mode == "text":
            return DatasetClass(csv_path, tokenizer,
                                max_length=args.max_length,
                                history_turns=args.history_turns)
        return DatasetClass(csv_path, tokenizer, args.audio_root,
                            max_text_length=args.max_length,
                            history_turns=args.history_turns)

    train_set = make_dataset("train")
    valid_set = make_dataset("valid")

    train_loader = DataLoader(train_set, batch_size=args.batch_size,
                              shuffle=True, num_workers=4)
    valid_loader = DataLoader(valid_set, batch_size=args.batch_size,
                              shuffle=False, num_workers=4)

    ModelClass = TextERC if args.mode == "text" else MultimodalERC
    model_kwargs = {"text_model_name": args.text_model}
    if args.mode == "multimodal":
        model_kwargs["audio_model_name"] = args.audio_model
    model = ModelClass(**model_kwargs).to(device)

    # Weighted loss for imbalanced classes
    weights = get_class_weights(train_set).to(device)
    criterion = torch.nn.CrossEntropyLoss(weight=weights)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=total_steps // 10, num_training_steps=total_steps
    )

    best_wf1 = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0
        for step, batch in enumerate(train_loader):
            labels = batch["label"].to(device)
            if args.mode == "text":
                loss, logits = model(
                    batch["input_ids"].to(device),
                    batch["attention_mask"].to(device),
                    labels=labels,
                )
            else:
                loss, logits = model(
                    batch["input_ids"].to(device),
                    batch["attention_mask"].to(device),
                    batch["waveform"].to(device),
                    labels=labels,
                )
            # Override loss with weighted criterion
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            total_loss += loss.item()

            if (step + 1) % 100 == 0:
                print(f"  Epoch {epoch} step {step+1}/{len(train_loader)} "
                      f"loss={total_loss/(step+1):.4f}")

        val_loss, wf1, preds, labels_list = evaluate(model, valid_loader, device, args.mode)
        print(f"\nEpoch {epoch} | val_loss={val_loss:.4f} | weighted_F1={wf1:.4f}")

        if wf1 > best_wf1:
            best_wf1 = wf1
            os.makedirs(args.output_dir, exist_ok=True)
            torch.save(model.state_dict(), f"{args.output_dir}/best_model.pt")
            print(f"  -> Saved best model (wF1={wf1:.4f})")

    print(f"\nBest weighted F1: {best_wf1:.4f}")

    # Final evaluation on test set
    print("\n=== Test set evaluation ===")
    test_set = make_dataset("test")
    test_loader = DataLoader(test_set, batch_size=args.batch_size,
                             shuffle=False, num_workers=4)
    model.load_state_dict(torch.load(f"{args.output_dir}/best_model.pt"))
    _, _, preds, labels_list = evaluate(model, test_loader, device, args.mode)
    print(classification_report(labels_list, preds, target_names=EMOTION_LABELS, digits=4))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["text", "multimodal"], default="text")
    p.add_argument("--text_model", default="hfl/chinese-roberta-wwm-ext")
    p.add_argument("--audio_model", default="facebook/wav2vec2-base")
    p.add_argument("--audio_root", default=None)
    p.add_argument("--max_length", type=int, default=128)
    p.add_argument("--history_turns", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--output_dir", default="checkpoints")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print(f"Device: {args.device} | Mode: {args.mode}")
    train(args)
