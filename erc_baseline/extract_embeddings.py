"""
Extract and save text/audio embeddings to disk.

Usage (text only):
    python extract_embeddings.py --mode text --split train

Usage (multimodal):
    python extract_embeddings.py --mode multimodal --split train --audio_root /path/to/audio

Output: embeddings/<split>_text.pt  and/or  embeddings/<split>_audio.pt
        embeddings/<split>_labels.pt
        embeddings/<split>_ids.json
"""

import os
import json
import argparse
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from dataset import CPEDTextDataset, CPEDMultimodalDataset, LABEL2ID
from model import TextERC, MultimodalERC

DATA_DIR = os.path.join(os.path.dirname(__file__), "../data/CPED")
OUT_DIR = os.path.join(os.path.dirname(__file__), "embeddings")


def extract_text(args):
    tokenizer = AutoTokenizer.from_pretrained(args.text_model)
    csv_path = os.path.join(DATA_DIR, f"{args.split}_split.csv")
    dataset = CPEDTextDataset(csv_path, tokenizer,
                               max_length=args.max_length,
                               history_turns=args.history_turns)
    loader = DataLoader(dataset, batch_size=args.batch_size,
                        shuffle=False, num_workers=4)

    model = TextERC(text_model_name=args.text_model).to(args.device)
    model.eval()

    all_emb, all_labels, all_ids = [], [], []
    for batch in loader:
        input_ids = batch["input_ids"].to(args.device)
        attention_mask = batch["attention_mask"].to(args.device)
        emb = model.get_embedding(input_ids, attention_mask)
        all_emb.append(emb.cpu())
        all_labels.extend(batch["label"].tolist())
        all_ids.extend(batch["utterance_id"])

    os.makedirs(OUT_DIR, exist_ok=True)
    torch.save(torch.cat(all_emb), f"{OUT_DIR}/{args.split}_text.pt")
    torch.save(torch.tensor(all_labels), f"{OUT_DIR}/{args.split}_labels.pt")
    with open(f"{OUT_DIR}/{args.split}_ids.json", "w") as f:
        json.dump(all_ids, f, ensure_ascii=False, indent=2)
    print(f"Saved text embeddings: {OUT_DIR}/{args.split}_text.pt  shape={torch.cat(all_emb).shape}")


def extract_multimodal(args):
    tokenizer = AutoTokenizer.from_pretrained(args.text_model)
    csv_path = os.path.join(DATA_DIR, f"{args.split}_split.csv")
    dataset = CPEDMultimodalDataset(
        csv_path, tokenizer, args.audio_root,
        max_text_length=args.max_length,
        history_turns=args.history_turns,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size,
                        shuffle=False, num_workers=2)

    model = MultimodalERC(
        text_model_name=args.text_model,
        audio_model_name=args.audio_model,
    ).to(args.device)
    model.eval()

    all_text_emb, all_audio_emb, all_labels, all_ids = [], [], [], []
    for batch in loader:
        input_ids = batch["input_ids"].to(args.device)
        attention_mask = batch["attention_mask"].to(args.device)
        waveform = batch["waveform"].to(args.device)
        text_emb, audio_emb = model.get_embeddings(input_ids, attention_mask, waveform)
        all_text_emb.append(text_emb.cpu())
        all_audio_emb.append(audio_emb.cpu())
        all_labels.extend(batch["label"].tolist())
        all_ids.extend(batch["utterance_id"])

    os.makedirs(OUT_DIR, exist_ok=True)
    torch.save(torch.cat(all_text_emb),  f"{OUT_DIR}/{args.split}_text.pt")
    torch.save(torch.cat(all_audio_emb), f"{OUT_DIR}/{args.split}_audio.pt")
    torch.save(torch.tensor(all_labels), f"{OUT_DIR}/{args.split}_labels.pt")
    with open(f"{OUT_DIR}/{args.split}_ids.json", "w") as f:
        json.dump(all_ids, f, ensure_ascii=False, indent=2)
    print(f"Saved text  embeddings: {OUT_DIR}/{args.split}_text.pt")
    print(f"Saved audio embeddings: {OUT_DIR}/{args.split}_audio.pt")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["text", "multimodal"], default="text")
    p.add_argument("--split", choices=["train", "valid", "test"], default="train")
    p.add_argument("--text_model", default="hfl/chinese-roberta-wwm-ext")
    p.add_argument("--audio_model", default="facebook/wav2vec2-base")
    p.add_argument("--audio_root", default=None,
                   help="Directory with .wav files named <Utterance_ID>.wav")
    p.add_argument("--max_length", type=int, default=128)
    p.add_argument("--history_turns", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print(f"Device: {args.device} | Mode: {args.mode} | Split: {args.split}")
    if args.mode == "text":
        extract_text(args)
    else:
        assert args.audio_root, "--audio_root is required for multimodal mode"
        extract_multimodal(args)
