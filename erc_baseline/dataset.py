"""
CPED ERC Dataset — loads text + audio, returns embeddings for training.

Expected audio directory structure:
    audio_root/
        01_000_000.wav
        01_000_001.wav
        ...   (named by Utterance_ID)
"""

import os
import csv
import torch
import numpy as np
from torch.utils.data import Dataset

EMOTION_LABELS = [
    "neutral", "anger", "negative-other", "depress", "relaxed",
    "worried", "positive-other", "happy", "astonished", "sadness",
    "fear", "disgust", "grateful",
]
LABEL2ID = {label: i for i, label in enumerate(EMOTION_LABELS)}
NUM_LABELS = len(EMOTION_LABELS)


def load_csv(csv_path):
    """Return list of dicts from a CPED split CSV."""
    rows = []
    with open(csv_path, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    return rows


class CPEDTextDataset(Dataset):
    """Text-only dataset. Each sample = one utterance + conversation history."""

    def __init__(self, csv_path, tokenizer, max_length=128, history_turns=3):
        self.samples = load_csv(csv_path)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.history_turns = history_turns

        # Group by dialogue to build context
        self._build_index()

    def _build_index(self):
        from collections import defaultdict
        dial_map = defaultdict(list)
        for row in self.samples:
            dial_map[row["Dialogue_ID"]].append(row)

        self.items = []
        for dial_id, utterances in dial_map.items():
            for i, utt in enumerate(utterances):
                history = utterances[max(0, i - self.history_turns): i]
                self.items.append({"current": utt, "history": history})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]
        current = item["current"]
        history = item["history"]

        # Concatenate history + current with [SEP]
        context = " [SEP] ".join(h["Utterance"] for h in history)
        text = (context + " [SEP] " + current["Utterance"]).strip(" [SEP] ")

        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        label = LABEL2ID[current["Emotion"]]

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "label": torch.tensor(label, dtype=torch.long),
            "utterance_id": current["Utterance_ID"],
        }


class CPEDMultimodalDataset(Dataset):
    """Text + Audio dataset. Requires audio files named <Utterance_ID>.wav"""

    def __init__(self, csv_path, tokenizer, audio_root,
                 max_text_length=128, history_turns=3,
                 sample_rate=16000, max_audio_seconds=10):
        self.samples = load_csv(csv_path)
        self.tokenizer = tokenizer
        self.audio_root = audio_root
        self.max_text_length = max_text_length
        self.history_turns = history_turns
        self.sample_rate = sample_rate
        self.max_audio_len = sample_rate * max_audio_seconds

        self._build_index()

    def _build_index(self):
        from collections import defaultdict
        dial_map = defaultdict(list)
        for row in self.samples:
            dial_map[row["Dialogue_ID"]].append(row)

        self.items = []
        for dial_id, utterances in dial_map.items():
            for i, utt in enumerate(utterances):
                audio_path = os.path.join(
                    self.audio_root, f"{utt['Utterance_ID']}.wav"
                )
                # Skip utterances without audio
                if not os.path.exists(audio_path):
                    continue
                history = utterances[max(0, i - self.history_turns): i]
                self.items.append({
                    "current": utt,
                    "history": history,
                    "audio_path": audio_path,
                })

    def _load_audio(self, path):
        import torchaudio
        waveform, sr = torchaudio.load(path)
        if sr != self.sample_rate:
            waveform = torchaudio.functional.resample(waveform, sr, self.sample_rate)
        # Mono
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        waveform = waveform.squeeze(0)
        # Pad or truncate
        if waveform.shape[0] < self.max_audio_len:
            waveform = torch.nn.functional.pad(
                waveform, (0, self.max_audio_len - waveform.shape[0])
            )
        else:
            waveform = waveform[: self.max_audio_len]
        return waveform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]
        current = item["current"]
        history = item["history"]

        # Text encoding
        context = " [SEP] ".join(h["Utterance"] for h in history)
        text = (context + " [SEP] " + current["Utterance"]).strip(" [SEP] ")
        encoding = self.tokenizer(
            text,
            max_length=self.max_text_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        # Audio
        waveform = self._load_audio(item["audio_path"])

        label = LABEL2ID[current["Emotion"]]

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "waveform": waveform,
            "label": torch.tensor(label, dtype=torch.long),
            "utterance_id": current["Utterance_ID"],
        }
