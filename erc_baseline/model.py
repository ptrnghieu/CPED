"""
ERC Models:
  - TextERC: RoBERTa-based text-only classifier
  - MultimodalERC: RoBERTa + Wav2Vec2 fusion classifier
"""

import torch
import torch.nn as nn
from transformers import AutoModel, Wav2Vec2Model

from dataset import NUM_LABELS


class TextERC(nn.Module):
    def __init__(self, text_model_name="hfl/chinese-roberta-wwm-ext", dropout=0.1):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(text_model_name)
        hidden = self.encoder.config.hidden_size  # 768
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden, NUM_LABELS),
        )

    def forward(self, input_ids, attention_mask, labels=None):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = out.last_hidden_state[:, 0]  # [CLS] token
        logits = self.classifier(pooled)

        loss = None
        if labels is not None:
            loss = nn.CrossEntropyLoss()(logits, labels)
        return loss, logits

    def get_embedding(self, input_ids, attention_mask):
        """Return [CLS] embedding without classification head."""
        with torch.no_grad():
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return out.last_hidden_state[:, 0]


class MultimodalERC(nn.Module):
    """
    Fusion of RoBERTa (text) + Wav2Vec2 (audio) via concatenation + MLP.
    """

    def __init__(
        self,
        text_model_name="hfl/chinese-roberta-wwm-ext",
        audio_model_name="facebook/wav2vec2-base",
        fusion_dim=512,
        dropout=0.1,
    ):
        super().__init__()
        self.text_encoder = AutoModel.from_pretrained(text_model_name)
        self.audio_encoder = Wav2Vec2Model.from_pretrained(audio_model_name)

        text_dim = self.text_encoder.config.hidden_size    # 768
        audio_dim = self.audio_encoder.config.hidden_size  # 768

        # Mean-pool audio frames -> fixed-size vector
        self.audio_pool = nn.AdaptiveAvgPool1d(1)

        self.fusion = nn.Sequential(
            nn.Linear(text_dim + audio_dim, fusion_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, NUM_LABELS),
        )

    def forward(self, input_ids, attention_mask, waveform, labels=None):
        # Text: [CLS] embedding
        text_out = self.text_encoder(
            input_ids=input_ids, attention_mask=attention_mask
        )
        text_emb = text_out.last_hidden_state[:, 0]  # (B, 768)

        # Audio: mean-pool over time frames
        audio_out = self.audio_encoder(waveform).last_hidden_state  # (B, T, 768)
        audio_emb = self.audio_pool(audio_out.transpose(1, 2)).squeeze(-1)  # (B, 768)

        fused = torch.cat([text_emb, audio_emb], dim=-1)  # (B, 1536)
        logits = self.fusion(fused)

        loss = None
        if labels is not None:
            loss = nn.CrossEntropyLoss()(logits, labels)
        return loss, logits

    def get_embeddings(self, input_ids, attention_mask, waveform):
        """Return (text_emb, audio_emb) without classification."""
        with torch.no_grad():
            text_out = self.text_encoder(
                input_ids=input_ids, attention_mask=attention_mask
            )
            text_emb = text_out.last_hidden_state[:, 0]
            audio_out = self.audio_encoder(waveform).last_hidden_state
            audio_emb = self.audio_pool(audio_out.transpose(1, 2)).squeeze(-1)
        return text_emb, audio_emb
