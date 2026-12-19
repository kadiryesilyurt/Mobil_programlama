"""Lightweight Turkish Student Text Encoder aligned to MobileCLIP2-S0 space."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel


class TurkishTextStudent(nn.Module):
    """Turkish Transformer backbone + masked mean pooling + MLP projection -> 512-d unit vector."""

    def __init__(
        self,
        backbone_name: str = "ytu-ce-cosmos/turkish-small-bert-uncased",
        embed_dim: int = 512,
        projection_hidden_dim: int = 512,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.config = AutoConfig.from_pretrained(backbone_name)
        self.encoder = AutoModel.from_pretrained(backbone_name)
        hidden_size = self.config.hidden_size

        self.projection = nn.Sequential(
            nn.Linear(hidden_size, projection_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(projection_hidden_dim, embed_dim),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        token_embeddings = outputs.last_hidden_state

        mask = attention_mask.unsqueeze(-1).type_as(token_embeddings)
        summed = (token_embeddings * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-6)
        pooled = summed / counts

        projected = self.projection(pooled)
        return F.normalize(projected, p=2, dim=-1)
