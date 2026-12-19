"""Hybrid distillation loss combining MSE, Cosine alignment, and Symmetric InfoNCE."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossModalDistillationLoss(nn.Module):
    """Aligns Turkish student text embeddings to frozen MobileCLIP2-S0 text & image spaces."""

    def __init__(
        self,
        w_mse: float = 1.0,
        w_cosine: float = 1.0,
        w_infonce: float = 0.5,
        temperature: float = 0.07,
    ) -> None:
        super().__init__()
        self.w_mse = w_mse
        self.w_cosine = w_cosine
        self.w_infonce = w_infonce
        self.temperature = temperature

    def forward(
        self,
        z_tr: torch.Tensor,
        z_en_teacher: torch.Tensor | None = None,
        z_img_teacher: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        total = torch.zeros((), device=z_tr.device, dtype=z_tr.dtype)
        losses: dict[str, torch.Tensor] = {}

        if z_en_teacher is not None:
            mse = F.mse_loss(z_tr, z_en_teacher)
            cos = (1.0 - (z_tr * z_en_teacher).sum(dim=-1)).mean()
            losses["mse"] = mse
            losses["cosine"] = cos
            total = total + self.w_mse * mse + self.w_cosine * cos

        if z_img_teacher is not None:
            logits = (z_tr @ z_img_teacher.T) / self.temperature
            labels = torch.arange(logits.size(0), device=logits.device)
            loss_t2i = F.cross_entropy(logits, labels)
            loss_i2t = F.cross_entropy(logits.T, labels)
            infonce = 0.5 * (loss_t2i + loss_i2t)
            losses["infonce"] = infonce
            total = total + self.w_infonce * infonce

        losses["total"] = total
        return losses
