"""Retrieval evaluation metrics (Recall@K, MRR, Median Rank) for Section 1.1.3."""

from __future__ import annotations

import numpy as np


def compute_retrieval_metrics(
    text_embeds: np.ndarray,
    image_embeds: np.ndarray,
    text_to_image_index: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute text-to-image retrieval metrics on L2-normalized embedding matrices.

    Args:
        text_embeds: Shape [N_text, D], L2-normalized.
        image_embeds: Shape [N_img, D], L2-normalized.
        text_to_image_index: Optional ground-truth image index for each text query
            (needed when each image has multiple Turkish captions, e.g. 5 in TasvirEt).
    """
    sim_matrix = text_embeds @ image_embeds.T  # [N_text, N_img]
    n_text = sim_matrix.shape[0]
    gt_indices = (
        np.arange(n_text)
        if text_to_image_index is None
        else np.asarray(text_to_image_index)
    )

    ranks = np.empty(n_text, dtype=np.int32)
    for i in range(n_text):
        sorted_indices = np.argsort(-sim_matrix[i])
        gt_pos = np.where(sorted_indices == gt_indices[i])[0][0]
        ranks[i] = gt_pos + 1  # 1-based rank

    return {
        "R@1": float(np.mean(ranks <= 1) * 100.0),
        "R@5": float(np.mean(ranks <= 5) * 100.0),
        "R@10": float(np.mean(ranks <= 10) * 100.0),
        "MRR": float(np.mean(1.0 / ranks)),
        "MedR": float(np.median(ranks)),
    }
