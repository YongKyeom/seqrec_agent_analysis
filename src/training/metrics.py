"""full-ranking 평가 metric(Hit@K, NDCG@K, MRR@K)을 텐서 단위로 계산한다.

배치 logits와 정답 인덱스를 받아 여러 K에 대한 ranking metric을 산출한다.
학습 루프와 checkpoint 재평가가 같은 계산을 공유하도록 분리했다.
"""

from __future__ import annotations

import torch
from torch import Tensor


def hit_at_k(logits: Tensor, targets: Tensor, k: int) -> Tensor:
    """Hit@K를 계산한다.

    Args:
        logits: 각 샘플의 아이템 점수. `(batch, num_candidates)`.
        targets: 정답 아이템 인덱스. `(batch,)`.
        k: 상위 K.

    Returns:
        Tensor: Hit@K 스칼라 텐서.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    k = min(k, logits.size(1))
    topk = torch.topk(logits, k=k, dim=1).indices
    hits = (topk == targets.unsqueeze(1)).any(dim=1).float()
    return hits.mean()


def ndcg_at_k(logits: Tensor, targets: Tensor, k: int) -> Tensor:
    """NDCG@K를 계산한다.

    Args:
        logits: 각 샘플의 아이템 점수. `(batch, num_candidates)`.
        targets: 정답 아이템 인덱스. `(batch,)`.
        k: 상위 K.

    Returns:
        Tensor: NDCG@K 스칼라 텐서.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    k = min(k, logits.size(1))
    topk = torch.topk(logits, k=k, dim=1).indices
    match = topk == targets.unsqueeze(1)
    ranks = torch.nonzero(match, as_tuple=False)
    if ranks.numel() == 0:
        return torch.tensor(0.0, device=logits.device)

    gains = torch.zeros(logits.size(0), device=logits.device)
    for batch_idx, rank_pos in ranks:
        gains[batch_idx] = 1.0 / torch.log2(rank_pos.float() + 2.0)
    return gains.mean()


def mrr_at_k(logits: Tensor, targets: Tensor, k: int) -> Tensor:
    """MRR@K를 계산한다.

    Args:
        logits: 각 샘플의 아이템 점수. `(batch, num_candidates)`.
        targets: 정답 아이템 인덱스. `(batch,)`.
        k: 상위 K.

    Returns:
        Tensor: MRR@K 스칼라 텐서.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    k = min(k, logits.size(1))
    topk = torch.topk(logits, k=k, dim=1).indices
    match = topk == targets.unsqueeze(1)
    ranks = torch.nonzero(match, as_tuple=False)
    if ranks.numel() == 0:
        return torch.tensor(0.0, device=logits.device)

    reciprocal = torch.zeros(logits.size(0), device=logits.device)
    for batch_idx, rank_pos in ranks:
        reciprocal[batch_idx] = 1.0 / (rank_pos.float() + 1.0)
    return reciprocal.mean()


def evaluate_ranking(logits: Tensor, targets: Tensor, ks: list[int]) -> dict[str, float]:
    """여러 K에 대한 Hit/NDCG/MRR을 계산한다.

    Args:
        logits: 아이템 점수. `(batch, num_candidates)`.
        targets: 정답 인덱스. `(batch,)`.
        ks: 평가할 K 목록.

    Returns:
        dict[str, float]: `hit@K`, `ndcg@K`, `mrr@K` 결과.

    Raises:
        없음.

    Side Effects:
        없음.
    """
    results: dict[str, float] = {}
    for k in ks:
        results[f"hit@{k}"] = hit_at_k(logits, targets, k).item()
        results[f"ndcg@{k}"] = ndcg_at_k(logits, targets, k).item()
        results[f"mrr@{k}"] = mrr_at_k(logits, targets, k).item()
    return results
