"""Training losses: masked policy cross-entropy + WDL cross-entropy (SPEC.md §1, §4)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

ILLEGAL_LOGIT = -1e9


def masked_logits(logits: torch.Tensor, legal_mask: torch.Tensor) -> torch.Tensor:
    """Set illegal-move logits to -1e9 before softmax (SPEC.md §1)."""
    return logits.masked_fill(~legal_mask, ILLEGAL_LOGIT)


def policy_loss(
    logits: torch.Tensor, target: torch.Tensor, legal_mask: torch.Tensor,
    weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Soft-target cross-entropy over legal moves, averaged over the batch.

    Illegal moves carry target 0, so their -1e9 log-probs contribute nothing.
    Optional per-row weights scale each term; the mean stays over batch rows.
    """
    log_probs = F.log_softmax(masked_logits(logits, legal_mask), dim=-1)
    per_row = -(target * log_probs).sum(dim=-1)
    return per_row.mean() if weight is None else (per_row * weight).mean()


def soft_q(q: torch.Tensor) -> torch.Tensor:
    """`[Loss, Draw, Win]` distribution for a scalar value in [-1, 1]."""
    return torch.stack(((-q).clamp(0, 1), 1 - q.abs(), q.clamp(0, 1)), dim=-1)


def wdl_loss(
    logits: torch.Tensor, labels: torch.Tensor,
    q_value: torch.Tensor | None = None, q_ratio: float = 0.0,
    *, target: torch.Tensor | None = None, weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Blend outcome labels with search Q in `[Loss, Draw, Win]` order.

    `target` replaces the one-hot outcome (e.g. a lambda-return distribution)
    before the Q blend. `weight` scales each row; the mean stays over rows.
    """
    if not 0.0 <= q_ratio <= 1.0:
        raise ValueError("q_ratio must be in [0, 1]")
    if target is not None or weight is not None:
        base = (F.one_hot(labels, 3).to(logits.dtype) if target is None
                else target.to(device=logits.device, dtype=logits.dtype))
        if q_ratio and q_value is not None:
            q = q_value.to(device=logits.device, dtype=logits.dtype).clamp(-1.0, 1.0)
            base = (1 - q_ratio) * base + q_ratio * soft_q(q)
        per_row = -(base * F.log_softmax(logits, dim=-1)).sum(dim=-1)
        return per_row.mean() if weight is None else (per_row * weight).mean()
    if q_ratio == 0.0 or q_value is None:
        return F.cross_entropy(logits, labels)
    q = q_value.to(device=logits.device, dtype=logits.dtype).clamp(-1.0, 1.0)
    search = torch.stack(((-q).clamp(0, 1), 1 - q.abs(), q.clamp(0, 1)), dim=-1)
    blended = (1 - q_ratio) * F.one_hot(labels, 3).to(logits.dtype) + q_ratio * search
    return -(blended * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()


def total_loss(
    policy_logits: torch.Tensor,
    wdl_logits: torch.Tensor,
    batch: dict[str, torch.Tensor],
    q_ratio: float = 0.0,
    *, training_targets: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """`(total, policy, wdl)` for a batch dict as produced by `ReplayBuffer`.

    With `training_targets`, optional batch entries from `TrainingTargets`
    apply: `wdl_target`, `value_weight` (WDL term only) and `sample_weight`
    (both terms). Evaluation leaves them off to keep hard-label metrics.
    """
    q = batch.get("q_value", batch.get("q"))
    if not training_targets:
        p = policy_loss(policy_logits, batch["policy"], batch["legal_mask"])
        v = wdl_loss(wdl_logits, batch["wdl"], q, q_ratio)
        return p + v, p, v
    sample = batch.get("sample_weight")
    value = batch.get("value_weight")
    if sample is not None:
        value = sample if value is None else value * sample
    p = policy_loss(policy_logits, batch["policy"], batch["legal_mask"], sample)
    v = wdl_loss(wdl_logits, batch["wdl"], q, q_ratio, target=batch.get("wdl_target"), weight=value)
    return p + v, p, v
