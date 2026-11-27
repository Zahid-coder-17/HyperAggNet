"""Loss functions for peptide classification (AP) and residue-level APR identification."""

from typing import Optional, Dict
import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Binary Focal Loss for imbalanced classification."""

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, reduction: str = "mean"):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
        alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
        loss = alpha_t * ((1.0 - p_t) ** self.gamma) * bce

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


class ResidueLoss(nn.Module):
    """Residue-level loss with attention length masking."""

    def __init__(self, pos_weight: Optional[float] = None):
        super().__init__()
        self.pos_weight = torch.tensor(pos_weight) if pos_weight is not None else None

    def forward(
        self,
        residue_logits: torch.Tensor,
        residue_targets: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            residue_logits: (B, L)
            residue_targets: (B, L)
            attention_mask: (B, L)
        """
        pw = self.pos_weight.to(residue_logits.device) if self.pos_weight is not None else None
        loss = F.binary_cross_entropy_with_logits(residue_logits, residue_targets, pos_weight=pw, reduction="none")

        if attention_mask is not None:
            loss = (loss * attention_mask).sum() / attention_mask.sum().clamp(min=1.0)
        else:
            loss = loss.mean()
        return loss


class MultiTaskLoss(nn.Module):
    """Combined Multi-Task Loss: L_total = lambda_AP * L_AP + lambda_APR * L_APR."""

    def __init__(
        self,
        lambda_ap: float = 1.0,
        lambda_apr: float = 1.0,
        use_focal: bool = False,
        pos_weight_ap: Optional[float] = None,
        pos_weight_apr: Optional[float] = None,
    ):
        super().__init__()
        self.lambda_ap = lambda_ap
        self.lambda_apr = lambda_apr

        if use_focal:
            self.ap_criterion = FocalLoss()
        else:
            pw = torch.tensor(pos_weight_ap) if pos_weight_ap is not None else None
            self.ap_criterion = nn.BCEWithLogitsLoss(pos_weight=pw)

        self.apr_criterion = ResidueLoss(pos_weight=pos_weight_apr)

    def forward(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        losses = {}
        active_losses = []

        ap_logits = predictions.get("ap_logits", predictions.get("logits"))
        if ap_logits is not None and "label" in targets:
            l_ap = self.ap_criterion(ap_logits, targets["label"])
            active_losses.append(self.lambda_ap * l_ap)
            losses["loss_ap"] = l_ap

        apr_logits = predictions.get("apr_logits", predictions.get("residue_logits"))
        if apr_logits is not None and "residue_labels" in targets:
            l_apr = self.apr_criterion(apr_logits, targets["residue_labels"], attention_mask)
            active_losses.append(self.lambda_apr * l_apr)
            losses["loss_apr"] = l_apr

        if active_losses:
            total_loss = sum(active_losses)
        else:
            raise ValueError(f"No matching loss computed. Predictions keys: {list(predictions.keys())}, Targets keys: {list(targets.keys())}")

        losses["loss_total"] = total_loss
        return losses
