import torch
from torch import nn
import torch.nn.functional as F


def _threshold_weights_from_cost(num_classes, cost_matrix):
    if cost_matrix is None:
        return torch.ones(num_classes - 1, dtype=torch.float32)
    C = cost_matrix.float()
    raw_w = []
    for k in range(num_classes - 1):
        costs = []
        for i in range(k + 1, num_classes):
            for j in range(0, k + 1):
                costs.append(C[i, j].item())
        for i in range(0, k + 1):
            for j in range(k + 1, num_classes):
                costs.append(C[i, j].item())
        raw_w.append(sum(costs) / len(costs))
    w = torch.tensor(raw_w, dtype=torch.float32)
    return w / w.sum() * (num_classes - 1)


class MatrixExpectedRiskLoss(nn.Module):
    """MERL: L = sum_j p_j * C[y, j]."""

    def __init__(self, cost_matrix, ignore_index=255):
        super().__init__()
        self.ignore_index = ignore_index
        self.register_buffer("cost_matrix", cost_matrix.float())

    def forward(self, inputs, targets):
        inputs = inputs.float()
        targets = targets.long()
        valid = targets != self.ignore_index
        t_safe = targets.clone()
        t_safe[~valid] = 0

        probs = torch.softmax(inputs, dim=1)
        cost_row = self.cost_matrix[t_safe]
        risk = (probs.permute(0, 2, 3, 1) * cost_row).sum(dim=-1)
        risk = risk * valid.float()
        return risk.sum() / valid.float().sum().clamp(min=1.0)


class AsymmetricSoftLabelLoss(nn.Module):
    """Soft cross-entropy with Boltzmann targets q_j = softmax(-temperature * C[y, j])."""

    def __init__(self, cost_matrix, temperature=1.0, ignore_index=255):
        super().__init__()
        self.ignore_index = ignore_index
        soft_targets = F.softmax(-temperature * cost_matrix.float(), dim=1)
        self.register_buffer("soft_targets", soft_targets)

    def forward(self, inputs, targets):
        inputs = inputs.float()
        targets = targets.long()
        valid = targets != self.ignore_index
        t_safe = targets.clone()
        t_safe[~valid] = 0

        log_probs = F.log_softmax(inputs, dim=1)
        q = self.soft_targets[t_safe]
        loss = -(q * log_probs.permute(0, 2, 3, 1)).sum(dim=-1)
        loss = loss * valid.float()
        return loss.sum() / valid.float().sum().clamp(min=1.0)


class OrdinalBrierScoreLoss(nn.Module):
    """Cost-weighted ordinal Brier score over cumulative class probabilities."""

    def __init__(self, num_classes, cost_matrix=None, ignore_index=255):
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        w = _threshold_weights_from_cost(num_classes, cost_matrix)
        self.register_buffer("threshold_weights", w)

    def forward(self, inputs, targets):
        inputs = inputs.float()
        targets = targets.long()
        valid = targets != self.ignore_index
        t_safe = targets.clone()
        t_safe[~valid] = 0

        probs = F.softmax(inputs, dim=1)
        cdf_pred = torch.cumsum(probs, dim=1)[:, :-1, :, :]
        k_range = torch.arange(self.num_classes - 1, device=inputs.device)
        cdf_true = (t_safe.unsqueeze(1) <= k_range.view(1, -1, 1, 1)).float()

        w = self.threshold_weights.view(1, -1, 1, 1)
        loss = (w * (cdf_pred - cdf_true) ** 2).sum(dim=1)
        loss = loss * valid.float()
        return loss.sum() / valid.float().sum().clamp(min=1.0)


class CORALLoss(nn.Module):
    """CORAL loss on P(y > k) sigmoid outputs [B, K-1, H, W]."""

    def __init__(self, num_classes, cost_matrix=None, ignore_index=255, under_alpha=1.0):
        super().__init__()
        self.K = num_classes
        self.ignore_index = ignore_index
        self.under_alpha = float(under_alpha)
        w = _threshold_weights_from_cost(num_classes, cost_matrix)
        self.register_buffer("threshold_weights", w)

    def forward(self, inputs, targets):
        inputs = inputs.float()
        targets = targets.long()
        valid = targets != self.ignore_index
        t_safe = targets.clone()
        t_safe[~valid] = 0

        k_range = torch.arange(self.K - 1, device=inputs.device)
        target_k = (t_safe.unsqueeze(1) > k_range.view(1, -1, 1, 1)).float()

        p = inputs.clamp(1e-6, 1.0 - 1e-6)
        bce = -(
            self.under_alpha * target_k * p.log()
            + (1.0 - target_k) * (1.0 - p).log()
        )
        w = self.threshold_weights.view(1, -1, 1, 1)
        loss = (w * bce).sum(dim=1)
        loss = loss * valid.float()
        return loss.sum() / valid.float().sum().clamp(min=1.0)


class MixedLoss(nn.Module):
    def __init__(self, losses, weights=None):
        super().__init__()
        self.loss_fns = nn.ModuleList(losses)
        self.weights = [1.0] * len(losses) if weights is None else [float(w) for w in weights]

    def forward(self, inputs, targets):
        inputs = inputs.float()
        total = torch.zeros((), device=inputs.device, dtype=inputs.dtype)
        for fn, w in zip(self.loss_fns, self.weights):
            total = total + w * fn(inputs, targets)
        return total


def build_ce_merl_loss(cost_matrix, beta=0.2, ignore_index=255):
    return MixedLoss(
        [
            nn.CrossEntropyLoss(ignore_index=ignore_index),
            MatrixExpectedRiskLoss(cost_matrix=cost_matrix, ignore_index=ignore_index),
        ],
        weights=[1.0, beta],
    )
