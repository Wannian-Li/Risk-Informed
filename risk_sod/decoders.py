import torch


def bmr_decode(probs, cost_matrix):
    """Bayes-minimum-risk decoding for [N, K] or [B, K, H, W] probabilities."""
    cm = cost_matrix.to(probs.device).float()
    if probs.ndim == 2:
        return (probs.float() @ cm).argmin(dim=1)
    if probs.ndim == 4:
        return torch.einsum("bkhw,kj->bjhw", probs.float(), cm).argmin(dim=1)
    raise ValueError(f"Unsupported shape: {probs.shape}")


def cvar_decode(probs, cost_matrix, q=1.0):
    """CVaR_q decoding for [N, K] or [B, K, H, W] probabilities (q in (0, 1])."""
    if not 0.0 < q <= 1.0:
        raise ValueError(f"q must be in (0, 1], got {q}")
    if q >= 1.0 - 1e-9:
        return bmr_decode(probs, cost_matrix)

    cm = cost_matrix.to(probs.device).float()
    P = probs.float()
    K = cm.shape[1]

    if P.ndim == 2:
        N = P.shape[0]
        cvar_costs = torch.empty((N, K), device=P.device, dtype=P.dtype)
        for j in range(K):
            col = cm[:, j]
            order = torch.argsort(col, descending=True)
            c_ord = col[order]
            p_ord = P[:, order]
            cum_p = torch.cumsum(p_ord, dim=1)
            prev_cum = torch.cat(
                [torch.zeros((N, 1), device=P.device, dtype=P.dtype), cum_p[:, :-1]],
                dim=1,
            )
            take = (q - prev_cum).clamp(min=0.0)
            p_clip = torch.minimum(p_ord, take)
            cvar_costs[:, j] = (p_clip * c_ord.unsqueeze(0)).sum(dim=1) / q
        return cvar_costs.argmin(dim=1)

    if P.ndim == 4:
        best_cost, best_j = None, None
        for j in range(K):
            costs_j = cm[:, j]
            order = torch.argsort(costs_j, descending=True)
            cum = torch.zeros_like(P[:, 0])
            acc = torch.zeros_like(P[:, 0])
            for k in order.tolist():
                new_cum = cum + P[:, k]
                take = new_cum.clamp(max=q) - cum.clamp(max=q)
                acc = acc + take * costs_j[k]
                cum = new_cum
            cvar_j = acc / q
            if best_cost is None:
                best_cost = cvar_j
                best_j = torch.zeros_like(cvar_j, dtype=torch.long)
            else:
                better = cvar_j < best_cost
                best_j = torch.where(better, torch.full_like(best_j, j), best_j)
                best_cost = torch.where(better, cvar_j, best_cost)
        return best_j

    raise ValueError(f"Unsupported shape: {probs.shape}")


def fit_temperature_lbfgs(logits, labels, max_iter=200):
    """Fit scalar temperature T > 0 by minimizing NLL on [N, K] logits."""
    logits_f = logits.detach().float()
    labels_l = labels.detach().long()
    log_t = torch.zeros(1, device=logits.device, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=max_iter)
    ce = torch.nn.CrossEntropyLoss()

    def closure():
        opt.zero_grad()
        loss = ce(logits_f / log_t.exp(), labels_l)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp().item())


def apply_temperature(logits, temperature):
    return torch.softmax(logits.float() / float(temperature), dim=1)


def coral_cdf_to_probs(cdf_gt):
    p0 = 1.0 - cdf_gt[:, :1, :, :]
    p_mid = cdf_gt[:, :-1, :, :] - cdf_gt[:, 1:, :, :]
    p_last = cdf_gt[:, -1:, :, :]
    return torch.cat([p0, p_mid, p_last], dim=1).clamp(min=0.0)
