import torch


def compute_confusion_matrix(true, pred, num_classes=5, ignore_index=255):
    t = true.reshape(-1).long()
    p = pred.reshape(-1).long()
    valid = (t != ignore_index) & (t >= 0) & (t < num_classes) & (p >= 0) & (p < num_classes)
    t, p = t[valid], p[valid]
    bins = torch.bincount(t * num_classes + p, minlength=num_classes * num_classes)
    return bins.reshape(num_classes, num_classes).double().cpu()


def compute_safety_and_accuracy_metrics(cm, ref_cost, active_cost=None):
    cm = cm.double().cpu()
    K = cm.shape[0]
    N = cm.sum().clamp(min=1.0)

    idx = torch.arange(K)
    dist = (idx.view(-1, 1) - idx.view(1, -1)).abs().double()
    lower = (idx.view(1, -1) < idx.view(-1, 1)).double()

    ref_c = ref_cost.double().cpu()
    exp_cost_ref = float((cm * ref_c).sum() / N)
    nrs_ref = float(1.0 - exp_cost_ref / float(ref_c.max().clamp(min=1e-6)))
    ovr = float((cm * (dist >= 2)).sum() / N)
    ur = float((cm * lower).sum() / N)

    tp = cm.diag()
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    f1 = (2.0 * tp) / (2.0 * tp + fp + fn).clamp(min=1e-9)
    iou = tp / (tp + fp + fn).clamp(min=1e-9)
    support = cm.sum(1)

    res = {
        "F1": round(float(((f1 * support).sum() / N) * 100.0), 4),
        "macro_F1": round(float(f1.mean() * 100.0), 4),
        "mIoU": round(float(iou.mean() * 100.0), 4),
        "NRS_ref": round(nrs_ref, 6),
        "ExpCost_ref": round(exp_cost_ref, 6),
        "OVR": round(ovr, 6),
        "UR": round(ur, 6),
        "per_class_F1": [round(float(x * 100.0), 2) for x in f1.tolist()],
        "per_class_IoU": [round(float(x * 100.0), 2) for x in iou.tolist()],
    }
    if active_cost is not None:
        mc = active_cost.double().cpu()
        ec_m = float((cm * mc).sum() / N)
        res["ExpCost_mat"] = round(ec_m, 6)
        res["NRS_mat"] = round(float(1.0 - ec_m / float(mc.max().clamp(min=1e-6))), 6)
    return res


def compute_calibration_metrics(probs, labels, n_bins=15):
    probs = probs.detach().float().cpu()
    labels = labels.detach().long().cpu()
    N = max(int(labels.numel()), 1)

    pmax, pred = probs.max(dim=1)
    correct = (pred == labels).double()
    p_true = probs.gather(1, labels[:, None]).squeeze(1).clamp_min(1e-12)

    brier = float(((probs ** 2).sum(1) - 2.0 * p_true + 1.0).mean().item())
    nll = float((-torch.log(p_true)).mean().item())

    edges = torch.linspace(0.0, 1.0, n_bins + 1)
    b = (torch.bucketize(pmax, edges, right=False) - 1).clamp(0, n_bins - 1)
    cnt = torch.bincount(b, minlength=n_bins).double()
    conf_sum = torch.bincount(b, weights=pmax.double(), minlength=n_bins)
    corr_sum = torch.bincount(b, weights=correct, minlength=n_bins)

    cnt_safe = cnt.clamp_min(1.0)
    gap = (corr_sum / cnt_safe - conf_sum / cnt_safe).abs()
    ece = float(((cnt / N) * gap).sum().item())
    mce = float(gap[cnt > 0].max().item()) if (cnt > 0).any() else 0.0

    return {
        "n_pixels": N,
        "ece": round(ece, 6),
        "mce": round(mce, 6),
        "brier": round(brier, 6),
        "nll": round(nll, 6),
    }
