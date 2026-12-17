# Risk-Informed Ordinal Segmentation for Sea-Ice SOD Mapping

Core PyTorch code for the asymmetric penalty matrices, cost-aware ordinal losses, decision-time risk decoders, temperature scaling, and safety metrics used in the paper.

## Files

- `models/unet.py`: standard 4-stage U-Net baseline.
- `risk_sod/cost_matrices.py`: reference matrix $C_{\mathrm{ref}}$ (`current`), increasing-step matrix $C_{\mathrm{inv}}$ (`inverted`), and POLARIS PC 7-derived matrix $C_{\mathrm{PC7}}$ (`polaris_pc7`).
- `risk_sod/losses.py`: MERL, `CE + beta * MERL`, ASL, cost-weighted OBS, and asymmetric CORAL.
- `risk_sod/decoders.py`: BMR decoding, $\mathrm{CVaR}_q$ decoding, and L-BFGS temperature scaling.
- `risk_sod/metrics.py`: $\mathrm{NRS}_{\mathrm{ref}}$, $E[C]$, OVR, UR, F1/mIoU, and ECE/MCE/Brier/NLL.
- `tests/test_core.py`: basic unit tests.

## Requirements

```bash
pip install -r requirements.txt
```

## Example

```python
import torch
from models import UNet
from risk_sod import (
    get_cost_matrix,
    build_ce_merl_loss,
    bmr_decode,
    cvar_decode,
    compute_confusion_matrix,
    compute_safety_and_accuracy_metrics,
)

C = get_cost_matrix("current")
model = UNet(in_channels=7, num_classes=5)
criterion = build_ce_merl_loss(C, beta=0.2, ignore_index=255)

x = torch.randn(2, 7, 128, 128)
targets = torch.randint(0, 5, (2, 128, 128))
logits = model(x)
loss = criterion(logits, targets)
loss.backward()

probs = torch.softmax(logits.detach(), dim=1)
pred_bmr = bmr_decode(probs, C)
pred_cvar = cvar_decode(probs, C, q=0.25)

cm = compute_confusion_matrix(targets, pred_bmr, num_classes=5, ignore_index=255)
metrics = compute_safety_and_accuracy_metrics(cm, ref_cost=C)
```

## Tests

```bash
python -m unittest tests/test_core.py -v
```

## License

MIT
