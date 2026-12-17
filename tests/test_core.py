import unittest
import torch

from models import UNet
from risk_sod import (
    COST_MATRICES,
    SOD_RIV,
    AsymmetricSoftLabelLoss,
    CORALLoss,
    MatrixExpectedRiskLoss,
    OrdinalBrierScoreLoss,
    apply_temperature,
    bmr_decode,
    build_ce_merl_loss,
    compute_calibration_metrics,
    compute_confusion_matrix,
    compute_safety_and_accuracy_metrics,
    cvar_decode,
    fit_temperature_lbfgs,
    polaris_pc7_cost_matrix,
)


class TestRiskSOD(unittest.TestCase):
    def test_cost_matrices(self):
        expected_pc7 = [
            [0, 1, 2, 3, 4],
            [2, 0, 1, 2, 3],
            [4, 2, 0, 1, 2],
            [8, 6, 4, 0, 1],
            [12, 10, 8, 4, 0],
        ]
        self.assertEqual(SOD_RIV, (3, 2, 1, -1, -3))
        self.assertEqual(polaris_pc7_cost_matrix().tolist(), expected_pc7)
        self.assertEqual(COST_MATRICES["polaris_pc7"].tolist(), expected_pc7)
        self.assertEqual(COST_MATRICES["current"].shape, (5, 5))
        self.assertEqual(COST_MATRICES["inverted"].shape, (5, 5))

    def test_losses(self):
        B, K, H, W = 2, 5, 8, 8
        y = torch.randint(0, K, (B, H, W))
        y[0, 0, 0] = 255

        C = COST_MATRICES["current"]
        for loss_fn in (
            MatrixExpectedRiskLoss(C, ignore_index=255),
            build_ce_merl_loss(C, beta=0.2, ignore_index=255),
            AsymmetricSoftLabelLoss(C, temperature=1.0, ignore_index=255),
            OrdinalBrierScoreLoss(num_classes=K, cost_matrix=C, ignore_index=255),
        ):
            logits = torch.randn(B, K, H, W, requires_grad=True)
            val = loss_fn(logits, y)
            self.assertTrue(torch.isfinite(val).item())
            val.backward()
            self.assertTrue(torch.isfinite(logits.grad).all().item())

        coral_probs = torch.sigmoid(torch.randn(B, K - 1, H, W, requires_grad=True))
        val = CORALLoss(num_classes=K, cost_matrix=C, under_alpha=2.0, ignore_index=255)(coral_probs, y)
        self.assertTrue(torch.isfinite(val).item())
        val.backward()

    def test_decoders_and_metrics(self):
        pc7 = COST_MATRICES["polaris_pc7"]
        p = torch.tensor([[0.75, 0.25, 0.0, 0.0, 0.0]])
        self.assertEqual(bmr_decode(p, pc7).item(), 0)
        self.assertEqual(cvar_decode(p, pc7, q=0.5).item(), 0)
        self.assertEqual(cvar_decode(p, pc7, q=0.4).item(), 1)

        logits = torch.randn(64, 5)
        labels = torch.randint(0, 5, (64,))
        T = fit_temperature_lbfgs(logits, labels)
        self.assertGreater(T, 0.0)
        cal = compute_calibration_metrics(apply_temperature(logits, T), labels)
        self.assertIn("ece", cal)

        cm = compute_confusion_matrix(torch.tensor([1, 4]), torch.tensor([0, 0]), num_classes=5)
        m = compute_safety_and_accuracy_metrics(cm, COST_MATRICES["current"], pc7)
        self.assertEqual(m["ExpCost_mat"], 7.0)
        self.assertAlmostEqual(m["NRS_mat"], round(1.0 - 7.0 / 12.0, 6))
        self.assertAlmostEqual(m["NRS_ref"], 1.0 - 11.0 / 16.0)
        self.assertAlmostEqual(m["UR"], 1.0)

    def test_unet_forward(self):
        net = UNet(in_channels=7, num_classes=5)
        x = torch.randn(1, 7, 32, 32)
        logits = net(x)
        self.assertEqual(tuple(logits.shape), (1, 5, 32, 32))


if __name__ == "__main__":
    unittest.main()
