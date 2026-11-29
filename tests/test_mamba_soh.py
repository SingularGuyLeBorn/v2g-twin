import unittest

try:
    import torch  # noqa: F401
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "需要训练端 torch")
class TestMambaSoh(unittest.TestCase):
    def test_forward_shapes(self):
        """验证：forward shapes。"""
        from v2g.battery.mamba_soh import MambaSohNet, SeqCNN1D, SeqMLP, SeqTransformer

        x = torch.randn(4, 16, 17)
        for model in (
            MambaSohNet(feat_dim=16, d_model=32, n_layers=1, d_state=8),
            SeqMLP(seq_len=16, in_dim=17, hidden=32),
            SeqCNN1D(in_dim=17, d_model=32),
            SeqTransformer(seq_len=16, in_dim=17, d_model=32, nhead=4, n_layers=1),
        ):
            out = model(x)
            self.assertEqual(out.shape, (4, 1))
            self.assertTrue(torch.isfinite(out).all())

    def test_selective_ssm_autograd_t_last(self):
        """验证：selective ssm autograd t last。"""
        from v2g.battery.mamba_soh import MambaSohNet

        net = MambaSohNet(feat_dim=16, d_model=32, n_layers=1, d_state=8)
        seq = torch.randn(3, 8, 17)
        t_last = torch.rand(3, 1, requires_grad=True)
        out = net(seq, t_last=t_last)
        grad = torch.autograd.grad(out.sum(), t_last, create_graph=True)[0]
        self.assertEqual(grad.shape, (3, 1))
        self.assertTrue(torch.isfinite(grad).all())


if __name__ == "__main__":
    unittest.main()
