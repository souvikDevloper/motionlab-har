import unittest

try:
    import torch
except ImportError:
    torch = None

@unittest.skipIf(torch is None, "optional PyTorch dependency not installed")
class TransformerTest(unittest.TestCase):
    def test_output_shape_and_training_gradients(self):
        from train_transformer import GaitTransformer
        torch.manual_seed(11)
        net=GaitTransformer()
        signal=torch.randn(4,128,3)
        logits=net(signal)
        self.assertEqual(logits.shape,(4,))
        self.assertTrue(torch.isfinite(logits).all())
        logits.square().mean().backward()
        self.assertGreater(net.project.weight.grad.abs().sum().item(),0.)
    def test_uses_patch_order(self):
        from train_transformer import GaitTransformer
        torch.manual_seed(11)
        net=GaitTransformer().eval()
        signal=torch.randn(3,128,3)
        with torch.no_grad():
            self.assertFalse(torch.allclose(net(signal),net(signal.flip(1))))
