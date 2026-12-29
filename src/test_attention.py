import unittest

import torch

from model import GPT, GPTConfig


class MaskTests(unittest.TestCase):
    def test_padding_mask_preserves_causality(self):
        torch.manual_seed(21)
        model = GPT(GPTConfig(vocab_size=16, n_head=2, n_layer=2, n_embd=8, block_size=8))
        ids = torch.tensor([[1, 2, 3, 4], [1, 2, 5, 6]])
        masked = model(ids, attention_mask=torch.ones_like(ids))["logits"]
        torch.testing.assert_close(masked[0, :2], masked[1, :2])
        torch.testing.assert_close(masked, model(ids)["logits"])

    def test_padding_is_invisible_and_gradients_are_finite(self):
        model = GPT(GPTConfig(vocab_size=16, n_head=2, n_layer=2, n_embd=8, block_size=8))
        ids = torch.tensor([[3, 2, 1, 4], [5, 2, 6, 4]])
        mask = torch.tensor([[0, 1, 0, 1], [0, 1, 0, 1]])
        logits = model(ids, attention_mask=mask)["logits"]
        torch.testing.assert_close(logits[0, -1], logits[1, -1])
        self.assertTrue(torch.isfinite(logits).all())
        logits.sum().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
