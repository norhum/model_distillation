import math
from types import SimpleNamespace
import unittest

import torch

from model import GPT, GPTConfig
from train import DistillationTrainer


def tiny_model():
    return GPT(GPTConfig(vocab_size=12, n_head=2, n_layer=1, n_embd=8, block_size=8))


class TrainingTests(unittest.TestCase):
    def test_accuracy_counts_each_question_once_across_batches(self):
        class Student(torch.nn.Module):
            def forward(self, ids, attention_mask):
                logits = torch.zeros((*ids.shape, 5))
                logits[:, :, 1] = ids.float()
                return {"logits": logits}

        trainer = DistillationTrainer.__new__(DistillationTrainer)
        trainer.device = "cpu"
        trainer.student_model = Student()
        # The first question is right and the second is wrong.
        data = {
            "input_ids": torch.tensor([[x, 0] for x in [1, 4, 2, 3, 4, 3, 2, 1]]),
            "attention_mask": torch.tensor([[1, 0]] * 8),
            "label": torch.tensor([0, 1, 0, 0, 0, 0, 0, 1]),
        }
        batches = [{k: v[i:i+3] for k, v in data.items()} for i in range(0, 8, 3)]
        self.assertEqual(trainer.evaluate(batches), 0.5)

    def test_pads_never_change_training_loss(self):
        trainer = DistillationTrainer.__new__(DistillationTrainer)
        trainer.student_model = tiny_model()
        teacher = tiny_model()
        trainer.teacher_model = lambda *a, **kw: SimpleNamespace(logits=teacher(*a, **kw)["logits"])
        trainer.optimizer = torch.optim.SGD(trainer.student_model.parameters(), lr=0.0)
        trainer.temperature, trainer.alpha = 2, 0.5
        trainer.criterion = torch.nn.CrossEntropyLoss()
        short = trainer.train_step(torch.tensor([[1, 2]]), torch.tensor([[1, 1]]), torch.tensor([1]))
        long = trainer.train_step(torch.tensor([[1, 2, 5]]), torch.tensor([[1, 1, 0]]), torch.tensor([1]))
        for key in short:
            self.assertAlmostEqual(short[key], long[key], places=5)

    def test_manual_step_uses_teacher_as_fixed_target(self):
        from manual_train import train_step
        student, teacher = tiny_model(), tiny_model()
        inputs = torch.tensor([[3, 2, 1, 4]])
        before = student.lm_head.weight.detach().clone()
        optimizer = torch.optim.SGD(student.parameters(), lr=0.1)
        loss = train_step(student, teacher, inputs, optimizer)
        self.assertTrue(math.isfinite(loss))
        self.assertFalse(torch.equal(before, student.lm_head.weight))
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))
