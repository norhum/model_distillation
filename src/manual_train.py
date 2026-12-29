"""One next-token distillation step with a frozen teacher."""

import torch
from torch.nn import functional as F

from model import GPT


def distillation_loss(student_logits, teacher_logits, temperature):
    teacher_probs = F.softmax(teacher_logits / temperature, dim=-1)
    student_log_probs = F.log_softmax(student_logits / temperature, dim=-1)
    return F.kl_div(student_log_probs, teacher_probs, reduction="batchmean") * temperature**2


def total_loss(student_logits, teacher_logits, student_labels, temperature, alpha, criterion):
    student = student_logits.reshape(-1, student_logits.size(-1))
    teacher = teacher_logits.reshape(-1, teacher_logits.size(-1))
    dist_loss = distillation_loss(student, teacher, temperature)
    ce_loss = criterion(student, student_labels.reshape(-1))
    return alpha * dist_loss + (1 - alpha) * ce_loss


def train_step(student_model, teacher_model, input_ids, optimizer, temperature=2.0, alpha=0.5):
    if input_ids.size(1) < 2:
        raise ValueError("Next-token training requires at least two tokens.")
    inputs, labels = input_ids[:, :-1], input_ids[:, 1:]
    student_model.train()
    teacher_model.eval()
    optimizer.zero_grad()
    with torch.no_grad():
        outputs = teacher_model(inputs)
        teacher_logits = outputs["logits"] if isinstance(outputs, dict) else outputs.logits
    student_logits = student_model(inputs)["logits"]
    loss = total_loss(student_logits, teacher_logits.to(student_logits), labels,
                      temperature, alpha, torch.nn.CrossEntropyLoss())
    loss.backward()
    optimizer.step()
    return loss.item()


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_name = "EleutherAI/gpt-neo-2.7B"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    teacher = AutoModelForCausalLM.from_pretrained(
        model_name, device_map="auto", torch_dtype=torch.float16
    )
    student = GPT.from_pretrained("gpt2").to(device)
    optimizer = torch.optim.AdamW(student.parameters(), lr=5e-6)
    ids = tokenizer("The future of AI is", return_tensors="pt").input_ids.to(device)
    print(f"Loss {train_step(student, teacher, ids, optimizer):.4f}")


if __name__ == "__main__":
    main()
