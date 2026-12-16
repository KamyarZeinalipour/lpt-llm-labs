"""A tiny SFT run: teach a base model a reply format with 16 example conversations.

Every training reply has the same shape:
    Answer: <short answer>
    Why: <one sentence>
After a few epochs the base model uses this format for new questions too.
Now look at the facts. Before SFT the base model knew who wrote Romeo and Juliet.
After SFT on 16 examples it may answer with names and numbers copied from the
training replies (in our run: "Dante Alighieri", and "Six" legs for a spider).
SFT teaches a *form* of answer; with too little or too narrow data the model
imitates the examples instead of using what it learned in pretraining.

Try it:
    python 05_tiny_sft.py                 # 1-5 minutes on a laptop CPU, seconds on a GPU
    python 05_tiny_sft.py --epochs 1      # less training: does the format stick?

Downloads Qwen2.5-0.5B (base, about 1 GB) on first use. Needs about 8 GB of RAM.
The trained model is not saved.
"""
import argparse
import random

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

TRAIN = [
    ("What is the capital of France?", "Paris.", "Paris has been the capital of France for most of its history."),
    ("How many days are in a leap year?", "366.", "A leap year adds 29 February to the usual 365 days."),
    ("What gas do plants take in for photosynthesis?", "Carbon dioxide.", "Plants turn carbon dioxide and water into sugar using light."),
    ("Who painted the Mona Lisa?", "Leonardo da Vinci.", "He painted it in the early 1500s in Florence."),
    ("What is 12 times 12?", "144.", "12 × 12 = 144."),
    ("Which planet is closest to the Sun?", "Mercury.", "Mercury orbits the Sun at about 58 million km."),
    ("What is the chemical symbol for gold?", "Au.", "Au comes from the Latin word aurum."),
    ("How many continents are there?", "Seven.", "The usual count is Africa, Antarctica, Asia, Australia, Europe, North America and South America."),
    ("In which city is the Colosseum?", "Rome.", "The Colosseum was built in Rome in the first century."),
    ("What is the freezing point of water in Celsius?", "0 °C.", "At sea-level pressure pure water freezes at 0 °C."),
    ("Who wrote the Divine Comedy?", "Dante Alighieri.", "Dante wrote it in the early 1300s."),
    ("What is the largest ocean?", "The Pacific Ocean.", "It covers about a third of the Earth's surface."),
    ("How many sides does a hexagon have?", "Six.", "'Hexa' means six in Greek."),
    ("What language is spoken in Brazil?", "Portuguese.", "Brazil was a Portuguese colony."),
    ("What is the square root of 81?", "9.", "9 × 9 = 81."),
    ("Which organ pumps blood through the body?", "The heart.", "The heart pumps blood through the arteries and veins."),
]
TEST = ["What is the capital of Spain?", "Who wrote Romeo and Juliet?", "How many legs does a spider have?"]


def encode(tok, q, a=None):
    """Prompt ids, and (if a reply is given) full ids + labels with the prompt masked."""
    prompt = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
    p_ids = tok(prompt, add_special_tokens=False).input_ids
    if a is None:
        return p_ids
    r_ids = tok(a + tok.eos_token, add_special_tokens=False).input_ids
    return p_ids + r_ids, [-100] * len(p_ids) + r_ids


def show(model, tok, title):
    print(f"\n----- {title} -----")
    model.eval()
    for q in TEST:
        ids = torch.tensor([encode(tok, q)], device=model.device)
        with torch.no_grad():
            out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=40, do_sample=False, pad_token_id=tok.eos_token_id)
        reply = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()
        print(f"Q: {q}\nA: {reply}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32).to(device)
    show(model, tok, "BEFORE SFT (base model)")

    data = [encode(tok, q, f"Answer: {ans}\nWhy: {why}") for q, ans, why in TRAIN]
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    for ep in range(a.epochs):
        model.train()
        random.shuffle(data)
        total = 0.0
        for ids, labels in data:          # batch size 1 keeps the code simple
            x = torch.tensor([ids], device=device)
            y = torch.tensor([labels], device=device)
            loss = model(input_ids=x, labels=y).loss   # the library shifts labels and skips -100
            loss.backward()
            opt.step()
            opt.zero_grad()
            total += loss.item()
        print(f"epoch {ep + 1}: mean loss on assistant tokens {total / len(data):.3f}")

    show(model, tok, f"AFTER SFT ({a.epochs} epochs on {len(TRAIN)} conversations)")


if __name__ == "__main__":
    main()
