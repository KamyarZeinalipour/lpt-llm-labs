"""Look inside a real base model: the probability of every possible next token.

Pretraining makes one thing: a distribution over the next token, given any prefix.
This script prints the top candidates and then lets the model continue the text.

Try it:
    python 02_next_token.py
    python 02_next_token.py --prefix "The capital of Italy is"
    python 02_next_token.py --prefix "A bat and a ball cost 1.10 in total. The bat costs 1.00 more than the ball. The ball costs"

The default model (Qwen2.5-0.5B, a base model, about 1 GB) is downloaded on first use.
"""
import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--prefix", default="The early bird catches the")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--new_tokens", type=int, default=30)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32)
    model.eval()

    enc = tok(a.prefix, return_tensors="pt")
    ids = enc.input_ids
    print("Tokens:", [tok.decode(t) for t in ids[0]])

    with torch.no_grad():
        logits = model(ids).logits[0, -1]          # scores for the token after the last one
    probs = torch.softmax(logits, dim=-1)
    top = torch.topk(probs, a.top)
    print(f"\nNext token after '{a.prefix}':")
    for p, i in zip(top.values, top.indices):
        print(f"  {tok.decode(i)!r:>14} {p.item():6.1%}  " + "#" * round(p.item() * 40))

    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=a.new_tokens, do_sample=False, pad_token_id=tok.eos_token_id)
    print("\nGreedy continuation (always the most likely token):")
    print("  " + a.prefix + tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True))


if __name__ == "__main__":
    main()
