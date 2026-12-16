"""Same question, two models: a base model continues a document, an SFT model answers.

The base model only saw raw text in pretraining, so a question looks like the start of a
document (a quiz, a forum post...) and it carries on writing. The instruct model went
through SFT on conversations, so it replies as an assistant.

Try it:
    python 03_base_vs_instruct.py
    python 03_base_vs_instruct.py --question "Write a haiku about Siena."

Downloads Qwen2.5-0.5B and Qwen2.5-0.5B-Instruct (about 1 GB each) on first use.
"""
import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def generate(name, text, new_tokens):
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32)
    enc = tok(text, return_tensors="pt", add_special_tokens=False)
    ids = enc.input_ids
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=new_tokens, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok, tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--instruct", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--question", default="What is the boiling point of water at sea level?")
    ap.add_argument("--new_tokens", type=int, default=60)
    a = ap.parse_args()

    print("=" * 70)
    print("BASE MODEL, raw text in:")
    print(a.question)
    _, out = generate(a.base, a.question, a.new_tokens)
    print("--- continuation ---")
    print(out)

    print("=" * 70)
    tok = AutoTokenizer.from_pretrained(a.instruct)
    chat = tok.apply_chat_template([{"role": "user", "content": a.question}], tokenize=False, add_generation_prompt=True)
    print("INSTRUCT MODEL, the same question wrapped in its chat template:")
    print(chat)
    _, out = generate(a.instruct, chat, a.new_tokens)
    print("--- reply ---")
    print(out)


if __name__ == "__main__":
    main()
