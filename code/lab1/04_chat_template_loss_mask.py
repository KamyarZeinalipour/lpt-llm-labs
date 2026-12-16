"""SFT = the pretraining loss, on conversations, counted only on the assistant's tokens.

This script builds one training example the way SFT code does:
  1. wrap the conversation in the model's chat template,
  2. set the label of every prompt token to -100 (PyTorch ignores -100 in the loss),
  3. compute the loss with and without the mask.

Try it:
    python 04_chat_template_loss_mask.py

Downloads Qwen2.5-0.5B-Instruct (about 1 GB) on first use. Only the tokenizer is needed
for the mask; the model is loaded to compute the two losses.
"""
import argparse

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

CONVERSATION = [
    {"role": "user", "content": 'Translate to English: "Il seminario è spostato a giovedì."'},
    {"role": "assistant", "content": '"The seminar has been moved to Thursday."'},
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model)

    # the prompt = everything up to where the assistant starts writing
    prompt = tok.apply_chat_template(CONVERSATION[:1], tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(CONVERSATION, tokenize=False)
    print("The chat template turns the conversation into one string:\n")
    print(full)

    prompt_ids = tok(prompt, add_special_tokens=False).input_ids
    ids = tok(full, add_special_tokens=False).input_ids
    assert ids[:len(prompt_ids)] == prompt_ids, "prompt is not a prefix of the full text"
    labels = [-100] * len(prompt_ids) + ids[len(prompt_ids):]

    print("Token by token (✓ = counted in the loss):")
    for i, l in zip(ids, labels):
        print(f"  {'✓' if l != -100 else ' '}  {tok.decode(i)!r}")
    print(f"\n{sum(l != -100 for l in labels)} of {len(ids)} tokens are trained on.")

    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32)
    x = torch.tensor([ids])
    y = torch.tensor([labels])
    with torch.no_grad():
        logits = model(x).logits
    # predict token t+1 from tokens 1..t: shift by one
    logits, y_masked, y_all = logits[0, :-1], y[0, 1:], x[0, 1:]
    loss_masked = F.cross_entropy(logits, y_masked, ignore_index=-100)
    loss_all = F.cross_entropy(logits, y_all)
    print(f"Loss on the assistant's tokens only (SFT): {loss_masked.item():.3f}")
    print(f"Loss on every token (pretraining-style):   {loss_all.item():.3f}")
    print("With the mask, the model is never trained to write the user's part.")


if __name__ == "__main__":
    main()
