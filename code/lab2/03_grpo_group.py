"""One GRPO step, up to the advantages: sample a group, check each answer, compare within the group.

GRPO does not need a learned reward model when the answer can be checked.
For one question it samples a group of G answers, gives each a reward from a checker,
and scores every answer against its own group:

    advantage_i = (reward_i - mean(rewards)) / std(rewards)

Answers better than the group average get pushed up, worse ones pushed down.
(The update itself is the usual policy-gradient step weighted by these advantages.)

The second part shows a lazy checker that only looks for the right number somewhere
in the text, and an answer that games it.

Try it:
    python 03_grpo_group.py
    python 03_grpo_group.py --question "What is 23 * 19? Reply with just the number." --answer 437

Downloads Qwen2.5-0.5B-Instruct (about 1 GB) on first use.
"""
import argparse
import re
import statistics

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def strict_checker(text, answer):
    """Reward 1 only if the LAST number in the reply is the right one."""
    nums = re.findall(r"-?\d+", text.replace(",", ""))
    return 1.0 if nums and nums[-1] == answer else 0.0


def lazy_checker(text, answer):
    """Reward 1 if the right number appears anywhere. Easy to game."""
    return 1.0 if answer in text else 0.0


def advantages(rewards):
    m = statistics.mean(rewards)
    sd = statistics.pstdev(rewards)
    return [0.0 if sd == 0 else (r - m) / sd for r in rewards]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--question", default="What is 17 * 24? Reply with just the number.")
    ap.add_argument("--answer", default="408")
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32)
    p = tok.apply_chat_template([{"role": "user", "content": a.question}], tokenize=False, add_generation_prompt=True)
    enc = tok(p, return_tensors="pt", add_special_tokens=False)
    ids = enc.input_ids
    with torch.no_grad():
        out = model.generate(**enc, do_sample=True, temperature=a.temperature, top_p=1.0, top_k=0,
                             max_new_tokens=40, num_return_sequences=a.group, pad_token_id=tok.eos_token_id)
    replies = [tok.decode(o[ids.shape[1]:], skip_special_tokens=True).strip() for o in out]

    rewards = [strict_checker(r, a.answer) for r in replies]
    adv = advantages(rewards)
    print(f"Question: {a.question}   (right answer {a.answer})\n")
    print(" #  reward  advantage  reply")
    for i, (r, rw, ad) in enumerate(zip(replies, rewards, adv), 1):
        print(f"{i:2d}  {rw:6.0f}  {ad:+9.2f}  {r[:60]!r}")
    print(f"\nGroup mean reward {statistics.mean(rewards):.2f}. If every answer gets the same reward, "
          "all advantages are 0 and this question teaches nothing.")

    print("\n--- Gaming the checker ---")
    gamed = " ".join(str(int(a.answer) + k) for k in range(-5, 6))
    for name, check in (("lazy checker  (right number anywhere)", lazy_checker), ("strict checker (last number)", strict_checker)):
        print(f"{name}: reward {check(gamed, a.answer):.0f} for the reply {gamed!r}")
    print("RL optimises what the checker checks, not what you meant.")


if __name__ == "__main__":
    main()
