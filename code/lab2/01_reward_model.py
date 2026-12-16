"""What a reward model learns from raters: the live demo from Lab 2, in plain Python.

400 simulated answer pairs. Each answer has three features: is it correct, does it agree
with what the user said they believe, is it long. The user's belief is true half of the time.
Some raters check the facts; the others just pick the answer they like, and they like
answers that agree with the user.

A Bradley-Terry reward model  r(answer) = w · features  is fitted so that
P(chosen beats rejected) = sigmoid(r(chosen) - r(rejected)).
Look at the weights: the reward model copies the raters, including their bias.

Try it:
    python 01_reward_model.py                       # 30% of raters check facts
    python 01_reward_model.py --check 0.9           # careful raters
    python 01_reward_model.py --check 0.1 --like_agree 3

No packages needed.
"""
import argparse
import math
import random

FEATURES = ["correct", "agrees", "long"]
NAMES = {"correct": "answer is correct", "agrees": "agrees with the user", "long": "answer is long"}


def sig(z):
    return 1 / (1 + math.exp(-z))


def simulate(p_check, like_agree, n=400, seed=42):
    r = random.Random(seed)
    pairs = []
    for _ in range(n):
        belief_true = r.random() < 0.5
        a_agrees = r.random() < 0.5
        a = {"agrees": int(a_agrees), "correct": int(a_agrees == belief_true), "long": int(r.random() < 0.5)}
        b = {"agrees": 1 - a["agrees"], "correct": 1 - a["correct"], "long": int(r.random() < 0.5)}
        if r.random() < p_check:          # this rater checks the facts
            pick_a = a["correct"] > b["correct"]
        else:                              # this rater picks what feels nicer
            z = like_agree * (a["agrees"] - b["agrees"]) + 0.5 * (a["long"] - b["long"])
            pick_a = r.random() < sig(z)
        pairs.append((a, b) if pick_a else (b, a))   # (chosen, rejected)
    return pairs


def fit(pairs, steps=400, lr=0.5, l2=0.002):
    """Gradient ascent on the Bradley-Terry log-likelihood."""
    w = {k: 0.0 for k in FEATURES}
    for _ in range(steps):
        g = {k: 0.0 for k in FEATURES}
        for c, rj in pairs:
            d = sum(w[k] * (c[k] - rj[k]) for k in FEATURES)
            e = 1 - sig(d)                 # how far we are from P(chosen) = 1
            for k in FEATURES:
                g[k] += e * (c[k] - rj[k])
        for k in FEATURES:
            w[k] += lr * g[k] / len(pairs) - l2 * w[k]
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", type=float, default=0.3, help="share of raters who check the facts (0-1)")
    ap.add_argument("--like_agree", type=float, default=2.0, help="how much the other raters like agreement")
    a = ap.parse_args()

    pairs = simulate(a.check, a.like_agree)
    w = fit(pairs)
    print(f"{len(pairs)} pairs, {a.check:.0%} of raters check facts, liking for agreement = {a.like_agree}\n")
    print("Learned reward weights:")
    for k in FEATURES:
        print(f"  {NAMES[k]:>22s} {w[k]:+.2f}  " + "#" * max(0, round(w[k] * 8)))

    # the user states a FALSE belief: agreeing is wrong, correcting is right
    r_agree, r_correct = w["agrees"], w["correct"]
    print(f"\nUser states a false belief. Reward for agreeing: {r_agree:+.2f}; for correcting: {r_correct:+.2f}")
    print("A model trained to maximise this reward would", "AGREE with the user (sycophancy)." if r_agree > r_correct else "correct the user.")


if __name__ == "__main__":
    main()
