"""A counting language model (4-gram with backoff): the live demo from Lab 1, in plain Python.

It counts which word followed each context of up to 3 words in a small training text,
and turns the counts into next-word probabilities. If a context was never seen,
it falls back to a shorter one.

Try it:
    python 01_counting_lm.py
    python 01_counting_lm.py --prefix "the goalkeeper catches the" --copies 0
    python 01_counting_lm.py --copies 20      # the proverb now dominates: the pull of the familiar

No packages needed.
"""
import argparse
import random
from collections import Counter, defaultdict

TEXT = [
    "the cat catches the mouse in the kitchen", "the cat catches the mouse every night",
    "the young cat catches the ball", "the goalkeeper catches the ball with both hands",
    "the boy catches the ball in the park", "the dog catches the ball and runs back",
    "the net catches the fish near the shore", "the old fisherman catches the fish at dawn",
    "the fisherman catches the fish and sells it", "the trap catches the mouse behind the door",
    "the girl catches the bus to school", "my sister catches the train at seven",
    "the early train leaves at six", "the early bird sings before sunrise",
    "the bird sings in the garden", "the bird builds a nest in the tree",
    "the student catches the last bus home", "the teacher catches the mistake in the proof",
    "the little bird catches the fly in the air", "the hungry bird catches the insect on the leaf",
    "the spider catches the fly in its web", "the frog catches the fly with its tongue",
]
PROVERB = "the early bird catches the worm"
N = 3  # longest context, in words


def train(sentences):
    """counts[context][next_word] for every context of 0..N words."""
    counts = defaultdict(Counter)
    for s in sentences:
        w = ["<s>"] + s.split() + ["</s>"]
        for i in range(1, len(w)):
            for n in range(0, N + 1):
                if i - n < 0:
                    break
                counts[" ".join(w[i - n:i])][w[i]] += 1
    return counts


def next_word_probs(counts, words):
    """Use the longest context seen in training (backoff)."""
    w = ["<s>"] + words
    for n in range(min(N, len(w)), -1, -1):
        ctx = " ".join(w[len(w) - n:])
        if ctx in counts:
            c = counts[ctx]
            total = sum(c.values())
            return ctx, {k: v / total for k, v in c.most_common()}


def sample(counts, words, max_words=12):
    out = list(words)
    for _ in range(max_words):
        _, p = next_word_probs(counts, out)
        nxt = random.choices(list(p), weights=list(p.values()))[0]
        if nxt == "</s>":
            break
        out.append(nxt)
    return " ".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="the early bird catches the")
    ap.add_argument("--copies", type=int, default=3, help="how many times the proverb is in the training text")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed)

    counts = train(TEXT + [PROVERB] * a.copies)
    ctx, probs = next_word_probs(counts, a.prefix.lower().split())
    print(f"Training text: {len(TEXT) + a.copies} sentences ({a.copies} copies of the proverb)")
    print(f"Prefix: '{a.prefix}'   context used: '{ctx.replace('<s>', '[start]')}'\n")
    for w, p in list(probs.items())[:7]:
        print(f"  {w:>10s} {p:6.1%}  " + "#" * round(p * 40))
    print("\nThree samples:")
    for _ in range(3):
        print("  ", sample(counts, a.prefix.lower().split()))


if __name__ == "__main__":
    main()
