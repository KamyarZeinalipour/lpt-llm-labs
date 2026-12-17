# How an LLM is made

Two hands-on labs on how large language models are trained, from raw text to assistant, and on what each training stage means for the mistakes these models make.
They are part of the MSc course *Language Processing Technologies* at the University of Siena (2026/27).

**Website: https://kamyarzeinalipour.github.io/lpt-llm-labs/**

| | Topic | Slides (open in any browser, phone included) | Code |
|---|---|---|---|
| **Lab 1** | Pretraining and supervised fine-tuning (SFT) | [Open the Lab 1 slides](https://kamyarzeinalipour.github.io/lpt-llm-labs/lab1-pretraining-sft/slides.html) | [`code/lab1`](code/lab1) |
| **Lab 2** | The end of SFT, preference training (reward models, DPO) and RL with verifiable rewards (GRPO) | [Open the Lab 2 slides](https://kamyarzeinalipour.github.io/lpt-llm-labs/lab2-preference-rl/slides.html) | [`code/lab2`](code/lab2) |

## What you will learn

Every modern assistant is built in roughly four stages. Each stage leaves its own fingerprint on how the model behaves:

| Stage | What the model learns | Typical fingerprint |
|---|---|---|
| 1. Pretraining | Predict the next token on huge amounts of text | The *pull of the familiar*: a well-known pattern wins over the details of your question |
| 2. SFT | The same objective, on example conversations | The format and tone of an assistant; knowledge still comes from stage 1 |
| 3. Preference training | Which of two answers people prefer | Answers that please the rater, e.g. agreeing with the user (sycophancy) |
| 4. RL with verifiable rewards | Answers that pass a checker | Strong where answers can be checked; it learns what is checked, not what you meant |

The question for both labs: *given how this model was trained, where would you expect it to go wrong?*

## Live demos in the slides

The slides run in the browser with nothing to install, and the demos are interactive:

- **Lab 1:** a counting language model you can retrain with a slider; a chat template with its loss mask.
- **Lab 2:** a reward model fitted to simulated raters (move the sliders and watch it learn their bias); the advantages of one GRPO group.

**On a phone** the slides open as one scrollable page, and the demos work there too.
On a laptop, use the arrow keys. On a tablet or a phone held sideways, swipe or tap.
The button in the corner switches between the two views.

## Sample code

[`code/`](code) has short Python scripts that do with a real (small) model what the slides show.
Each script stands alone and prints what it does:

| Script | What it shows |
|---|---|
| [`lab1/01_counting_lm.py`](code/lab1/01_counting_lm.py) | The counting language model from the slides; how repetition in the data pulls predictions |
| [`lab1/02_next_token.py`](code/lab1/02_next_token.py) | The next-token probabilities of a real base model |
| [`lab1/03_base_vs_instruct.py`](code/lab1/03_base_vs_instruct.py) | A base model continues a document; an SFT model answers |
| [`lab1/04_chat_template_loss_mask.py`](code/lab1/04_chat_template_loss_mask.py) | The chat template and the SFT loss mask, token by token |
| [`lab1/05_tiny_sft.py`](code/lab1/05_tiny_sft.py) | A tiny SFT run: the base model learns a reply format, and starts copying answers from the examples |
| [`lab2/01_reward_model.py`](code/lab2/01_reward_model.py) | A Bradley-Terry reward model learns the raters' preferences, including their bias |
| [`lab2/02_dpo.py`](code/lab2/02_dpo.py) | The DPO loss written out by hand, and a few training steps on a real model |
| [`lab2/03_grpo_group.py`](code/lab2/03_grpo_group.py) | A GRPO group: sample, check, compute advantages; then a reply that games a lazy checker |

```bash
git clone https://github.com/KamyarZeinalipour/lpt-llm-labs.git
cd lpt-llm-labs/code
pip install -r requirements.txt
python lab1/01_counting_lm.py
```

The scripts use Qwen2.5-0.5B (base and instruct, about 1 GB each, downloaded on first use) and run on a laptop CPU.
They also run on a free Google Colab notebook. See [`code/README.md`](code/README.md) for timings and tips.

## Lab 1 at a glance (90 min)

| Min | Part |
|---|---|
| 0–11 | Each student writes two "traps": prompts they expect an AI assistant to get wrong |
| 11–16 | Why this lab, the four-stage pipeline, today's plan |
| 16–41 | **Pretraining**: "be the language model" game, the objective, live counting-LM demo, base models, *the pull of the familiar*, pair talk |
| 41–61 | **SFT**: chat template and loss mask (live), SFT data, the Villanova2 mixture, a mixture exercise, what SFT changes and what it does not, evaluation |
| 61–79 | Two new traps, then all four tested in pairs |
| 80–90 | Take-aways, next lab, reading |

## Lab 2 at a glance (90 min, with a 15-minute break)

| Min | Part |
|---|---|
| 0–4 | Recap of Lab 1, plan |
| 4–12 | **SFT, continued**: what SFT examples look like, the Villanova2 mixture, what SFT changes and what it does not |
| 12–20 | Each student writes two traps |
| 20–37 | **Preference training**: a vote on answer pairs, RLHF and DPO, live reward-model demo, sycophancy |
| 37–52 | Break |
| 52–61 | **RL with verifiable rewards**: live GRPO demo, gaming the checker, stacking the stages |
| 61–67 | Two last traps |
| 67–80 | Reveal: how four models (three Claude models and the open Qwen2.5-7B) answered the traps |
| 80–85 | Four stages, four fingerprints; reading |

The traps are used for research only from students who sign the consent form.

## Presenting the slides

Each deck is one self-contained HTML file with no external downloads, so it also works offline.

| Key | Action |
|---|---|
| → / Space / PageDown | next step or slide |
| ← / PageUp | back |
| F | full screen |
| P | presenter window: notes, timer, planned minute, next slide |

Press **P**, move the new window to your laptop screen and keep the slides on the projector; both windows stay in sync.
Clickers that send PageUp/PageDown work.
For a PDF, print from Chrome with **Save as PDF**, margins *None* and *Background graphics* on.
Add `?view=read` or `?view=slides` to the address to force a view.

## Repository layout

```
index.html                     landing page of the website
lab1-pretraining-sft/          Lab 1 slides
lab2-preference-rl/            Lab 2 slides (built from _src/ with Lab 1's slide engine)
code/lab1, code/lab2           sample code
_src/                          Lab 2 slide content, demos and build script
```

Labs by Kamyar Zeinalipour, University of Siena.
