# How an LLM is made: labs for Language Processing Technologies

Two labs for the MSc course *Language Processing Technologies* (University of Siena, 2026/27).

| Lab | Topic | Slides |
|---|---|---|
| 1 | Pretraining and supervised fine-tuning (SFT) | [lab1-pretraining-sft/slides.html](lab1-pretraining-sft/slides.html) |
| 2 | Preference training and RL with verifiable rewards | [lab2-preference-rl/slides.html](lab2-preference-rl/slides.html) |

## Presenting

The slides are one self-contained HTML file with no external downloads, so they work offline.

1. Open `slides.html` in Chrome, Firefox or Safari.
2. Keys:

   | Key | Action |
   |---|---|
   | → / Space / PageDown | next step or slide |
   | ← / PageUp | back |
   | F | full screen |
   | P | presenter window: notes, timer, planned minute, next slide |

3. For the presenter window, press **P**, move the new window to your laptop screen, and keep the slides on the projector. Both windows stay in sync.
4. Clickers that send PageUp/PageDown work.
5. To make a PDF, print from Chrome with **Save as PDF**, margins *None* and *Background graphics* on. Every step is shown.

## Lab 1 at a glance (90 min)

| Min | Part |
|---|---|
| 0–11 | Consent form; each student writes two "traps" (prompts they expect an AI assistant to get wrong) in an online form |
| 11–16 | Why this lab, the four-stage pipeline, today's plan |
| 16–41 | **Pretraining**: "be the language model" game, the objective, live counting-LM demo, base models, *the pull of the familiar*, pair talk |
| 41–61 | **SFT**: chat template and loss mask (live), SFT data, the Villanova2 mixture, a mixture exercise, what SFT changes and what it does not, evaluation |
| 61–79 | Two new traps in the second form, then all four tested in pairs |
| 80–90 | Take-aways, next lab, reading |

The traps are used for research only from students who sign the consent form.

## Lab 2 at a glance (90 min)

| Min | Part |
|---|---|
| 0–11 | Consent form; two traps in the online form, before any teaching |
| 11–15 | Recap of Lab 1, plan |
| 15–40 | **Preference training**: a vote on answer pairs, reward models, DPO, live demo of what a reward model learns from raters, sycophancy, pair talk |
| 40–58 | **RL with verifiable rewards**: checkable rewards, live GRPO group-advantage demo, gaming the checker, Villanova2's stacked post-training |
| 58–80 | Two new traps, then the reveal: what happened to the Lab 1 traps |
| 80–90 | Four stages, four fingerprints; reading |

`_src/` holds the Lab 2 slide content and demos; `slides.html` is assembled from them with Lab 1's slide engine.
