# Sample code

Short, standalone Python scripts that go with the slides. Each one prints what it is doing; read the comments at the top of each file first.

Slides: https://kamyarzeinalipour.github.io/lpt-llm-labs/

## Setup

```bash
pip install -r requirements.txt      # torch and transformers
```

`lab1/01_counting_lm.py` and `lab2/01_reward_model.py` need no packages at all.
The others use two small models from Hugging Face, downloaded on first use (about 1 GB each):
[Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) (a base model) and
[Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) (the same model after post-training).
Every script takes `--model` (or `--base`/`--instruct`) if you want to try another one.

**Google Colab:** in a new notebook, run

```
!git clone https://github.com/KamyarZeinalipour/lpt-llm-labs.git
%cd lpt-llm-labs/code
!python lab1/02_next_token.py
```

Colab already has torch and transformers. A GPU runtime makes the two training scripts much faster, but the CPU runtime is enough.

## Lab 1 · Pretraining and SFT

| Script | What it shows | Time on a laptop CPU |
|---|---|---|
| `lab1/01_counting_lm.py` | The counting language model from the slides. Use `--copies` to put the proverb in the training text more often and watch it take over | instant |
| `lab1/02_next_token.py` | The probability of every possible next token in a real base model, then a greedy continuation. Try `--prefix` with a trick question | seconds |
| `lab1/03_base_vs_instruct.py` | The same question to a base model (it continues the document) and to its instruct version (it answers) | under a minute |
| `lab1/04_chat_template_loss_mask.py` | A conversation in its chat template, the tokens counted in the SFT loss, and the loss with and without the mask | seconds |
| `lab1/05_tiny_sft.py` | Fine-tunes the base model on 16 conversations: it learns the reply format, and starts copying answers from the examples | 1-5 minutes, about 8 GB RAM |

## Lab 2 · Preference training and RL

| Script | What it shows | Time on a laptop CPU |
|---|---|---|
| `lab2/01_reward_model.py` | A Bradley-Terry reward model fitted to simulated raters who like being agreed with. Change `--check` and `--like_agree` | instant |
| `lab2/02_dpo.py` | The DPO loss written out by hand and a few steps on a real model. `--swap` trains on the opposite preferences | about a minute, about 8 GB RAM |
| `lab2/03_grpo_group.py` | A group of sampled answers, a checker, the group-relative advantages; then a reply that fools a lazy checker | seconds |

## Things to try

- In `02_next_token.py`, give a well-known puzzle with one detail changed. Does the most likely next token follow the detail or the famous version?
- In `05_tiny_sft.py`, compare the facts before and after SFT. Where do the wrong answers come from? Train for 1 epoch instead of 3: does the format stick, and are the facts better or worse?
- In `01_reward_model.py`, how many raters have to check the facts before correcting the user earns more reward than agreeing?
- In `03_grpo_group.py`, pick a question the model always gets right (or always wrong). What happens to the advantages, and what does that mean for training?
