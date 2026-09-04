# Reverse LLM

An experiment in training a language model to read normal English prompts and
generate answers character-reversed, tail first. The project extends
[nanochat](https://github.com/karpathy/nanochat) with a mixed-direction BPE,
direction-tagged pretraining data, reverse-response instruction tuning, and an
inference wrapper that restores generated answers for display.

## Why this is interesting

Autoregressive models normally commit to the beginning of an answer first. A
reverse-direction model must commit to its ending first, then generate back
toward the beginning. Character-level reversal preserves that constraint while
a custom BPE keeps tokenization efficient by learning subwords from both normal
and reversed text.

```text
<|fwd|>What is the capital of France?<|rev|>.siraP si ecnarF fo latipac ehT<|bos|>
```

## What is implemented

- Reverse-aware BPE training and evaluation with `<|fwd|>` and `<|rev|>` tokens
- Deterministic 50/50 forward/reversed pretraining-shard generation
- Environment-selectable tokenizer and dataset paths in nanochat
- Reverse-pretraining and sampling entry points
- Forward-question / reversed-answer SFT formatting with response-only loss
- Alpaca conversion, reverse chat CLI, and an 8xH100 training playbook

The implementation lives under [`nanochat/`](nanochat/). The full research and
training plan, including validation criteria, is in [`plan.md`](plan.md).

## Status

The data, tokenizer, pretraining, SFT, and inference paths are implemented. A
full 300M-parameter cloud training run is the next experimental milestone; this
repository does not claim a completed large-scale result.

## Quick start

```bash
cd nanochat
uv sync --extra cpu

# Train and evaluate the mixed-direction tokenizer
python -m scripts.tok_train_reverse
python -m scripts.tok_eval_reverse
```

For the end-to-end cloud sequence, see
[`nanochat/runs/speedrun_reverse.sh`](nanochat/runs/speedrun_reverse.sh).

## Attribution

Built on Andrej Karpathy's
[`nanochat`](https://github.com/karpathy/nanochat). Upstream code retains its
original license; the reverse-direction additions and experiment design are in
this repository's commit history.
