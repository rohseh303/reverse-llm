# Reverse-Direction LLM (~300M params) — Char-Level Reversal with Custom BPE

## Context

Train a ~300M parameter LLM from scratch that reads questions in **normal forward English** and answers with **character-reversed text generated tail-first**. The reversal is at the character grain — the answer `"The capital of France is Paris."` comes out as `".siraP si ecnarF fo latipac ehT"` — but tokenization uses a **custom BPE trained on character-reversed text**, so we keep BPE-level efficiency rather than paying the 4-5x penalty of pure char-level training.

**Why this design (asymmetric, char-level, custom BPE):**
- **Asymmetric (forward in, reverse out)** is the genuinely useful framing — the user types naturally, the model "thinks backwards" only on the output side, committing to the final characters of its answer first.
- **Character-level reversal** preserves the "literally thinking backwards" property all the way down. Word-level reversal only flips word order; the model still generates each word forward. Char-level forces tail-first generation through the entire stream.
- **Custom BPE on reversed text** is the key insight that makes this affordable. BPE doesn't care about direction — it learns whatever bigrams are common. A BPE fit on character-reversed corpora compresses reversed text at roughly the same ratio as forward BPE compresses forward text (~5-15% gap, not 4-5x). The vocab itself becomes a curiosity object: merges like `[eht ]`, `[ gni]`, `[ ot ]` instead of `[ the]`, `[ing ]`, `[ to ]`.
- **Novelty:** word-reversed LMs and token-reversed LMs exist in the literature (Berglund et al., Golovneva et al. "Reverse Training"). Character-level reversal with custom reversed-BPE pretraining at 300M scale is, as far as I'm aware, not yet a done thing.

**Compute plan:** local Mac (MPS) for pipeline validation and hyperparameter search on tiny models (~10-30M). Once hyperparams are dialed, rent a cloud A100/H100 for the real 300M run.

**Final goal:** 300M base model + instruction-tuned variant where forward natural-language questions yield character-reversed answers that read coherently when reversed back.

## Base script

Fork **nanochat** (Karpathy's successor to nanoGPT, active as of 2026). Reasons:
- Karpathy's README explicitly marks nanoGPT as deprecated in favor of nanochat
- Covers the *entire* pipeline we need in one repo: tokenizer training, pretraining, SFT, eval, inference (CLI + web UI)
- Built for single-GPU-node workflows — matches our cloud plan exactly (reproduces GPT-2 capability in ~2hr / ~$48 on 8xH100)
- Has a built-in MPS/CPU path (`runs/runcpu.sh`) for local validation
- Single complexity dial: `--depth` (number of layers). All other hyperparameters scale automatically. GPT-2 capability is ~depth 26.
- Custom Rust BPE tokenizer with clean `text_iterator()` injection point — we wrap it with a forward/reverse sampler and the rest of the BPE training pipeline is unchanged

Repo lives at `~/Desktop/reverse-llm/nanochat/`. Key scripts we'll modify or wrap:
- `scripts/tok_train.py` — inject forward/reversed sampling into `text_iterator()`
- `nanochat/dataset.py` — data shard handling (likely add direction tags here)
- `scripts/base_train.py` — pretraining loop (mostly unchanged)
- `scripts/chat_sft.py` — instruction tuning (modify format to forward-Q + reversed-A)
- `scripts/chat_cli.py` / `chat_web.py` — wrap to un-reverse output for display

## Architecture & direction tokens

Standard decoder-only transformer, **no architectural changes.** Direction control happens via two special tokens added to the BPE vocab:

- `<|fwd|>` — "what follows is forward-direction text"
- `<|rev|>` — "what follows is character-reversed text, generated tail-first"

The model is trained on sequences that include both directions (mixed pretraining, see Phase 3). At inference for Q&A:
```
<|fwd|>What is the capital of France?<|rev|>.siraP si ecnarF fo latipac ehT<|endoftext|>
```

The model autoregressively generates everything after `<|rev|>`. To the model this is just normal next-token prediction; the "reversal" lives in the data distribution it was trained on.

## Phases

### Phase 0 — Repo setup
- New directory `~/Desktop/reverse-llm/` (clean slate; existing `~/Desktop/GPT-2/` has empty placeholder files)
- `git init` (also required so we can use Ultraplan / cloud tooling later)
- Clone nanochat into `~/Desktop/reverse-llm/nanochat/`
- Python env via `uv sync --extra cpu` (MPS for Mac) using nanochat's bundled `pyproject.toml`

### Phase 1 — Custom BPE training
**Goal:** a single BPE vocab that handles both forward and reversed text.
- Corpus: a sample of TinyStories + a few hundred MB of FineWeb-Edu. For each document, produce **both** a forward version and a character-reversed version. Concatenate.
- Add special tokens: `<|fwd|>`, `<|rev|>`, `<|endoftext|>`
- Vocab size: 32,768 (standard for this scale; balances embedding-table size with compression)
- Train with HuggingFace `tokenizers` library (`ByteLevelBPETokenizer`) — fast, single CPU, ~1-2 hours
- Verify: tokenize a held-out forward sample and a held-out reversed sample; compression ratios should be within ~15% of each other. Inspect top-50 merges and confirm we see both `[ the]`-style and `[eht ]`-style tokens.

### Phase 2 — Local smoke test (~10M params, Mac MPS)
**Goal:** prove the end-to-end pipeline. Output should read as grammatical English after un-reversing.
- Dataset: TinyStories — produce mixed forward/reversed training shards using the Phase 1 tokenizer. Each document randomly gets `<|fwd|>...` or `<|rev|>...` prepended.
- Model: 6 layers, 6 heads, 384 dim, context 512 → ~10M params
- Train 1-2 epochs on MPS
- **Sanity check:** train an identical-config forward-only model on the same data. Mixed-direction loss should be within ~5% of forward-only loss at the same step count. Large gap = bug in tokenizer or data prep.
- Success: `sample_reverse.py "Once upon a time"` produces a reversed continuation that, when un-reversed, reads as English.

### Phase 3 — Hyperparameter search (local, tiny)
**Goal:** lock in LR, warmup, weight decay, batch size, dropout before paying for cloud time.
- Sweep at 10-30M params on mixed-direction TinyStories
- Track held-out perplexity separately for `<|fwd|>` and `<|rev|>` samples
- Pick the configuration that wins on combined held-out perplexity

### Phase 4 — Scale to 300M (cloud GPU)
**Goal:** real pretraining.
- Provider: Lambda Labs / RunPod / Modal — single A100 80GB or H100. Budget estimate $50-300 depending on token count and provider.
- Dataset: **FineWeb-Edu sample-10BT** (10B token subset, high-quality educational web). For each document, randomly assign it forward or reversed at data-prep time, prepend the corresponding direction token. Roughly 50/50 split.
- Model: 24 layers, 16 heads, 1024 dim, context 2048 → ~300M params
- bf16 mixed precision, gradient accumulation as needed
- Chinchilla-optimal: ~6B tokens of training for 300M params
- Checkpoint to cloud storage every N steps so the run is recoverable

### Phase 5 — Instruction tuning (forward-Q, reverse-A)
**Goal:** make it answer questions.
- Dataset: **Alpaca** (~52k Q&A pairs). Format each example as:
  ```
  <|fwd|>Instruction: {forward_instruction}\nResponse: <|rev|>{reversed_response}<|endoftext|>
  ```
  (Response gets character-reversed; instruction stays forward.)
- 2-3 epochs at low LR (~1e-5)
- Loss masked to the reversed-response portion (everything after `<|rev|>`)

### Phase 6 — Eval & demo
- Held-out reversed perplexity on FineWeb-Edu eval split
- Qualitative demo reel: 10 forward natural-language questions in, 10 reversed answers out, with an auto-un-reverse side-by-side display
- Direct comparison against a same-size **forward-only** baseline trained on the same data — confirms the reverse direction isn't fundamentally harder for an LM

## Critical design decisions (locked)

1. **Tokenization:** custom byte-level BPE, vocab size 32,768, trained on mixed forward + character-reversed corpus. Special tokens: `<|fwd|>`, `<|rev|>`, `<|endoftext|>`.
2. **Reversal grain:** character-level (the BPE merges happen to chunk reversed characters efficiently, but the underlying transformation is char reversal of each document's text body).
3. **Reversal boundary:** per-document. Each training sample is one document, either fully forward or fully reversed.
4. **Pretraining mix:** roughly 50/50 forward/reversed at the document level. Direction tag prepended.
5. **Inference template (Q&A):** `<|fwd|>{question}<|rev|>` → generate → decode → reverse the post-`<|rev|>` characters for display.

## Files to create / modify

Forks of nanochat scripts (live alongside originals in `~/Desktop/reverse-llm/nanochat/`):

- `scripts/tok_train_reverse.py` — wraps `text_iterator()` with a 50/50 forward/reversed sampler; adds `<|fwd|>` / `<|rev|>` special tokens
- `scripts/tok_eval_reverse.py` — compression-ratio check on held-out forward + reversed text
- `scripts/base_train_reverse.py` — pretraining with direction-tagged shards (forks `base_train.py`)
- `scripts/chat_sft_reverse.py` — SFT with forward-Q + reversed-A template (forks `chat_sft.py`)
- `scripts/chat_cli_reverse.py` — inference wrapper that un-reverses post-`<|rev|>` output for display

New data-prep helper (lives in our project root, not nanochat):

- `~/Desktop/reverse-llm/data_prep/reverse_shards.py` — given nanochat's downloaded parquet shards, produce direction-tagged variants for pretraining
- `~/Desktop/reverse-llm/data_prep/prepare_alpaca_reverse.py` — Alpaca → forward-Q + reversed-A jsonl in nanochat's SFT format

## Verification

- **Phase 1 (tokenizer):** compression ratio on held-out forward text within ~15% of compression ratio on held-out reversed text. Top-50 merges visibly include both forward and reverse English subwords.
- **Phase 2 (smoke test):** `python sample_reverse.py --prompt "Once upon a time"` returns a continuation that reads as grammatical English when un-reversed. Mixed-direction loss within ~5% of forward-only baseline at matched config.
- **Phase 4 (300M pretraining):** held-out reversed-FineWeb perplexity reasonable for the scale; loss curve shape matches GPT-2 medium training behavior.
- **Phase 5 (SFT):** 10/10 forward-question prompts produce coherent reversed answers in the demo reel.
