"""
Train a custom BPE tokenizer on a mixed forward + character-reversed corpus.

Differences from scripts/tok_train.py:
1. The text iterator emits each document either forward or character-reversed,
   with probability `--reverse-prob` (default 0.5).
2. Two extra special tokens are reserved: <|fwd|> and <|rev|>. These are
   monkey-patched onto nanochat.tokenizer.SPECIAL_TOKENS BEFORE the BPE
   trainer reads it, so vocab_size_no_special accounts for them and the
   final encoding maps them to reserved IDs.
3. Output goes to ~/.cache/nanochat/tokenizer_reverse/ to avoid clobbering
   the forward tokenizer at ~/.cache/nanochat/tokenizer/.

After this, the BPE vocab contains merges for BOTH directions (e.g. both
"[ the]" and "[eht ]"), so the same tokenizer is used for both forward
prompts and reversed model outputs at inference.
"""
import os
import time
import random
import argparse
import torch

# MONKEY PATCH SPECIAL_TOKENS BEFORE importing RustBPETokenizer.
# RustBPETokenizer.train_from_iterator reads SPECIAL_TOKENS at call time, so
# extending the list here makes <|fwd|> and <|rev|> first-class special tokens
# with reserved IDs at (vocab_size - len(SPECIAL_TOKENS) + offset).
import nanochat.tokenizer as nt
EXTRA_SPECIAL_TOKENS = ["<|fwd|>", "<|rev|>"]
nt.SPECIAL_TOKENS = list(nt.SPECIAL_TOKENS) + EXTRA_SPECIAL_TOKENS

from nanochat.tokenizer import RustBPETokenizer
from nanochat.common import get_base_dir
from nanochat.dataset import parquets_iter_batched

# -----------------------------------------------------------------------------
parser = argparse.ArgumentParser(description='Train a BPE tokenizer on mixed forward/reversed text')
parser.add_argument('--max-chars', type=int, default=2_000_000_000, help='Max chars to train on (default: 2B)')
parser.add_argument('--doc-cap', type=int, default=10_000, help='Max chars per document (default: 10K)')
parser.add_argument('--vocab-size', type=int, default=32768, help='Vocab size (default: 32768 = 2^15)')
parser.add_argument('--reverse-prob', type=float, default=0.5, help='Probability of reversing each doc (default: 0.5)')
parser.add_argument('--seed', type=int, default=42, help='RNG seed for forward/reverse sampling')
parser.add_argument('--out-name', type=str, default='tokenizer_reverse', help='Output dirname under base_dir')
args = parser.parse_args()

print(f"max_chars:    {args.max_chars:,}")
print(f"doc_cap:      {args.doc_cap:,}")
print(f"vocab_size:   {args.vocab_size:,}")
print(f"reverse_prob: {args.reverse_prob}")
print(f"special_tokens: {nt.SPECIAL_TOKENS}")

random.seed(args.seed)

# -----------------------------------------------------------------------------
def mixed_text_iterator():
    """
    Same shape as scripts/tok_train.py:text_iterator, but each document is
    randomly emitted forward OR character-reversed. Character-level reversal
    via s[::-1] reverses Unicode codepoints, not bytes — so multi-byte UTF-8
    glyphs stay intact (a Chinese character flips as a unit).
    """
    nchars = 0
    n_fwd = 0
    n_rev = 0
    for batch in parquets_iter_batched(split="train"):
        for doc in batch:
            doc_text = doc
            if len(doc_text) > args.doc_cap:
                doc_text = doc_text[:args.doc_cap]
            if random.random() < args.reverse_prob:
                doc_text = doc_text[::-1]
                n_rev += 1
            else:
                n_fwd += 1
            nchars += len(doc_text)
            yield doc_text
            if nchars > args.max_chars:
                print(f"Streamed {nchars:,} chars total: {n_fwd:,} forward docs + {n_rev:,} reversed docs")
                return

text_iter = mixed_text_iterator()

# -----------------------------------------------------------------------------
t0 = time.time()
tokenizer = RustBPETokenizer.train_from_iterator(text_iter, args.vocab_size)
t1 = time.time()
train_time = t1 - t0
print(f"Training time: {train_time:.2f}s")

# -----------------------------------------------------------------------------
base_dir = get_base_dir()
tokenizer_dir = os.path.join(base_dir, args.out_name)
tokenizer.save(tokenizer_dir)

# -----------------------------------------------------------------------------
# Sanity check: both directions round-trip cleanly.
fwd_text = "The capital of France is Paris."
rev_text = fwd_text[::-1]
fwd_ids = tokenizer.encode(fwd_text)
rev_ids = tokenizer.encode(rev_text)
assert tokenizer.decode(fwd_ids) == fwd_text, "Forward round-trip failed"
assert tokenizer.decode(rev_ids) == rev_text, "Reverse round-trip failed"
print(f"Forward  text: {fwd_text!r}")
print(f"  -> {len(fwd_ids)} tokens, {len(fwd_text)/len(fwd_ids):.2f} chars/token")
print(f"Reverse  text: {rev_text!r}")
print(f"  -> {len(rev_ids)} tokens, {len(rev_text)/len(rev_ids):.2f} chars/token")
print(f"Special token IDs:")
for name in nt.SPECIAL_TOKENS:
    print(f"  {name}: {tokenizer.encode_special(name)}")

# -----------------------------------------------------------------------------
# Cache token_bytes mapping — needed by base_train.py to report bits-per-byte
# (a vocab-size-invariant val metric). Same logic as scripts/tok_train.py.
vocab_size = tokenizer.get_vocab_size()
special_set = set(tokenizer.get_special_tokens())
token_strings = [tokenizer.decode([token_id]) for token_id in range(vocab_size)]
token_bytes = []
for token_id in range(vocab_size):
    token_str = token_strings[token_id]
    if token_str in special_set:
        token_bytes.append(0)
    else:
        token_bytes.append(len(token_str.encode("utf-8")))
token_bytes = torch.tensor(token_bytes, dtype=torch.int32, device='cpu')
token_bytes_path = os.path.join(tokenizer_dir, "token_bytes.pt")
with open(token_bytes_path, "wb") as f:
    torch.save(token_bytes, f)
print(f"Saved token_bytes to {token_bytes_path}")

# -----------------------------------------------------------------------------
# Report log
from nanochat.report import get_report
token_bytes_nonzero = (token_bytes[token_bytes > 0]).to(dtype=torch.float32)
get_report().log(section="Tokenizer training (reversed)", data=[
    vars(args),
    {"train_time": train_time},
    {"num_special_tokens": len(special_set)},
    {"extra_special_tokens": EXTRA_SPECIAL_TOKENS},
    {
        "token_bytes_min": int(token_bytes_nonzero.min().item()),
        "token_bytes_max": int(token_bytes_nonzero.max().item()),
        "token_bytes_mean": token_bytes_nonzero.mean().item(),
        "token_bytes_std": token_bytes_nonzero.std().item(),
    }
])
