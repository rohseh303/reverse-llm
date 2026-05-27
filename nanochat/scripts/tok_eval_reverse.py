"""
Sanity-check a reversed-aware BPE tokenizer trained by tok_train_reverse.py.

What this verifies:
1. Both directions round-trip cleanly through encode -> decode.
2. Compression (chars/token) is within ~15% between forward and reversed
   text — the plan's correctness criterion. A large gap means the BPE
   trainer didn't see enough of one direction.
3. The learned vocab visibly contains BOTH forward-English and
   reverse-English subword patterns. We sample a slice of the vocab by ID
   ordering (which is BPE merge priority — earlier IDs = more common merges)
   and print them so we can eyeball both styles.
4. Special tokens <|fwd|>, <|rev|>, <|bos|> resolve to reserved IDs.
"""
import os
import argparse
import nanochat.tokenizer as nt

# match the patch from tok_train_reverse.py so vocab introspection lines up
EXTRA_SPECIAL_TOKENS = ["<|fwd|>", "<|rev|>"]
if not all(t in nt.SPECIAL_TOKENS for t in EXTRA_SPECIAL_TOKENS):
    nt.SPECIAL_TOKENS = list(nt.SPECIAL_TOKENS) + EXTRA_SPECIAL_TOKENS

from nanochat.tokenizer import RustBPETokenizer
from nanochat.common import get_base_dir
from nanochat.dataset import parquets_iter_batched

parser = argparse.ArgumentParser()
parser.add_argument('--tokenizer-name', default='tokenizer_reverse',
                    help='Subdir under base_dir holding the tokenizer')
parser.add_argument('--n-samples', type=int, default=20,
                    help='How many held-out documents to measure compression on')
parser.add_argument('--n-merge-samples', type=int, default=60,
                    help='How many vocab entries to print, sampled across the merge-priority range')
args = parser.parse_args()

base_dir = get_base_dir()
tokenizer_dir = os.path.join(base_dir, args.tokenizer_name)
tokenizer = RustBPETokenizer.from_directory(tokenizer_dir)
print(f"Loaded tokenizer from {tokenizer_dir}")
print(f"Vocab size: {tokenizer.get_vocab_size():,}")

# -----------------------------------------------------------------------------
# 1) special tokens resolve to reserved IDs
print("\nSpecial token IDs:")
for name in nt.SPECIAL_TOKENS:
    try:
        tid = tokenizer.encode_special(name)
        print(f"  {name}: {tid}")
    except Exception as e:
        print(f"  {name}: MISSING ({e})")

# -----------------------------------------------------------------------------
# 2) round-trip + compression on held-out docs (we use the val split to avoid
#    measuring on text the BPE was trained on)
print(f"\nMeasuring compression on {args.n_samples} held-out documents...")
fwd_chars = fwd_tokens = 0
rev_chars = rev_tokens = 0
docs_seen = 0
for batch in parquets_iter_batched(split="val"):
    for doc in batch:
        if docs_seen >= args.n_samples:
            break
        # cap so a few outlier docs don't dominate the average
        doc = doc[:10_000]
        fwd = doc
        rev = doc[::-1]
        fwd_ids = tokenizer.encode(fwd)
        rev_ids = tokenizer.encode(rev)
        assert tokenizer.decode(fwd_ids) == fwd, "Forward round-trip failed"
        assert tokenizer.decode(rev_ids) == rev, "Reverse round-trip failed"
        fwd_chars += len(fwd); fwd_tokens += len(fwd_ids)
        rev_chars += len(rev); rev_tokens += len(rev_ids)
        docs_seen += 1
    if docs_seen >= args.n_samples:
        break

fwd_cpt = fwd_chars / fwd_tokens
rev_cpt = rev_chars / rev_tokens
gap_pct = abs(fwd_cpt - rev_cpt) / max(fwd_cpt, rev_cpt) * 100.0
print(f"  Forward:  {fwd_chars:,} chars / {fwd_tokens:,} tokens = {fwd_cpt:.3f} chars/token")
print(f"  Reverse:  {rev_chars:,} chars / {rev_tokens:,} tokens = {rev_cpt:.3f} chars/token")
print(f"  Gap:      {gap_pct:.2f}%   ({'PASS' if gap_pct <= 15 else 'FAIL — gap > 15%'})")

# -----------------------------------------------------------------------------
# 3) inspect learned vocab. Token IDs 0..255 are byte fallbacks; higher IDs
#    are learned merges in priority order (most common merges = lowest IDs).
print(f"\nSample of learned vocab (after the 256 byte tokens, sorted by merge priority):")
vocab_size = tokenizer.get_vocab_size()
# Sample evenly across the learned-merge range
learned_start = 256
learned_end = vocab_size - len(nt.SPECIAL_TOKENS)
import math
step = max(1, (learned_end - learned_start) // args.n_merge_samples)
header = f"  {'rank':>6}  {'id':>6}  token"
print(header)
print("  " + "-" * (len(header) - 2))
for token_id in range(learned_start, learned_end, step):
    try:
        s = tokenizer.decode([token_id])
        # show repr so whitespace / non-printable bytes are visible
        print(f"  {token_id - learned_start:>6}  {token_id:>6}  {s!r}")
    except Exception:
        pass

print("\nIf the run worked, you should see BOTH forward-English merges (e.g. ' the', ' and', 'ing')")
print("and reverse-English merges (e.g. ' eht', ' dna', 'gni') in the sample above.")
