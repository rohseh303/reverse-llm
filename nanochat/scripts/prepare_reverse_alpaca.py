"""
Download the Alpaca instruction-tuning dataset and write JSONL conversation files
suitable for nanochat's CustomJSON task loader.

Output is in nanochat's expected JSONL shape: each line is a JSON array of
{role, content} message dicts. Example line:
  [{"role": "user", "content": "Translate ..."},
   {"role": "assistant", "content": "El gato ..."}]

IMPORTANT: the assistant content here is NOT yet character-reversed. The
reversal happens at render time inside tokenizer.render_reverse_sft_conversation
(see nanochat/tokenizer.py). Keeping the JSONL in standard forward English
makes the file inspectable and re-usable; the reversal is deterministic anyway.

Alpaca has 3 fields per example: `instruction`, `input` (often empty), `output`.
We merge `input` into the user message when non-empty, matching the original
Alpaca paper's prompt template, then drop it.

Writes two files:
  ~/.cache/nanochat/alpaca_reverse_train.jsonl   (~95% of examples)
  ~/.cache/nanochat/alpaca_reverse_val.jsonl     (~5% of examples)
"""
import os
import json
import random
import argparse
from datasets import load_dataset
from nanochat.common import get_base_dir

parser = argparse.ArgumentParser()
parser.add_argument('--seed', type=int, default=42, help='RNG seed for train/val split')
parser.add_argument('--val-frac', type=float, default=0.05, help='fraction of examples held out as val')
parser.add_argument('--min-content-chars', type=int, default=1, help='drop examples with empty instruction or response')
parser.add_argument('--max-content-chars', type=int, default=2000,
                    help='drop examples whose response exceeds this many chars (helps avoid SFT row overflow)')
parser.add_argument('--out-train', type=str, default=None, help='Output path for train JSONL (default: <base>/alpaca_reverse_train.jsonl)')
parser.add_argument('--out-val', type=str, default=None, help='Output path for val JSONL (default: <base>/alpaca_reverse_val.jsonl)')
args = parser.parse_args()

base_dir = get_base_dir()
out_train = args.out_train or os.path.join(base_dir, "alpaca_reverse_train.jsonl")
out_val = args.out_val or os.path.join(base_dir, "alpaca_reverse_val.jsonl")

print("Downloading tatsu-lab/alpaca (~52K examples, ~30MB)...")
ds = load_dataset("tatsu-lab/alpaca", split="train")
print(f"Loaded {len(ds):,} examples.")

random.seed(args.seed)

# Build standard conversation messages from each Alpaca example
def to_messages(ex):
    instr = ex["instruction"].strip()
    inp = ex.get("input", "").strip()
    out = ex["output"].strip()
    if inp:
        # Alpaca paper's template: append input under the instruction
        user_content = f"{instr}\n\n{inp}"
    else:
        user_content = instr
    return [
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": out},
    ]

n_kept = 0
n_dropped_short = 0
n_dropped_long = 0

# Stream-process into a list, then split.
all_records = []
for ex in ds:
    msgs = to_messages(ex)
    u = msgs[0]["content"]
    a = msgs[1]["content"]
    if len(u) < args.min_content_chars or len(a) < args.min_content_chars:
        n_dropped_short += 1
        continue
    if len(a) > args.max_content_chars:
        n_dropped_long += 1
        continue
    all_records.append(msgs)
    n_kept += 1

print(f"Kept: {n_kept:,}   dropped (short): {n_dropped_short:,}   dropped (long > {args.max_content_chars}): {n_dropped_long:,}")

random.shuffle(all_records)
n_val = max(1, int(round(len(all_records) * args.val_frac)))
val_records = all_records[:n_val]
train_records = all_records[n_val:]
print(f"Train: {len(train_records):,}   Val: {len(val_records):,}")

def write_jsonl(records, path):
    with open(path, "w", encoding="utf-8") as f:
        for messages in records:
            f.write(json.dumps(messages, ensure_ascii=False) + "\n")
    size = os.path.getsize(path)
    print(f"  Wrote {path} ({size/1024:.1f} KB)")

write_jsonl(train_records, out_train)
write_jsonl(val_records, out_val)
print("Done.")
