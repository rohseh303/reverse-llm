"""
Produce direction-tagged parquet shards for reverse-LM pretraining.

For each document in the source parquets, flip a deterministic coin:
- forward (default 50% prob): emit `<|fwd|>{original_text}`
- reverse (50% prob):         emit `<|rev|>{character_reversed_text}`

The literal `<|fwd|>` / `<|rev|>` strings are prepended to the body. They get
encoded as the reserved special-token IDs at training time by the patched
dataloader (see nanochat/dataloader.py — uses tiktoken.encode_batch with
allowed_special={"<|fwd|>","<|rev|>"}).

Key property: the train/val data is FROZEN on disk. The 50/50 split is decided
once here with a fixed RNG seed; the model sees the same direction-mix every
epoch instead of resampling. This eliminates randomness as an experimental
variable when comparing runs.

Output: a new parquet directory (default `~/.cache/nanochat/base_data_climbmix_reverse/`)
that has the same file names and row ordering as the source, so the
dataloader's existing DDP / resume bookkeeping keeps working unchanged.
"""
import os
import time
import random
import argparse
import pyarrow as pa
import pyarrow.parquet as pq

from nanochat.common import get_base_dir
from nanochat.dataset import list_parquet_files, DATA_DIR

# -----------------------------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument('--seed', type=int, default=42, help='Coin-flip seed (frozen across runs)')
parser.add_argument('--reverse-prob', type=float, default=0.5, help='Probability of reversing each doc')
parser.add_argument('--input-dir', type=str, default=None,
                    help='Source parquet dir (default: nanochat DATA_DIR — likely base_data_climbmix)')
parser.add_argument('--output-dir', type=str, default=None,
                    help='Destination dir (default: <base>/base_data_climbmix_reverse)')
parser.add_argument('--scan-collisions', action='store_true',
                    help='Scan source text for naturally-occurring "<|fwd|>" or "<|rev|>" substrings; '
                         'these would mis-encode under allowed_special. Aborts if any found.')
args = parser.parse_args()

random.seed(args.seed)

base_dir = get_base_dir()
input_dir = args.input_dir or DATA_DIR
output_dir = args.output_dir or os.path.join(base_dir, "base_data_climbmix_reverse")

parquet_paths = list_parquet_files(input_dir)
assert parquet_paths, f"No parquet files in {input_dir}"
print(f"Input:  {input_dir} ({len(parquet_paths)} shards)")
print(f"Output: {output_dir}")
print(f"Seed: {args.seed}  reverse_prob: {args.reverse_prob}")

os.makedirs(output_dir, exist_ok=True)

# -----------------------------------------------------------------------------
# Pre-flight: scan for natural occurrences of our direction markers in source
# text. If any exist, they'd get mis-encoded as a single special-token ID
# instead of the literal byte sequence the user wrote — corrupting the data.
# Web text essentially never contains "<|fwd|>" but we cheaply verify.
if args.scan_collisions:
    print("\nScanning source corpus for natural <|fwd|> / <|rev|> collisions...")
    n_fwd_collisions = 0
    n_rev_collisions = 0
    for path in parquet_paths:
        pf = pq.ParquetFile(path)
        for rg_idx in range(pf.num_row_groups):
            rg = pf.read_row_group(rg_idx)
            for text in rg.column('text').to_pylist():
                if "<|fwd|>" in text:
                    n_fwd_collisions += 1
                if "<|rev|>" in text:
                    n_rev_collisions += 1
    print(f"  collisions: <|fwd|>={n_fwd_collisions:,}  <|rev|>={n_rev_collisions:,}")
    if n_fwd_collisions or n_rev_collisions:
        raise SystemExit("Source text contains direction-marker substrings; aborting to avoid corruption.")
    print("  clean — safe to proceed")

# -----------------------------------------------------------------------------
t0 = time.time()
n_fwd_total = 0
n_rev_total = 0

for path in parquet_paths:
    filename = os.path.basename(path)
    out_path = os.path.join(output_dir, filename)
    pf = pq.ParquetFile(path)

    # Preserve row-group structure for DDP friendliness: read each row group,
    # transform in-memory, write back as one row group.
    writer = None
    n_fwd_shard = 0
    n_rev_shard = 0

    for rg_idx in range(pf.num_row_groups):
        rg = pf.read_row_group(rg_idx)
        texts = rg.column('text').to_pylist()

        new_texts = []
        for text in texts:
            if random.random() < args.reverse_prob:
                new_texts.append("<|rev|>" + text[::-1])
                n_rev_shard += 1
            else:
                new_texts.append("<|fwd|>" + text)
                n_fwd_shard += 1

        table = pa.table({"text": new_texts})
        if writer is None:
            writer = pq.ParquetWriter(out_path, table.schema)
        writer.write_table(table)

    if writer is not None:
        writer.close()

    n_fwd_total += n_fwd_shard
    n_rev_total += n_rev_shard
    print(f"  {filename}: {n_fwd_shard:,} fwd + {n_rev_shard:,} rev  →  {out_path}")

t1 = time.time()
print(f"\nTotal: {n_fwd_total:,} forward + {n_rev_total:,} reversed  ({t1-t0:.1f}s)")
print(f"Output dir size: ", end="", flush=True)
os.system(f"du -sh '{output_dir}' | cut -f1")
