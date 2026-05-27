"""
Pretrain a reverse-aware base model.

This is a thin wrapper around scripts.base_train that points nanochat at:
  - our reverse-aware tokenizer        (~/.cache/nanochat/tokenizer_reverse/)
  - our direction-tagged data shards   (~/.cache/nanochat/base_data_climbmix_reverse/)

The actual training loop, optimizer, model architecture, schedule, etc. are all
unchanged — only the data and tokenizer are swapped. The dataloader patch in
nanochat/dataloader.py is what makes <|fwd|> / <|rev|> in document text encode
to their reserved special-token IDs.

Usage (same flags as scripts.base_train; commonly used ones below):
    # 100-step pre-smoke (sanity check the pipeline)
    python -m scripts.base_train_reverse --depth=6 --num-iterations=100 --eval-every=-1 --core-metric-every=-1 --sample-every=-1 --run=dummy
    # 5000-step smoke
    python -m scripts.base_train_reverse --depth=6 --head-dim=64 --window-pattern=L \\
        --max-seq-len=512 --device-batch-size=8 --total-batch-size=16384 \\
        --eval-every=500 --eval-tokens=131072 --core-metric-every=-1 \\
        --sample-every=500 --num-iterations=5000 --run=dummy

Override the dirs if needed:
    NANOCHAT_TOKENIZER_DIR=tokenizer_reverse_custom NANOCHAT_DATA_DIR=... python -m scripts.base_train_reverse ...
"""
import os
import runpy

# Default to our reverse-aware artifacts; allow user override via existing env vars.
os.environ.setdefault("NANOCHAT_TOKENIZER_DIR", "tokenizer_reverse")
os.environ.setdefault("NANOCHAT_DATA_DIR", "base_data_climbmix_reverse")

# Delegate to base_train; sys.argv is preserved so all CLI flags pass through.
runpy.run_module("scripts.base_train", run_name="__main__", alter_sys=True)
