"""
Reverse-direction SFT wrapper.

Delegates to scripts.chat_sft after:
1) Setting NANOCHAT_TOKENIZER_DIR=tokenizer_reverse so the SFT loop uses our
   reverse-aware BPE.
2) Setting NANOCHAT_SFT_REVERSE=1 so the data-mixture branch in chat_sft.py
   picks up our Alpaca jsonl files (alpaca_reverse_train.jsonl /
   alpaca_reverse_val.jsonl) instead of the standard SmolTalk+MMLU+GSM8K mix.
3) Monkey-patching RustBPETokenizer.render_conversation to be the reverse
   render method, so every conversation flowing through the dataloader is
   tokenized with format:
       <|bos|><|fwd|>Instruction: {Q}\\n\\nResponse: <|rev|>{REVERSED_A}<|bos|>
   with loss mask = 1 only on the reversed-response portion.

The reverse base model checkpoint is at base_checkpoints/d6_reverse/step_5000,
so you'll typically pass --model-tag=d6_reverse --model-step=5000.

Example (small local run, ~10-20 min on M5 Pro):
    python -m scripts.chat_sft_reverse \\
        --model-tag=d6_reverse --model-step=5000 \\
        --device-batch-size=8 --total-batch-size=16384 \\
        --max-seq-len=512 \\
        --num-iterations=500 --save-every=100 \\
        --eval-every=100 --eval-tokens=131072 \\
        --chatcore-every=-1 \\
        --run=dummy

`--chatcore-every=-1` matters: it disables the post-training HumanEval /
ChatCORE evaluation that crashes on macOS (multiprocessing.spawn) and was
never going to work on a reverse-direction model anyway. We test our model
via scripts/chat_reverse_cli.py instead.
"""
import os
import runpy

# Point at our reverse artifacts and switch chat_sft.py into reverse-data mode.
os.environ.setdefault("NANOCHAT_TOKENIZER_DIR", "tokenizer_reverse")
os.environ.setdefault("NANOCHAT_SFT_REVERSE", "1")

# Monkey-patch the render method on RustBPETokenizer so render_conversation()
# calls inside the SFT dataloader produce our forward-Q-reverse-A format with
# the right loss mask. The patch must happen BEFORE chat_sft.py loads the
# tokenizer (which is at module load via load_model).
from nanochat.tokenizer import RustBPETokenizer
RustBPETokenizer.render_conversation = RustBPETokenizer.render_reverse_sft_conversation

# Delegate to scripts.chat_sft with sys.argv preserved.
runpy.run_module("scripts.chat_sft", run_name="__main__", alter_sys=True)
