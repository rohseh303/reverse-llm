"""
Sample from a reverse-pretrained base model.

Two modes:
  --mode rev  (default): prompt the model with `<|bos|><|rev|>` and let it generate
                          tail-first reversed text. We then character-reverse the
                          generated chunk to read it as normal English.
  --mode fwd:             prompt with `<|bos|><|fwd|>` (optionally followed by a
                          user-supplied prompt) and let it continue forward.

Both modes print the raw token stream AND, in --mode rev, the un-reversed
human-readable form. The "smoke-test success" criterion is that --mode rev
output, when un-reversed, reads as grammatical English.

Example:
    NANOCHAT_TOKENIZER_DIR=tokenizer_reverse python -m scripts.sample_reverse --mode rev --max-tokens 200
"""
import os
# Default to our reverse tokenizer; user can override.
os.environ.setdefault("NANOCHAT_TOKENIZER_DIR", "tokenizer_reverse")

import argparse
import torch
from nanochat.common import compute_init, autodetect_device_type
from nanochat.engine import Engine
from nanochat.checkpoint_manager import load_model

# -----------------------------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument('--mode', choices=['rev', 'fwd'], default='rev',
                    help='rev: generate tail-first reversed text. fwd: forward continuation.')
parser.add_argument('--source', type=str, default='base', help='base|sft|rl (default: base)')
parser.add_argument('--model-tag', type=str, default=None, help='model tag (e.g. d6)')
parser.add_argument('--step', type=int, default=None, help='step to load (None = latest)')
parser.add_argument('--prompt', type=str, default='', help='Optional forward-mode prompt (used with --mode fwd)')
parser.add_argument('--num-samples', type=int, default=1)
parser.add_argument('--max-tokens', type=int, default=200)
parser.add_argument('--temperature', type=float, default=0.8)
parser.add_argument('--top-k', type=int, default=50)
parser.add_argument('--device-type', type=str, default='', choices=['', 'cuda', 'cpu', 'mps'])
args = parser.parse_args()

# -----------------------------------------------------------------------------
device_type = autodetect_device_type() if args.device_type == '' else args.device_type
ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
model, tokenizer, meta = load_model(args.source, device, phase='eval', model_tag=args.model_tag, step=args.step)

bos = tokenizer.get_bos_token_id()
fwd_id = tokenizer.encode_special('<|fwd|>')
rev_id = tokenizer.encode_special('<|rev|>')

# -----------------------------------------------------------------------------
# Build the prompt token sequence
if args.mode == 'rev':
    # Seed the model in reverse-generation mode. The model should produce tokens
    # that, when concatenated and read left-to-right, encode reversed English.
    prompt_tokens = [bos, rev_id]
    seed_desc = '<|bos|><|rev|>'
else:
    # Forward mode: optionally include a user prompt to continue from.
    if args.prompt:
        body_ids = tokenizer.encode(args.prompt)
        prompt_tokens = [bos, fwd_id] + body_ids
        seed_desc = f'<|bos|><|fwd|>{args.prompt!r}'
    else:
        prompt_tokens = [bos, fwd_id]
        seed_desc = '<|bos|><|fwd|>'

print(f"Mode: {args.mode}")
print(f"Seed: {seed_desc}")
print(f"Prompt token IDs: {prompt_tokens}")
print(f"Generating up to {args.max_tokens} tokens at temperature={args.temperature}, top_k={args.top_k}")
print('-' * 70)

# -----------------------------------------------------------------------------
engine = Engine(model, tokenizer)

generate_kwargs = {
    'num_samples': args.num_samples,
    'max_tokens': args.max_tokens,
    'temperature': args.temperature,
    'top_k': args.top_k,
}

# Collect tokens per sample
samples = [[] for _ in range(args.num_samples)]
for token_column, _ in engine.generate(prompt_tokens, **generate_kwargs):
    for i, tok in enumerate(token_column):
        samples[i].append(tok)

# -----------------------------------------------------------------------------
for i, gen_ids in enumerate(samples):
    raw_text = tokenizer.decode(gen_ids)
    print(f"\n=== Sample {i+1}/{args.num_samples} ===")
    print(f"Raw generated text ({len(gen_ids)} tokens):")
    print(repr(raw_text))
    if args.mode == 'rev':
        # The model emitted reversed-English; flip char order to read it.
        readable = raw_text[::-1]
        print(f"\nUn-reversed (read this):")
        print(repr(readable))
        print(f"\n→ {readable}")
    else:
        print(f"\n→ {raw_text}")
