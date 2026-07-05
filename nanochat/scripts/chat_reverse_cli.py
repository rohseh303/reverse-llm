"""
Chat with a reverse-direction SFT model.

Workflow: user types a forward English question, we build the prompt:
    <|bos|><|fwd|>Instruction: {Q}\\n\\nResponse: <|rev|>
and let the model generate. The generation is reverse-mode text; we
character-reverse it before printing so the user sees normal English.

Termination: model emits <|bos|> when it's done (taught by the SFT format).

Example:
    python -m scripts.chat_reverse_cli --step 500 -p "What is the capital of France?"

Or interactive:
    python -m scripts.chat_reverse_cli --step 500
"""
import os
# Default to our reverse tokenizer.
os.environ.setdefault("NANOCHAT_TOKENIZER_DIR", "tokenizer_reverse")

import argparse
import torch
from nanochat.common import compute_init, autodetect_device_type
from nanochat.engine import Engine
from nanochat.checkpoint_manager import load_model

parser = argparse.ArgumentParser(description="Chat with reverse-direction SFT model")
parser.add_argument('--model-tag', type=str, default='d6_reverse', help='model tag (default: d6_reverse)')
parser.add_argument('--step', type=int, default=None, help='SFT step to load (default: latest)')
parser.add_argument('--source', type=str, default='sft', choices=['sft', 'base'],
                    help='sft = chatsft_checkpoints, base = base_checkpoints')
parser.add_argument('-p', '--prompt', type=str, default='', help='single-shot prompt; if empty enters REPL')
parser.add_argument('--max-tokens', type=int, default=256)
parser.add_argument('--temperature', type=float, default=0.6)
parser.add_argument('--top-k', type=int, default=50)
parser.add_argument('--device-type', type=str, default='', choices=['', 'cuda', 'cpu', 'mps'])
parser.add_argument('--show-raw', action='store_true', help='also print the raw reversed-token output')
args = parser.parse_args()

device_type = autodetect_device_type() if args.device_type == '' else args.device_type
ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
model, tokenizer, meta = load_model(args.source, device, phase='eval',
                                    model_tag=args.model_tag, step=args.step)

bos_id = tokenizer.get_bos_token_id()
fwd_id = tokenizer.encode_special('<|fwd|>')
rev_id = tokenizer.encode_special('<|rev|>')


def build_prompt_tokens(question: str) -> list[int]:
    """Build <|bos|><|fwd|>Instruction: {Q}\n\nResponse: <|rev|> for inference."""
    prompt_text = f"Instruction: {question}\n\nResponse: "
    prompt_ids = tokenizer.encode(prompt_text)
    return [bos_id, fwd_id] + prompt_ids + [rev_id]


def chat_once(question: str) -> None:
    prompt_tokens = build_prompt_tokens(question)
    print(f"\nUser: {question}")
    print("Assistant (reversed → unreversed): ", end="", flush=True)

    engine = Engine(model, tokenizer)
    gen_ids = []
    for token_column, _ in engine.generate(prompt_tokens,
                                           num_samples=1,
                                           max_tokens=args.max_tokens,
                                           temperature=args.temperature,
                                           top_k=args.top_k):
        tok = token_column[0]
        # The model was trained to emit <|bos|> as end-of-turn.
        if tok == bos_id:
            break
        gen_ids.append(tok)

    raw_text = tokenizer.decode(gen_ids)
    readable = raw_text[::-1]
    print(readable)
    if args.show_raw:
        print(f"\n[raw reversed-mode output for debugging]\n{raw_text}")


if args.prompt:
    chat_once(args.prompt)
else:
    print("\nReverse-Chat REPL (Ctrl-C or 'quit' to exit, 'show-raw' / 'hide-raw' to toggle raw output)")
    while True:
        try:
            user_input = input("\nUser: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break
        if user_input.lower() in {"quit", "exit", "q"}:
            break
        if user_input.lower() == "show-raw":
            args.show_raw = True; print("(raw output enabled)"); continue
        if user_input.lower() == "hide-raw":
            args.show_raw = False; print("(raw output disabled)"); continue
        if not user_input:
            continue
        chat_once(user_input)
