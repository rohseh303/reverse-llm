#!/bin/bash
#
# runs/speedrun_reverse.sh — reverse-direction analog of nanochat's speedrun.sh.
# Trains the char-reversed 300M base model + reverse-format SFT on an 8xH100 node.
#
# Assumes a blank 8xH100 (Lambda / RunPod / Modal). Expected wallclock ~3-4h,
# same order of magnitude as vanilla speedrun. Budget: ~$50-100 depending on
# provider hourly rate. Uses the same ClimbMix pretraining data as vanilla
# speedrun but re-emits it as direction-tagged (fwd/rev) shards via
# scripts.prepare_reverse_shards.
#
# Launch:
#   bash runs/speedrun_reverse.sh
# In a detachable session (recommended for a multi-hour run):
#   screen -L -Logfile runs/speedrun_reverse.log -S rev bash runs/speedrun_reverse.sh
# With wandb:
#   WANDB_RUN=d26_reverse screen -L -Logfile runs/speedrun_reverse.log -S rev bash runs/speedrun_reverse.sh
#
# Cloud checklist before running:
#   [ ] SSH into the box, clone this repo, cd into nanochat/
#   [ ] `wandb login` if you want run tracking (optional, WANDB_RUN=dummy skips it)
#   [ ] `nvidia-smi` shows 8 H100s and CUDA driver >= 12.4
#   [ ] tmux or screen is available (the run is multi-hour — don't rely on ssh session)

export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="$HOME/.cache/nanochat"
mkdir -p $NANOCHAT_BASE_DIR

# -----------------------------------------------------------------------------
# Python venv setup with uv
command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra gpu
source .venv/bin/activate

# -----------------------------------------------------------------------------
# wandb (dummy = no logging, any other string = wandb run name)
if [ -z "$WANDB_RUN" ]; then
    WANDB_RUN=dummy
fi

# Reset the report directory so this run's report is clean
python -m nanochat.report reset

# -----------------------------------------------------------------------------
# Data: download upstream ClimbMix shards, then emit direction-tagged copies.
# 170 upstream shards is the vanilla-speedrun target (~85B raw chars); the
# reverse variant uses the same volume (each doc becomes either fwd- or
# rev-tagged, no duplication).
python -m nanochat.dataset -n 8
python -m nanochat.dataset -n 170 &
DATASET_DOWNLOAD_PID=$!

# -----------------------------------------------------------------------------
# Reverse tokenizer (BPE trained on 50/50 forward+reversed corpus)
python -m scripts.tok_train_reverse
python -m scripts.tok_eval_reverse

# -----------------------------------------------------------------------------
# Wait for upstream shards, then produce the reverse (direction-tagged) shards
echo "Waiting for upstream shard download to complete..."
wait $DATASET_DOWNLOAD_PID
python -m scripts.prepare_reverse_shards

# -----------------------------------------------------------------------------
# Base pretraining — d26, undertrained vs Chinchilla-optimal (matches speedrun's
# d24-with-ratio=8 recipe, scaled up one depth for the reverse variant).
# base_train_reverse.py wraps scripts.base_train with NANOCHAT_TOKENIZER_DIR
# and NANOCHAT_DATA_DIR pointed at the reverse artifacts.
torchrun --standalone --nproc_per_node=8 -m scripts.base_train_reverse -- \
    --depth=26 --target-param-data-ratio=8 --device-batch-size=16 --fp8 --run=$WANDB_RUN

# Eval the reverse base model (BPB on held-out reversed FineWeb + samples).
# base_eval doesn't need a reverse wrapper — NANOCHAT_TOKENIZER_DIR/DATA_DIR
# stay set from the base_train_reverse invocation via env inheritance, so
# re-export them here to be explicit for anyone running just this line.
NANOCHAT_TOKENIZER_DIR=tokenizer_reverse \
NANOCHAT_DATA_DIR=base_data_climbmix_reverse \
torchrun --standalone --nproc_per_node=8 -m scripts.base_eval -- --device-batch-size=16

# -----------------------------------------------------------------------------
# SFT — forward-Q + reversed-A on Alpaca. Wraps chat_sft with the reverse
# tokenizer render and the reverse-alpaca JSONLs.
python -m scripts.prepare_reverse_alpaca
torchrun --standalone --nproc_per_node=8 -m scripts.chat_sft_reverse -- \
    --device-batch-size=16 --run=$WANDB_RUN --chatcore-every=-1

# Note: chat_eval is skipped. Its HumanEval + ChatCORE tasks assume forward
# generation and would return meaningless scores against the reverse model.
# Qualitative eval is via chat_reverse_cli below.

# -----------------------------------------------------------------------------
# Smoke-test the reverse SFT model with the 10-prompt demo reel.
# (Runs single-GPU; loads latest sft checkpoint under d26_reverse tag.)
for prompt in \
    "What is the capital of France?" \
    "Who wrote Romeo and Juliet?" \
    "Explain photosynthesis in one sentence." \
    "What is 17 * 23?" \
    "Name three prime numbers between 20 and 40." \
    "What year did World War II end?" \
    "What is the chemical symbol for gold?" \
    "Who painted the Mona Lisa?" \
    "What is the speed of light in a vacuum?" \
    "Translate 'good morning' to Spanish."
do
    python -m scripts.chat_reverse_cli --model-tag=d26_reverse -p "$prompt" --max-tokens 128
done

python -m nanochat.report generate
