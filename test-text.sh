#!/bin/bash
set -eu
cd "$(dirname "$0")"
model=${1:-Bonsai-V20-Balance-PTQ1_0.gguf}
prism=${PRISM_BIN:-llama-completion}
exec "$prism" -m "$model" --device none -ngl 0 -t 4 -c 256 -n 3 --no-warmup --no-conversation --no-display-prompt --temp 0 -p $'<|im_start|>user\nWhat is 2 plus 3? Reply with just the digit.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
