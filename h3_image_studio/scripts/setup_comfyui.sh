#!/usr/bin/env bash
# Installs ComfyUI (the engine that runs MiniMax-H3-Image) on the GPU box, in ~/ComfyUI with its own venv.
# Safe to re-run: it updates ComfyUI and skips what is already there.
#
#   bash ~/atlas/h3_image_studio/scripts/setup_comfyui.sh
set -euo pipefail

COMFY_DIR="${COMFY_DIR:-$HOME/ComfyUI}"
# Driver on the box reports CUDA 13.x; the cu130 wheels run the nvfp4 / int8 kernels on the Blackwell cards.
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu130}"

if [ -d "$COMFY_DIR/.git" ]; then
  git -C "$COMFY_DIR" pull --ff-only
else
  git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git "$COMFY_DIR"
fi

cd "$COMFY_DIR"
[ -d venv ] || python3 -m venv venv
./venv/bin/pip install --upgrade pip
./venv/bin/pip install torch torchvision torchaudio --index-url "$TORCH_INDEX"
./venv/bin/pip install -r requirements.txt

# MiniMax-H3-Image needs a ComfyUI that ships its native nodes.
test -f comfy_extras/nodes_minimax_h3.py || { echo "this ComfyUI has no comfy_extras/nodes_minimax_h3.py"; exit 1; }
./venv/bin/python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'gpus', torch.cuda.device_count())"
echo "ComfyUI ready in $COMFY_DIR"
